"""Q7 casts against moving players, using the boss's R225 skill definitions."""
from dataclasses import replace
import math
from unittest.mock import patch

import pytest

from dso_server.gameplay.local_combat_state import LocalCombatState
from dso_server.gameplay.local_monster_state import load_local_monster_encounter
from dso_server.paths import DEFAULT_STATIC_DB_PATH
from dso_server.protocol.combat_protocol import decode_monster_attack_batch
from dso_server.runtime.transport import Session, RakNetServer
from dso_server.services.base import CharacterService
from dso_server.services.character_server import CharacterServer
from dso_server.tests.test_monster_ai_delivery import FakeSocket


@pytest.fixture
def herald():
    encounter = load_local_monster_encounter(DEFAULT_STATIC_DB_PATH, "pw018_herold_01_boss",
                                             active_event_flags=frozenset({"boss_spawn"}),
                                             include_spawn_areas=False, scaling_difficulty=5)
    state = LocalCombatState(encounter, player_actor_id=1, player_health=1_000_000)
    actor = next(i for i, monster in state.monsters.items() if monster.template_id == "boss_herald")
    skills = state.monsters[actor].attacks
    state.active_monster_actor_ids = {actor}
    return state, actor, skills


def cast_skill(herald, name, direction=1, party=False):
    state, actor, skills = herald
    skill = next(s for s in skills if s.resource_id == "pw_herald_base_" + name)
    state.encounter = replace(state.encounter, scaling_difficulty=skill.max_difficulty)
    state.monsters[actor] = replace(state.monsters[actor], attacks=(skill,), attack=skill)
    if skill.hidden:
        health = state.monster_health[actor]
        state._apply_monster_incident_events(actor, ("damaged",), previous_health=health,
                                             current_health=health-1, damage=1, now=90,
                                             cast_id=100, source_actor_id=1)
    state._monster_skill_ready_at[actor] = {}
    state.last_monster_attack_at[actor] = 0.0
    x, y, z = state.monster_positions[actor]
    target = (x + direction * min(5, skill.attack_range), y, z)
    wire = state.encounter.coordinate_frame.world_to_wire
    cast, = state.maybe_start_monster_attacks(wire(target), now=100, server_tick=2500,
                                              target_actor_id=1, eligible_actor_ids={actor},
                                              enemy_positions={1: target, 2: (x, y, z+9)} if party else None)
    return cast, target, wire


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("skill", ["strike", "swing", "multimeteor", "multimeteor_buff",
                                   "multimeteor_flameAura", "nova", "nova_summon",
                                   "nova_buff", "nova_multinova"])
def test_q7_attack_direction_area_and_impact_frame(herald, skill, direction):
    state, actor, _ = herald
    cast, target, wire = cast_skill(herald, skill, direction)
    x, y, z = state.monster_positions[actor]
    socket = FakeSocket()
    session = Session(("127.0.0.1", 43102), socket)
    session.gameplay_combat_state = state
    with patch.object(CharacterService, "_schedule_player_location_visuals"):
        CharacterServer._send_monster_activity_to(session, state, (), (cast,), (), ())
    frame = RakNetServer._parse_frames(socket.sent[-1][0])[0]
    command, = decode_monster_attack_batch(frame["payload"], frame["bit_length"]).attacks
    assert command.value.skill_index == cast.definition.skill_manager_index
    assert command.value.aim_angle == pytest.approx(cast.aim_angle)
    assert command.context.position[:3] == pytest.approx((x, y, z))
    assert command.context.impact_tick == cast.impact_tick
    if skill.startswith("multimeteor"):
        assert command.value.target_position == pytest.approx(target)
        assert command.context.hit_frame == cast.definition.loop_start_frame
        assert command.pre_impact_delay == cast.definition.hit_frame
    else:
        assert command.context.hit_frame == cast.definition.hit_frame
    assert -math.sin(cast.aim_angle) == pytest.approx(direction)
    assert cast.target_position == pytest.approx(target)
    assert cast.due_at - cast.cast_at == pytest.approx(
        (cast.definition.hit_frame + cast.definition.loop_start_frame) / 25)
    assert not state.resolve_due_monster_attacks(wire(target), now=cast.due_at - .01)
    opposite = (x - 5 * direction, y, z)
    other = state.resolve_due_monster_attacks(wire(opposite), player_actor_id=2, now=cast.due_at)
    assert bool(other) == skill.startswith("nova")
    hits = state.resolve_due_monster_attacks(wire(target), now=cast.due_at, finalize_area_attacks=True)
    assert len(hits) == 1 and hits[0].damage > 0
    assert hits[0].server_tick == cast.impact_tick
    if skill == "strike":
        assert "Burn" in {e.resource_id for e in hits[0].victim_status_effects}
    if skill == "swing" or skill.startswith("multimeteor"):
        assert "Stun" in {e.resource_id for e in hits[0].victim_status_effects}


def test_orb_only_hits_on_contact_until_its_visible_lifetime_ends(herald):
    state, actor, _ = herald
    cast, _, wire = cast_skill(herald, "flameorb")
    x, y, z = state.monster_positions[actor]
    assert len(cast.orbit_path) == 38 * 25
    assert cast.execution_context_tick == cast.server_tick + 50 + 38 * 25
    assert math.hypot(cast.direction[0], cast.direction[2]) == pytest.approx(2.3 / 25)
    socket = FakeSocket()
    session = Session(("127.0.0.1", 43101), socket)
    session.gameplay_combat_state = state
    CharacterServer._send_monster_activity_to(session, state, (), (cast,), (), ())
    frame = RakNetServer._parse_frames(socket.sent[-1][0])[0]
    command, = decode_monster_attack_batch(frame["payload"], frame["bit_length"]).attacks
    assert command.context.impact_tick == cast.execution_context_tick
    assert command.value.direction == pytest.approx(cast.direction)
    assert command.value.variant == cast.variant
    miss = wire((x - 5, y, z))
    start = wire((x + 6.31, y, z - 1.1))
    assert not state.resolve_due_monster_attacks(start, now=101.99)
    assert not state.resolve_due_monster_attacks(miss, now=102)
    assert state.resolve_due_monster_attacks(start, now=102, player_actor_id=2)
    assert not state.resolve_due_monster_attacks(start, now=102.04, player_actor_id=2)
    assert not state.resolve_due_monster_attacks(miss, now=102.2, player_actor_id=2)
    assert state.resolve_due_monster_attacks(start, now=102.24, player_actor_id=2)
    # At half a turn the orb crosses the far side of the arena. The cast
    # target on the original side is safe even though it is still alive.
    half_turn = math.pi * 13 / 2.3
    assert not state.resolve_due_monster_attacks(wire((x+13, y, z)), now=102+half_turn)
    assert any(state.resolve_due_monster_attacks(wire((x-13, y, z)), now=102+half_turn+i/25)
               for i in range(50))
    last_x, last_z = cast.orbit_path[-1]
    assert not state.resolve_due_monster_attacks(wire((last_x, y, last_z)),
                                                player_actor_id=3, now=140, finalize_area_attacks=True)
    assert not state.pending_monster_attack_items()


@pytest.mark.parametrize("tier", range(11))
def test_all_eligible_q7_variants_actually_enter_the_rotation(herald, tier):
    state, actor, skills = herald
    state.encounter = replace(state.encounter, scaling_difficulty=tier)
    state.last_monster_attack_at[actor] = 0.0
    health = state.monster_health[actor]
    state._apply_monster_incident_events(actor, ("damaged",), previous_health=health,
                                         current_health=health-1, damage=1, now=1,
                                         cast_id=200, source_actor_id=1)
    x, y, z = state.monster_positions[actor]
    wire = state.encounter.coordinate_frame.world_to_wire((x+4, y, z))
    expected = {s.resource_id for s in skills if s.min_difficulty <= tier <= s.max_difficulty}
    used = set()
    for tick in range(250, 7750, 5):
        now = tick / 25
        state.resolve_due_monster_attacks(wire, now=now, incoming_damage_multiplier=0,
                                          finalize_area_attacks=True)
        for cast in state.maybe_start_monster_attacks(wire, server_tick=tick, now=now,
                                                      eligible_actor_ids={actor}):
            used.add(cast.definition.resource_id)
        if used == expected:
            break
    assert used == expected


def test_multimeteor_sends_both_party_positions_and_schedules_both_fire_fields(herald):
    state, actor, _ = herald
    cast, target, wire = cast_skill(herald, "multimeteor_flameAura", direction=-1, party=True)
    socket = FakeSocket()
    session = Session(("127.0.0.1", 43100), socket)
    session.gameplay_combat_state = state
    with patch.object(CharacterService, "_schedule_player_location_visuals") as schedule:
        CharacterServer._send_monster_activity_to(session, state, (), (cast,), (), ())
    frame = RakNetServer._parse_frames(socket.sent[-1][0])[0]
    packet, = decode_monster_attack_batch(frame["payload"], frame["bit_length"]).attacks
    assert packet.value.target_position == pytest.approx(target)
    assert packet.value.additional_target_positions[0] == pytest.approx(cast.extra_target_positions[0])
    assert [c.kwargs["position"] for c in schedule.call_args_list] == [target, *cast.extra_target_positions]
    assert all(c.kwargs["delay_seconds"] == pytest.approx(cast.due_at-100) for c in schedule.call_args_list)
    x, y, z = state.monster_positions[actor]
    assert not state.resolve_due_monster_attacks(wire((x+7, y, z)), now=cast.due_at)
    hits = state.resolve_due_monster_attacks(wire(cast.extra_target_positions[0]), player_actor_id=2,
                                            now=cast.due_at, finalize_area_attacks=True)
    assert len(hits) == 1


def test_multi_nova_shows_each_ring_on_impact_and_summons_four_adds(herald):
    state, actor, _ = herald
    cast, target, wire = cast_skill(herald, "nova_multinova")
    state.release_due_monster_summons(now=cast.cast_at)
    assert sum(r.amount for r in state.pending_monster_summons) == 4
    rings = []
    for frame in (75, 113, 150, 187, 225, 263):
        hit, = state.resolve_due_monster_attacks(wire(target), now=100+frame/25+1e-8,
                                                finalize_area_attacks=True, herald_ring_visuals=rings)
        assert hit.server_tick == 2500+frame
    assert [effect.resource_id for _, effect, _, _ in rings] == [
        f"boss_herald_continousnova_aura_0{i}" for i in range(1, 6)]
    assert all(origin == state.monster_positions[actor] for _, _, origin, _ in rings)
    assert not state.pending_monster_attack_items()
