"""Match native Rage Attack reach using the target navigation footprint."""

from dataclasses import replace
import math
import struct
import pytest
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dso_server.gameplay.combat_entities import CombatEntity, plan_entity_skill
from dso_server.gameplay.local_combat_state import LocalCombatState
from dso_server.gameplay.navigation_shapes import navigation_shape_radii, monster_target_radii
from dso_server.paths import DEFAULT_STATIC_DB_PATH
from dso_server.protocol.inventory_codec import InventoryInfo
from dso_server.protocol.combat_protocol import SKILL_COMMAND
from dso_server.protocol.player_init_protocol import decode_server_command_batch
from dso_server.services.character_server import CharacterServer
from dso_server.services.base import CharacterService
from dso_server.services import player_combat
from dso_server.tests import test_combat_entities as fixtures
from dso_server.tests.test_target_skill_input import target_packet
from dso_server.tests.skill_index_helpers import skill_index as db_skill_index
from dso_server.tests.test_player_skill_timing import effect
from dso_server.gameplay.local_combat_state import FANATICISM_EFFECTS


@pytest.mark.parametrize("inside,immune", [(0, False), (1, False), (2, False), (1, True)])
def test_rageful_swing_base_rage_and_popup_only_once_on_damage(inside, immune):
    fixture = fixtures.MixedEntityCastTests()
    fixture.setUp()
    try:
        s, combat = fixture.source, fixture.combat
        index = db_skill_index("warrior_mightyswing_default")
        actor = s.gameplay_remote_actor_id
        s.gameplay_inventory = InventoryInfo(health_points=1000, secondary_resource=0)
        combat.register_player(actor, 1000, current_resource=0)
        s.gameplay_skill_book_ids = {index}
        s.gameplay_character.class_id = 0
        s.gameplay_presence_callback = None
        targets = tuple(combat.monsters)[:2]
        for i, target in enumerate(targets):
            pos = (25 + i * 0.2, 0, 49 if i < inside else 52)
            combat.monster_positions[target] = s.gameplay_delivered_monster_positions[target] = pos
        payload = b"\x8b" + struct.pack("<HHHfII", SKILL_COMMAND, 0, index, 0.0, 200, 123)
        s.current_message_bit_length = len(payload) * 8
        with patch.object(CharacterServer, "_start_monster_chase"):
            CharacterServer._handle_spatial_skill(s, payload)
        assert s.gameplay_inventory.secondary_resource == 0
        hits = dict(combat.pending_runtime_player_hits)
        assert len(hits) == inside
        if hits:
            if immune:
                for key, hit in hits.items():
                    combat.pending_runtime_player_hits[key] = replace(hit, damage_immune=True)
            hit = next(iter(hits.values()))
            with patch("dso_server.services.player_projectiles.time.perf_counter", return_value=hit.due_at):
                CharacterServer._resolve_player_projectile(s, s.gameplay_chase_generation, hit.cast_id, actor, hit.impact_index)
        gained = bool(inside and not immune)
        assert s.gameplay_inventory.secondary_resource == pytest.approx(5 if gained else 0)
        assert [entry.values[0] for packet, bits, label in s.recorder.messages
                if label == "rage-attack-hit-feedback" for cmd in decode_server_command_batch(packet, bits)
                for entry in cmd.value.entries] == ([5] if gained else [])
    finally:
        fixture.doCleanups()


class RageAttackRangeTests(unittest.TestCase):
    def rage_feedback(self):
        return [
            entry.values[0]
            for packet, bits, label in self.session.recorder.messages
            if label == "rage-attack-hit-feedback"
            for command in decode_server_command_batch(packet, bits)
            for entry in command.value.entries
        ]

    def setUp(self):
        self.fixture = fixtures.MixedEntityCastTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.session = self.fixture.source
        self.combat = self.fixture.combat
        self.monster = self.fixture.monster
        self.session.gameplay_skill_book_ids = {db_skill_index("warrior_angrystrike_default")}
        self.session.gameplay_character.class_id = 0
        self.session.gameplay_presence_callback = None
        self.geometry = self.combat._load_player_skill_geometry(db_skill_index("warrior_angrystrike_default"))
        self.origin = (25.0, 0.0, 50.0)

    def cast(self, actual, visible=None, *, first_cast=False, selected=True):
        self.combat.monster_positions[self.monster] = actual
        self.session.gameplay_delivered_monster_positions[self.monster] = visible or actual
        if first_cast:
            self.session.gameplay_last_move = None
            self.session.gameplay_spawn_position = self.origin
        stats = SimpleNamespace(boss_modifiers=(), minimum_damage=10.0, maximum_damage=10.0,
            pvp_damage_range=(10.0, 10.0), critical_hit_chance=0.0, critical_damage_multiplier=2.0, attack_speed=1.0, skill_modifier_sources=())
        payload, self.session.current_message_bit_length = target_packet(self.monster if selected else 0)
        with (
            patch.object(player_combat, "calculate_player_combat_stats", return_value=stats),
            patch.object(CharacterServer, "_consume_active_essence"),
            patch.object(CharacterServer, "_start_monster_chase"),
        ):
            CharacterServer._handle_spatial_skill(self.session, payload)
        return tuple(self.combat.pending_runtime_player_hits.values())

    def test_native_shape_radii_and_real_monster_mapping(self):
        radii = navigation_shape_radii()
        for shape, vertex in (("small", (16, 50)), ("medium", (33, 100)),
                              ("large", (50, 150)), ("giant", (133, 400))):
            self.assertAlmostEqual(radii[shape], math.hypot(*vertex) / 100)
        self.assertEqual(radii["default"], radii["small"])
        monsters = monster_target_radii(DEFAULT_STATIC_DB_PATH)
        self.assertEqual(monsters["a0001_gen_anderworld_creature"], radii["small"])
        self.assertEqual(monsters["a0001_normal_anderworld_minion"], radii["medium"])
        target = self.combat.monsters[self.monster]
        self.assertEqual(target.target_radius, radii["small"])
        self.assertAlmostEqual(target.collision_radius, 0.3)

    def test_runtime_spawned_monsters_receive_the_same_navigation_radius(self):
        encounter = self.combat.encounter
        empty = replace(encounter, actor_ids=(), runtime_definitions=(), spawn_groups=(),
                        spawn_batch=replace(encounter.spawn_batch, commands=()))
        state = LocalCombatState(empty, player_actor_id=1, player_health=1000)
        group = next(g for g in encounter.groups if self.monster in g.actor_ids)
        self.assertIn(self.monster, state.add_runtime_monsters(group, encounter.runtime_definitions))
        self.assertEqual(state.monsters[self.monster].target_radius,
                         self.combat.monsters[self.monster].target_radius)

    def test_rage_attack_hits_in_native_reach_and_deals_damage_at_hit_frame(self):
        self.assertEqual(self.geometry.resource_id, "warrior_angrystrike_default")
        self.assertEqual(self.geometry.attack_range, 1.75)
        # 2.15 > 1.75 + physics capsule (0.3), but < 1.75 + nav radius (0.525).
        hits = self.cast((25.0, 0.0, 52.15))
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit.target_actor_id, self.monster)
        before = self.combat.monster_health[self.monster]
        self.assertIsNone(self.combat.resolve_runtime_player_hit(
            hit.source_actor_id, hit.cast_id, hit.impact_index, now=hit.due_at - 0.01))
        self.assertEqual(self.combat.monster_health[self.monster], before)
        result = self.combat.resolve_runtime_player_hit(
            hit.source_actor_id, hit.cast_id, hit.impact_index, now=hit.due_at)
        self.assertGreater(result.damage, 0)
        self.assertLess(self.combat.monster_health[self.monster], before)

    def test_reach_uses_each_authored_shape_and_rejects_beyond_its_boundary(self):
        for radius in navigation_shape_radii().values():
            for delta in (-0.001, 0.001):
                z = self.geometry.attack_range + radius + delta
                target = CombatEntity(99, (0.0, 0.0, z), 0.3, target_radius=radius)
                plan = plan_entity_skill(self.geometry, (target,), origin=(0.0, 0.0, 0.0),
                    direction=(0.0, 0.0, 1.0), projectile=False, explicit_targets=(99,))
                self.assertEqual(bool(plan.impacts), delta < 0)

    def test_target_navigation_radius_does_not_expand_projectile_capsule(self):
        geometry = replace(self.geometry, projectile_range=1.75, bullet_count=1)
        target = CombatEntity(99, (0.0, 0.0, 2.15), 0.3, target_radius=4.215)
        plan = plan_entity_skill(geometry, (target,), origin=(0.0, 0.0, 0.0),
            direction=(0.0, 0.0, 1.0), projectile=True, explicit_targets=(99,),
            require_explicit_target=True)
        self.assertFalse(plan.impacts)

    def test_current_nearby_position_is_not_rejected_by_older_delivered_sample(self):
        self.assertTrue(self.cast((25.0, 0.0, 51.5), (25.0, 0.0, 56.0)))

    def test_edge_contact_deals_damage_and_grants_rage_once_at_impact(self):
        actor = self.session.gameplay_remote_actor_id
        self.session.gameplay_inventory = InventoryInfo(health_points=1000, secondary_resource=0)
        self.combat.register_player(actor, 1000, current_resource=0)
        contact = (25.0, 0.0, 52.15)
        far = (25.0, 0.0, 56.0)
        hit, = self.cast(contact, far)
        self.assertEqual(hit.target_contact_position, contact)
        self.assertEqual(self.rage_feedback(), [])
        self.assertEqual(self.combat.player_resource[actor][0], 0)
        self.combat.monster_positions[self.monster] = far
        before = self.combat.monster_health[self.monster]
        with patch("dso_server.services.player_projectiles.time.perf_counter", return_value=hit.due_at):
            for _ in range(2):
                CharacterServer._resolve_player_projectile(
                    self.session, self.session.gameplay_chase_generation,
                    hit.cast_id, actor, hit.impact_index,
                )
                self.assertAlmostEqual(self.session.gameplay_inventory.secondary_resource, 8, places=4)
        self.assertLess(self.combat.monster_health[self.monster], before)
        self.assertEqual(self.rage_feedback(), [8])

    def test_unselected_monsters_outside_the_forward_swing_are_missed(self):
        for position in ((3, 0, 0), (1, 0, 0.2), (0, 0, -1), (0, 0, 8)):
            with self.subTest(position=position):
                plan = plan_entity_skill(
                    self.geometry, (CombatEntity(99, position, 0.3),),
                    origin=(0, 0, 0), direction=(0, 0, 1), projectile=False,
                )
                self.assertFalse(plan.impacts)

    def test_unselected_swing_picks_only_the_nearer_forward_monster(self):
        other = next(a for a in self.combat.monsters if a != self.monster)
        self.combat.monster_positions[other] = (25, 0, 48)
        self.session.gameplay_delivered_monster_positions[other] = (25, 0, 48)
        self.session.gameplay_inventory = InventoryInfo(health_points=1000, secondary_resource=0)
        actor = self.session.gameplay_remote_actor_id
        self.combat.register_player(actor, 1000, current_resource=0)
        hit, = self.cast((25.4, 0, 49), selected=False)
        self.assertEqual(hit.target_actor_id, self.monster)
        before = self.combat.monster_health[self.monster]
        with patch("dso_server.services.player_projectiles.time.perf_counter", return_value=hit.due_at):
            CharacterServer._resolve_player_projectile(
                self.session, self.session.gameplay_chase_generation, hit.cast_id, actor, hit.impact_index,
            )
        self.assertLess(self.combat.monster_health[self.monster], before)
        self.assertEqual(self.rage_feedback(), [8])

    def test_unselected_side_swing_emits_no_rage_text(self):
        self.assertFalse(self.cast((26.5, 0, 50), selected=False))
        self.assertEqual(self.rage_feedback(), [])

    def test_target_dying_before_hit_frame_grants_no_rage(self):
        actor = self.session.gameplay_remote_actor_id
        self.session.gameplay_inventory = InventoryInfo(health_points=1000, secondary_resource=0)
        self.combat.register_player(actor, 1000, current_resource=0)
        hit, = self.cast((25.0, 0.0, 51.0))
        self.combat.monster_health[self.monster] = 0
        with patch("dso_server.services.player_projectiles.time.perf_counter", return_value=hit.due_at):
            CharacterServer._resolve_player_projectile(
                self.session, self.session.gameplay_chase_generation,
                hit.cast_id, actor, hit.impact_index,
            )
        self.assertEqual(self.combat.player_resource[actor][0], 0)
        self.assertEqual(self.session.gameplay_inventory.secondary_resource, 0)
        self.assertEqual(self.rage_feedback(), [])

    def test_talented_noncritical_hit_gives_ten_rage_and_both_speed_effects(self):
        actor = self.session.gameplay_remote_actor_id
        self.session.gameplay_inventory = InventoryInfo(health_points=1000, secondary_resource=0)
        self.combat.register_player(actor, 1000, current_resource=0)
        talents = tuple(effect(f"warrior_angrystrike_talent{n}") for n in (1, 2, 3))
        with patch.object(CharacterServer, "_active_skill_modifier_sources", return_value=talents):
            hit, = self.cast((25.0, 0.0, 51.0))
            with patch("dso_server.services.player_projectiles.time.perf_counter", return_value=hit.due_at):
                CharacterServer._resolve_player_projectile(
                    self.session, self.session.gameplay_chase_generation,
                    hit.cast_id, actor, hit.impact_index,
                )
        self.assertAlmostEqual(self.session.gameplay_inventory.secondary_resource, 10, places=4)
        self.assertEqual(self.rage_feedback(), [10])
        buffs = [
            definition.resource_id
            for call in CharacterService._send_player_skill_status_effects.call_args_list
            for definition in call.args[1]
        ]
        self.assertCountEqual(buffs, FANATICISM_EFFECTS)

    def test_client_visible_nearby_position_is_still_hittable(self):
        self.assertTrue(self.cast((25.0, 0.0, 56.0), (25.0, 0.0, 51.5)))

    def test_distant_endpoints_do_not_create_a_melee_hit_along_their_path(self):
        self.assertFalse(self.cast((25.0, 0.0, 55.0), (25.0, 0.0, 45.0)))

    def test_vertical_separation_beyond_native_limit_is_rejected(self):
        self.assertFalse(self.cast((25.0, 10.01, 51.0)))

    def test_no_move_packet_uses_actual_player_spawn(self):
        self.assertNotEqual(self.origin, self.combat.encounter.trigger_center)
        self.assertTrue(self.cast((25.0, 0.0, 52.15), first_cast=True))

    def test_out_of_range_explicit_target_does_not_hit_nearby_other_monster(self):
        other = next(a for a in self.combat.monsters if a != self.monster)
        self.combat.monster_positions[other] = (25.0, 0.0, 51.0)
        self.session.gameplay_delivered_monster_positions[other] = (25.0, 0.0, 51.0)
        self.assertFalse(self.cast((25.0, 0.0, 53.0)))

    def test_dead_target_is_not_revived_by_a_nearby_snapshot(self):
        self.combat.monster_health[self.monster] = 0
        self.assertFalse(self.cast((25.0, 0.0, 51.0)))
