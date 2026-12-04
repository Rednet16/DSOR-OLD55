"""Monster pursuit, attacks, return-home state, and vicinity delivery."""

from __future__ import annotations
from dso_server.runtime.player_level import PLAYER_LEVEL_CAP

from contextlib import contextmanager
from functools import lru_cache
import math
import time
import traceback

from dso_server.runtime.context import *
from dso_server.runtime.transport import Session
from dso_server.runtime.monster_runtime_diagnostics import mark_phase
from dso_server.gameplay.local_monster_state import (
    _grounded_spawn_position,
    _load_monster,
    _load_runtime_definition,
    _spawn_group,
)
from dso_server.gameplay.pvp_objectives import (
    battleground_banned_status_effect_ids,
)
from dso_server.gameplay.player_combat_stats import (
    block_chance_for_opponent,
    incoming_damage_multipliers_for_opponent,
    prime_player_combat_database,
)
from dso_server.gameplay.map_collision_terrain import CollisionTerrainError
from dso_server.gameplay.status_modifier_runtime import snapshot_active_status_entries
from dso_server.gameplay.boss_encounter_policy import is_boss_rank
from dso_server.gameplay.pathengine_navigation import NavigationError
from dso_server.services.monster_chase_loop import (
    _FixedRateChaseLoop,
    MONSTER_TICK_IDLE,
    MONSTER_WORLD_ORPHAN_GRACE_SECONDS,
)
from dso_server.services.monster_tick_context import MonsterTickContextService
from dso_server.services.player_owned_resolution_dispatch import (
    PlayerOwnedResolutionDispatchService,
)


POST_COMMIT_FAILURE_LOG_SECONDS = 5.0
# id(source) -> (source, normalized ``ON:`` trigger) for the frozen modifier
# sources every cast filters (~470 on a geared character, ~3 ms unmemoized).
_SOURCE_TRIGGER_CACHE: dict[int, tuple[object, str]] = {}
# (low health, source ids) -> (sources, filtered tuple) when all are frozen.
_CONDITIONAL_SOURCES_CACHE: dict[tuple, tuple] = {}
_post_commit_failure_logged_at: dict[str, float] = {}


@lru_cache(maxsize=4)
def _group_talent_status_catalog(database_path: str):
    """Cache static status programs used by Group Aura cooldown ticks."""

    from dso_server.gameplay.status_modifier_runtime import (
        load_status_modifier_catalog,
    )
    return load_status_modifier_catalog(database_path)


@contextmanager
def _post_commit_step(label: str):
    """Isolate one publication step that runs after the tick committed.

    The simulation has already advanced when fanout starts. A step that
    raised used to abort the rest of the tick, so one bad status packet
    (e.g. a socket proc on every turret hit) suppressed every viewer's
    monster movement and attacks while the loop itself kept ticking: the
    map looked frozen. Log the failure with its traceback (rate-limited per
    step) and let the remaining steps publish.
    """

    try:
        yield
    except Exception:
        now = time.perf_counter()
        if now - _post_commit_failure_logged_at.get(label, -1e9) >= POST_COMMIT_FAILURE_LOG_SECONDS:
            _post_commit_failure_logged_at[label] = now
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] monster tick step {label!r} failed "
                f"after commit; continuing with the remaining fanout:\n"
                f"{traceback.format_exc()}"
            )


# ``!stress`` load-test spawns. Rings start this far from the GM and sit this
# far apart, so the largest wave still lands inside the client's monster
# announcement radius (MONSTER_VISIBILITY_ENTER_RADIUS, 18.5 m).
STRESS_SPAWN_LIMIT = 500
STRESS_SPAWN_INNER_RADIUS = 2.0
STRESS_SPAWN_SPACING = 1.4


def stress_spawn_positions(
        center: tuple[float, float, float], amount: int,
) -> tuple[tuple[float, float, float], ...]:
    """Lay ``amount`` points in rings around ``center``, spacing apart."""

    positions = []
    radius = STRESS_SPAWN_INNER_RADIUS
    while len(positions) < amount:
        count = max(1, int(2.0 * math.pi * radius / STRESS_SPAWN_SPACING))
        # Stagger each ring so neighbours on adjacent rings do not line up.
        offset = (radius / STRESS_SPAWN_SPACING) * 0.5
        for index in range(min(count, amount - len(positions))):
            angle = (index + offset) * 2.0 * math.pi / count
            positions.append((
                float(center[0]) + radius * math.cos(angle),
                float(center[1]),
                float(center[2]) + radius * math.sin(angle),
            ))
        radius += STRESS_SPAWN_SPACING
    return tuple(positions)


class MonsterCombatService(
        PlayerOwnedResolutionDispatchService,
        MonsterTickContextService):
    """Monster pursuit, attacks, return-home state, and vicinity delivery."""

    def _admin_spawn_stress_monsters(
            self, s: Session, amount: int, template_id: str | None = None,
    ) -> tuple[int, str]:
        """Spawn hostile monsters in rings around a GM for load testing.

        Without ``template_id`` the most common ordinary monster of the map
        instance is copied, so its level and client assets already fit the
        map. The actors join the shared encounter like an event wave: they
        are announced to everyone on the instance, fight and drop loot as
        usual, never respawn, and ``!killmobs`` clears them.
        """

        amount = int(amount)
        if not 1 <= amount <= STRESS_SPAWN_LIMIT:
            raise ValueError(f"amount must be from 1 to {STRESS_SPAWN_LIMIT}")
        with s.flow_lock:
            combat = s.gameplay_combat_state
            encounter = s.gameplay_monster_encounter
            move = s.gameplay_last_move
            spawn = s.gameplay_spawn_position
            monster_level = s.gameplay_monster_level
            difficulty = int(s.gameplay_scaling_difficulty or 0)
        if combat is None or encounter is None:
            raise ValueError("the current map has no combat encounter")
        if move is not None:
            center = encounter.coordinate_frame.wire_to_world(
                move.relative_position
            )
        elif spawn is not None:
            center = tuple(float(value) for value in spawn)
        else:
            raise ValueError("your position on this map is not known yet")
        database_path = encounter.static_database_path
        if template_id is None:
            with combat.lock:
                counts: dict[str, int] = {}
                for actor_id in combat.alive_actor_ids:
                    monster = combat.monsters[actor_id]
                    if (
                        monster.invulnerable
                        or is_boss_rank(monster.rank_id)
                        or str(monster.template_id).casefold().startswith(
                            "damage_doll"
                        )
                    ):
                        continue
                    counts[monster.template_id] = (
                        counts.get(monster.template_id, 0) + 1
                    )
            if not counts:
                raise ValueError(
                    "this map has no monster to copy; name one: "
                    "!stress <amount> <templateId>"
                )
            template_id = max(sorted(counts), key=counts.__getitem__)
        if _load_runtime_definition(database_path, template_id, 0) is None:
            raise ValueError(
                f"monster template {template_id!r} has no runtime definition"
            )

        with combat.lock:
            actor_ids = combat.allocate_runtime_actor_ids(amount)
        monsters = []
        definitions = []
        for actor_id, position in zip(
            actor_ids, stress_spawn_positions(center, amount), strict=True,
        ):
            try:
                position = _grounded_spawn_position(
                    encounter.navigation,
                    encounter.terrain,
                    position,
                    reference_position=center,
                    max_horizontal_distance=STRESS_SPAWN_SPACING * 2.0,
                )
            except (NavigationError, CollisionTerrainError, ValueError):
                pass
            definitions.append(
                _load_runtime_definition(database_path, template_id, actor_id)
            )
            monsters.append(_load_monster(
                database_path,
                template_id,
                actor_id,
                position,
                monster_level=monster_level,
                scaling_difficulty=difficulty,
                boss_player_count=encounter.boss_player_count,
            ))
        group = _spawn_group(database_path, tuple(monsters))
        ammo = combat.load_ammo_vulnerabilities(
            database_path, group.spawn_batch.commands
        )
        with combat.lock:
            added = combat.add_runtime_monsters(
                group, definitions, ammo_vulnerabilities=ammo
            )
        viewers = (
            s,
            *(
                peer
                for peer in self._active_gameplay_sessions(
                    map_id=s.gameplay_map, excluding=s, instance_of=s,
                )
                if peer.gameplay_combat_state is combat
            ),
        )
        for viewer in viewers:
            with viewer.flow_lock:
                ready = viewer.gameplay_presence_ready
            if ready:
                self._announce_runtime_group(viewer, combat, group)
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] stress-spawned {len(added)}x "
            f"{template_id} around {s.gameplay_character.name} on "
            f"{s.gameplay_map}"
        )
        return len(added), template_id

    def _admin_kill_all_monsters(self, s: Session) -> int:
        """Resolve every living monster in this shared map instance as a GM kill."""
        combat = s.gameplay_combat_state
        character = s.gameplay_character
        if combat is None or character is None:
            raise ValueError("the current map has no combat encounter")
        attacker_actor_id = (
            s.gameplay_remote_actor_id
            or CharacterService._remote_actor_id(character.character_id)
        )
        server_tick = int(server_time() // 40) & 0xFFFFFFFF
        resolutions = []
        killed_monsters = []
        with combat.lock:
            # Index the periodic status damage by owner once. Scanning the
            # whole table for every actor made the GM kill quadratic in the
            # map population, which is exactly the stress case this command
            # exists for (250 spawned monsters).
            status_damage_by_actor: dict[int, list] = {}
            for key in combat.monster_status_damage:
                status_damage_by_actor.setdefault(int(key[0]), []).append(key)
            for actor_id in combat.alive_actor_ids:
                monster = combat.monsters[actor_id]
                if str(monster.template_id).casefold().startswith("damage_doll"):
                    continue
                previous = int(combat.monster_health.get(actor_id, 0))
                if previous <= 0:
                    continue
                combat.monster_health[actor_id] = 0
                combat.pending_monster_attacks.pop(actor_id, None)
                combat.monster_status_effects.pop(actor_id, None)
                for key in status_damage_by_actor.pop(int(actor_id), ()):
                    combat.monster_status_damage.pop(key, None)
                combat.monster_target_actor_ids.pop(actor_id, None)
                resolutions.append(DamageResolution(
                    target_actor_id=int(actor_id),
                    attacker_actor_id=int(attacker_actor_id),
                    current_health=0,
                    maximum_health=int(monster.maximum_health),
                    damage=previous,
                    killed=True,
                    position=combat.monster_positions[actor_id],
                    server_tick=server_tick,
                    hit_tags=(0,),
                    skill_index=0,
                    source_actor_id=int(attacker_actor_id),
                ))
                killed_monsters.append(monster)
        if not resolutions:
            return 0
        target_sessions = {int(attacker_actor_id): s}
        for peer in self._active_gameplay_sessions(
                map_id=s.gameplay_map, excluding=s, instance_of=s):
            peer_character = peer.gameplay_character
            if peer_character is None or peer.gameplay_combat_state is not combat:
                continue
            peer_actor_id = (
                peer.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(peer_character.character_id)
            )
            target_sessions[int(peer_actor_id)] = peer
        self._dispatch_player_owned_resolutions(
            combat, target_sessions, tuple(resolutions)
        )
        return len(killed_monsters)

    @staticmethod
    def _apply_base_health_regeneration(
            target_sessions, health_regeneration) -> None:
        """Publish passive regeneration through the non-combat vital update.

        Retail never models base regeneration as a Hit. ActorStatsUpdate is a
        uint64 current-health plus float current-resource snapshot and updates
        the HUD without entering ApplyDamage or creating combat text. Explicit
        spell, item, set and life-steal heals continue to use HealingSelf.
        """

        latest_by_actor = {}
        for (
            actor_id,
            _previous_health,
            current_health,
            maximum_health,
            recovered,
        ) in health_regeneration:
            actor_id = int(actor_id)
            previous = latest_by_actor.get(actor_id)
            latest_by_actor[actor_id] = (
                int(current_health),
                int(maximum_health),
                int(recovered) + (0 if previous is None else previous[2]),
            )

        for actor_id, (
            current_health,
            maximum_health,
            recovered,
        ) in latest_by_actor.items():
            target_session = target_sessions.get(int(actor_id))
            if target_session is None:
                continue
            with target_session.flow_lock:
                inventory = target_session.gameplay_inventory
                if inventory is None or target_session.gameplay_death_pending:
                    continue
            published = CharacterService._publish_player_vitals_update(
                target_session,
                target_session.gameplay_combat_state,
                actor_id,
                label="passive-health-regeneration",
            )
            if published is None:
                continue
            current_health, maximum_health, _current_resource = published
            with target_session.flow_lock:
                server_tick = max(
                    int(target_session.gameplay_chase_server_tick),
                    int(target_session.gameplay_last_heal_server_tick) + 1,
                ) & 0xFFFFFFFF
                target_session.gameplay_last_heal_server_tick = server_tick
            CharacterService._update_low_health_socket_state(
                target_session,
                current_health=current_health,
                maximum_health=maximum_health,
                server_tick=server_tick,
                event_seed=recovered,
            )

    @staticmethod
    def _monster_world_has_background_work(combat) -> bool:
        """Whether ``combat`` needs simulating even with no monster in view.

        Player summons and wounded, regenerating players are advanced by the
        map's simulation thread whether or not any viewer has a monster
        spawned, so either makes every session on the instance a possible
        owner of that thread.
        """

        if combat is None:
            return False
        lock = getattr(combat, "lock", None)
        if lock is None:
            now = time.perf_counter()
            return (
                bool(getattr(combat, "player_summons", ()))
                or bool(getattr(combat, "has_regenerating_players", False))
                or bool(getattr(combat, "pending_monster_summons", ()))
                or bool(getattr(combat, "_delayed_monster_summons", ()))
                or any(
                    visual.expires_at > now
                    for visual in getattr(combat, "player_location_visuals", {}).values()
                )
                or bool(getattr(combat, "player_location_owner_auras", ()))
            )
        # ``has_regenerating_players`` iterates the map's health table, which
        # joining and departing players resize under this lock.
        with lock:
            return (
                bool(getattr(combat, "player_summons", ()))
                or bool(getattr(combat, "has_regenerating_players", False))
                or bool(getattr(combat, "pending_monster_summons", ()))
                or bool(getattr(combat, "_delayed_monster_summons", ()))
                or bool(combat.active_player_location_visuals())
                or bool(getattr(combat, "player_location_owner_auras", ()))
            )

    @staticmethod
    def _monster_world_owner(combat, sessions):
        """Elect the session that runs ``combat``'s simulation thread.

        Claiming the world and both re-elections (on a visibility change and
        on departure) must apply this one rule. They used to disagree about
        player summons: the claim counted every session on the instance once a
        summon existed, the re-elections only sessions with spawned monsters.
        The worker that lost its claim to an idle lower-id player then
        re-elected its own session, was refused, and retired -- leaving the
        map with no simulation at all until that idle player acted.
        """

        if combat is None:
            return None
        background = CharacterService._monster_world_has_background_work(
            combat
        )
        candidates = tuple(
            value
            for value in sessions
            if (
                value.connected
                and not value.gameplay_presence_departed
                and value.gameplay_character is not None
                and value.gameplay_combat_state is combat
                and (background or value.gameplay_monsters_spawned)
            )
        )
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda value: int(value.gameplay_character.character_id),
        )

    @staticmethod
    def _live_monster_worker(s: Session) -> bool:
        installed = s.gameplay_chase_timer
        return installed is not None and not (
            isinstance(installed, _FixedRateChaseLoop)
            and installed.has_exited()
        )

    @staticmethod
    def _start_monster_chase(s: Session) -> bool:
        if CharacterService._live_monster_worker(s):
            with s.flow_lock:
                installed = s.gameplay_chase_timer
                if CharacterService._live_monster_worker(s):
                    # That worker may be deciding to retire at this moment;
                    # let it see the request instead of dropping it.
                    if isinstance(installed, _FixedRateChaseLoop):
                        installed.request_restart()
                    return False
            # It released the slot between the two reads; replace it below.
        if (
            s.gameplay_presence_callback is not None
            and not s.gameplay_presence_callback(
                s, ("claim_monster_world",)
            )
        ):
            return False
        claimed_combat = s.gameplay_combat_state
        # Taken before flow_lock: the map lock may not nest inside it.
        background = CharacterService._monster_world_has_background_work(
            claimed_combat
        )
        with s.flow_lock:
            combat = s.gameplay_combat_state
            installed = s.gameplay_chase_timer
            if CharacterService._live_monster_worker(s):
                if isinstance(installed, _FixedRateChaseLoop):
                    installed.request_restart()
                return False
            if (
                not s.connected
                or combat is None
                or combat is not claimed_combat
                or (not s.gameplay_monsters_spawned and not background)
            ):
                return False
            # Generation identifies a map incarnation. Worker restarts must
            # not invalidate in-flight casts; only lifecycle paths bump it.
            generation = s.gameplay_chase_generation
            s.gameplay_chase_last_at = time.perf_counter()
            timer = _FixedRateChaseLoop(s, generation)
            s.gameplay_chase_timer = timer
        try:
            timer.start()
        except Exception:
            with s.flow_lock:
                if s.gameplay_chase_timer is timer:
                    s.gameplay_chase_timer = None
            raise
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] started navmesh monster chase "
            f"at {1.0 / MONSTER_CHASE_INTERVAL_SECONDS:.0f} Hz"
        )
        return True

    @staticmethod
    def _supervise_monster_worlds(server, *, now: float | None = None):
        """Restart the simulation of any map instance left without a worker.

        A map whose only simulation thread is gone freezes silently: the
        monster watchdog can only sample workers that exist, and nothing on
        the casting or movement path re-elects an owner by itself. This runs
        about once a second from the watchdog thread, holds no lock across
        sessions, and acts only on an instance that has stayed orphaned for a
        grace period, so it never races an ordinary hand-off. Returns one
        diagnostic event per recovery or failed recovery.
        """

        now = time.perf_counter() if now is None else float(now)
        registry = getattr(server, "sessions", None)
        if registry is None:
            return ()
        instances = {}
        for session in tuple(registry.values()):
            combat = getattr(session, "gameplay_combat_state", None)
            if combat is None:
                continue
            _combat, members, viewers = instances.setdefault(
                id(combat), (combat, [], [])
            )
            # Any worker counts, even on a session that cannot be elected
            # right now; starting a second one would double the simulation.
            members.append(session)
            if (
                session.connected
                and session.gameplay_mode
                and session.gameplay_initialization_sent
                and session.gameplay_presence_ready
                and not session.gameplay_presence_departed
                and session.gameplay_character is not None
            ):
                viewers.append(session)
        orphans = getattr(server, "_monster_world_orphans", None)
        if orphans is None:
            orphans = server._monster_world_orphans = {}
        for key in tuple(orphans):
            if key not in instances:
                orphans.pop(key, None)
        events = []
        for key, (combat, members, viewers) in instances.items():
            if any(
                CharacterService._live_monster_worker(member)
                for member in members
            ):
                orphans.pop(key, None)
                continue
            owner = CharacterService._monster_world_owner(combat, viewers)
            if owner is None:
                orphans.pop(key, None)
                continue
            # [orphaned since, last failed recovery reported at]
            state = orphans.setdefault(key, [now, None])
            orphaned_for = now - state[0]
            if orphaned_for < MONSTER_WORLD_ORPHAN_GRACE_SECONDS:
                continue
            started = CharacterService._start_monster_chase(owner)
            event = {
                "event": (
                    "orphaned-map-restarted"
                    if started
                    else "orphaned-map-unrecovered"
                ),
                "map": owner.gameplay_map,
                "owner_endpoint": owner.addr,
                "owner_character_id": int(
                    owner.gameplay_character.character_id
                ),
                "players": len(viewers),
                "orphaned_seconds": round(orphaned_for, 3),
            }
            if started:
                orphans.pop(key, None)
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] restarted the orphaned "
                    f"monster simulation of {owner.gameplay_map}: no worker "
                    f"for {orphaned_for:.1f}s; owner character "
                    f"{event['owner_character_id']}, "
                    f"{len(viewers)} player(s) on the instance"
                )
                events.append(event)
            elif state[1] is None or now - state[1] >= 30.0:
                state[1] = now
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] monster simulation of "
                    f"{owner.gameplay_map} has had no worker for "
                    f"{orphaned_for:.1f}s and its elected owner (character "
                    f"{event['owner_character_id']}) refused to start one"
                )
                events.append(event)
        return tuple(events)

    @staticmethod
    def _send_monster_return_home_transition(
            s: Session, transition) -> None:
        start_tick = int(transition.start_tick) & 0xFFFFFFFF
        duration = int(transition.duration_ticks)
        entry = StatusEffectEntry(
            effect_id=int(transition.effect_id),
            field_04=int(transition.instance_id),
            field_0c=(start_tick + duration) & 0xFFFFFFFF,
            field_14=25,
            field_08=start_tick,
            field_18=0,
            field_10=duration,
            field_1c=PLAYER_LEVEL_CAP,
            field_20=int(transition.actor_id),
            # Detailed constructs; no-details + field_25=false removes.
            field_25=False,
            field_26=False,
            field_39=False,
            has_details=bool(transition.active),
            values=(
                (0.0, 0.0, 0.0, 0.0, 0.0)
                if transition.active
                else ()
            ),
        )
        packet = encode_status_effect_batch(
            StatusEffect(False, (entry,)),
            actor_id=transition.actor_id,
        )
        s.send_reliable_ordered(
            packet,
            track=True,
            label=(
                "monster-return-home-add"
                if transition.active
                else "monster-return-home-remove"
            ),
        )
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] MonsterReturnHome "
            f"{'applied to' if transition.active else 'removed from'} "
            f"actor {transition.actor_id}"
        )

    @staticmethod
    def _viewer_actor_id(s: Session, actor_id: int) -> int:
        character = s.gameplay_character
        if character is None:
            return int(actor_id)
        local_server_actor_id = (
            getattr(s, "gameplay_remote_actor_id", None)
            or CharacterService._remote_actor_id(character.character_id)
        )
        return (
            LOCAL_PLAYER_ACTOR_ID
            if int(actor_id) == local_server_actor_id
            else int(actor_id)
        )

    @staticmethod
    def _monster_chase_tick(s: Session, generation: int):
        now = time.perf_counter()
        mark_phase(s, "claim-world")
        callback = s.gameplay_presence_callback
        if callback is not None:
            claim = callback(s, ("claim_monster_world",))
            if not claim:
                # Reconcile the active set either way; only the reason for the
                # failure decides whether this thread is finished.
                callback(s, ("monster_visibility_changed",))
                if claim is None:
                    # No viewer has a spawned monster, so there is nothing to
                    # own yet -- typically the instant an AoE clears the last
                    # visible pack. Retiring on that emptied the map of its
                    # only simulation worker, and nothing on the casting or
                    # damage path ever started another one. Stay idle instead.
                    with s.flow_lock:
                        if generation == s.gameplay_chase_generation:
                            s.gameplay_chase_last_at = now
                    return MONSTER_TICK_IDLE
                # A peer owns the instance now; the event above elected it.
                return False
        mark_phase(s, "target-snapshots")
        targets = (
            callback(s, ("combat_targets",))
            if callback is not None
            else ()
        )
        combat_candidate = s.gameplay_combat_state
        if combat_candidate is None:
            return False
        # Visibility is client-owned while combat state is shared per map.
        # Snapshot the union before taking the simulation lock so the 25 Hz
        # worker never expands back to every monster in the map merely because
        # one actor was active earlier in the session.
        #
        # One pass, one ``flow_lock`` acquisition per viewer. Every gameplay
        # thread contends for those locks, and this worker touches all of them
        # on behalf of the whole map, so each extra pass multiplies the map's
        # exposure to one player's lock hold by the number of players on it.
        candidate_target_sessions = {id(s): s}
        candidate_target_sessions.update(
            (id(target_session), target_session)
            for _actor_id, _position, target_session in targets
            if target_session.gameplay_combat_state is combat_candidate
        )
        (
            spawned_by_viewer,
            visible_monster_actor_ids,
            has_periodic_socket_auras,
        ) = CharacterService._snapshot_monster_tick_viewers(
            candidate_target_sessions, combat_candidate
        )
        if (
            callback is None
            and not visible_monster_actor_ids
            and s.gameplay_monsters_spawned
        ):
            # Historical single-session callers used only the aggregate flag.
            # Preserve that standalone contract without weakening multiplayer,
            # where the per-viewer spawned sets are authoritative.
            with combat_candidate.lock:
                visible_monster_actor_ids.update(
                    combat_candidate.active_monster_actor_ids
                )
            spawned_by_viewer[id(s)] = set(visible_monster_actor_ids)
        # Reliable backpressure is per client, so it must not stop the map.
        # This worker owns the whole instance's simulation: pausing it because
        # the *owner* is behind froze every other player's monsters, which is
        # what a populated map's "monsters stop updating" lag spike was. When
        # a presence callback exists, `monster_activity` suppresses only the
        # movement submission for each backlogged viewer while retaining its latest
        # transforms; attack starts,
        # transitions and Hit/Kill resolutions remain reliable. Without a
        # callback the owner is the only viewer and the two are equivalent.
        if callback is None:
            backlog = s.reliable_backlog_size()
            if backlog >= RELIABLE_BACKLOG_SOFT_LIMIT:
                with s.flow_lock:
                    if (
                        not s.connected
                        or generation != s.gameplay_chase_generation
                    ):
                        return False
                    # Discard elapsed wall time so recovery does not execute a
                    # burst of overdue movement or attacks.
                    s.gameplay_chase_last_at = now
                    if (
                        now - s.last_reliable_backpressure_log_at
                        >= 2.0
                    ):
                        s.last_reliable_backpressure_log_at = now
                        print(
                            f"[{GAMEPLAY_SERVICE_NAME}] paused monster packet "
                            f"production at reliable backlog {backlog}; "
                            f"soft limit={RELIABLE_BACKLOG_SOFT_LIMIT}"
                        )
                return True
        (
            damage_locked_session_ids,
            untargetable_session_ids,
        ) = CharacterService._prepare_victim_feature_gates(
            candidate_target_sessions
        )
        summon_context = CharacterService._prepare_player_summon_cycle_context(
            combat_candidate, targets, now=now
        )
        owner_snapshot = CharacterService._snapshot_monster_tick_owner(
            s, generation, combat_candidate, now=now
        )
        if owner_snapshot is None:
            return False
        combat = combat_candidate
        herald_ring_visuals = []
        last_move = owner_snapshot.last_move
        combat_targets = [
            (actor_id, position, target_session)
            for actor_id, position, target_session in targets
            if target_session.gameplay_combat_state is combat
        ]
        if not combat_targets and last_move is not None:
            character = owner_snapshot.character
            combat_targets = [
                (
                    (
                        (
                            owner_snapshot.remote_actor_id
                            or CharacterService._remote_actor_id(
                                character.character_id
                            )
                        )
                        if character is not None
                        else combat.player_actor_id
                    ),
                    last_move.relative_position,
                    s,
                )
            ]

        # All lazy content lookups and player-stat calculation happen before
        # the authoritative map transaction. The short preflight snapshot is
        # map-owned only and never retains a session lock.
        mark_phase(s, "catalog-preflight")
        CharacterService._prime_monster_tick_catalogs(combat)
        with combat.lock:
            due_attack_actor_ids = frozenset(
                int(attack.target_actor_id)
                for _caster_id, attack in combat.pending_monster_attack_items()
                if attack.due_at <= now
            )
            if combat.encounter.map_id == "pw018_herold_01_boss" and (
                due_attack_actor_ids or combat.player_location_visuals
            ):
                # Meteors, orbit contacts and lingering fire can hit a party
                # member other than the actor named in the cast packet.
                due_attack_actor_ids = frozenset(actor for actor, _, _ in combat_targets)
        mark_phase(s, "target-stats")
        (
            combat_targets,
            due_periodic_auras_by_actor,
            prepared_target_stats,
        ) = CharacterService._prepare_monster_target_inputs(
            combat,
            combat_targets,
            due_attack_actor_ids=due_attack_actor_ids,
            now=now,
        )
        combat_database = (
            prime_player_combat_database(
                combat.encounter.static_database_path
            )
            if prepared_target_stats else None
        )
        target_difficulties = {}
        for target_actor_id, _position, target_session in combat_targets:
            with target_session.flow_lock:
                difficulty = max(
                    int(target_session.gameplay_map_difficulty or 0),
                    int(target_session.gameplay_scaling_difficulty or 0),
                )
            target_difficulties[int(target_actor_id)] = max(
                difficulty,
                int(getattr(combat.encounter, "scaling_difficulty", 0) or 0),
            )

        # Resolve social/PvP relations before the map simulation lock. The
        # aura pass itself is map-owned, but group membership and hostility
        # query session/social state and must not run while that lock is held.
        sessions_by_actor = {
            int(actor_id): target_session
            for actor_id, _position, target_session in combat_targets
        }
        player_sessions = tuple(dict.fromkeys(
            id(target_session) for _actor_id, _position, target_session
            in combat_targets
        ))
        session_by_identity = {
            id(target_session): target_session
            for _actor_id, _position, target_session in combat_targets
        }
        player_sessions = tuple(
            session_by_identity[identity] for identity in player_sessions
        )
        player_allies_by_owner = {}
        hostile_player_actor_ids_by_owner = {}
        lethal_player_actor_ids_by_owner = {}
        for owner_actor_id, _position, owner_session in combat_targets:
            allies = {int(owner_actor_id)}
            group_peers = (
                owner_session.gameplay_presence_callback(
                    owner_session,
                    ("group_peers_in_instance", player_sessions),
                ) or ()
                if owner_session.gameplay_presence_callback is not None
                else ()
            )
            for peer in group_peers:
                peer_character = peer.gameplay_character
                if peer_character is None:
                    continue
                peer_actor_id = int(
                    peer.gameplay_remote_actor_id
                    or CharacterService._remote_actor_id(
                        peer_character.character_id
                    )
                )
                if peer_actor_id in sessions_by_actor:
                    allies.add(peer_actor_id)
            player_allies_by_owner[int(owner_actor_id)] = frozenset(allies)
            if (
                owner_session.gameplay_pvp_enabled
                or owner_session.gameplay_match is not None
            ):
                hostile_ids = frozenset(
                    int(target_actor_id)
                    for target_actor_id, target_session
                    in sessions_by_actor.items()
                    if int(target_actor_id) != int(owner_actor_id)
                    and not CharacterService._pvp_actor_damage_locked(
                        target_session, int(target_actor_id),
                    )
                    and not getattr(
                        target_session, "gameplay_gm_invulnerable", False
                    )
                    and CharacterService._pvp_target_is_hostile(
                        owner_session, target_session,
                    )
                )
                hostile_player_actor_ids_by_owner[int(owner_actor_id)] = (
                    hostile_ids
                )
                lethal_player_actor_ids_by_owner[int(owner_actor_id)] = (
                    frozenset(
                        target_actor_id for target_actor_id in hostile_ids
                        if CharacterService._pvp_lethal_damage_allowed(
                            owner_session,
                            sessions_by_actor[target_actor_id],
                        )
                    )
                )
        player_world_positions = {
            int(actor_id): combat.encounter.coordinate_frame.wire_to_world(
                position
            )
            for actor_id, position, _session in combat_targets
        }
        player_status_entries_by_actor = {}
        player_world_yaws = {}
        for target_actor_id, _position, target_session in combat_targets:
            with target_session.flow_lock:
                last_move = target_session.gameplay_last_move
                if last_move is not None:
                    player_world_yaws[int(target_actor_id)] = float(
                        last_move.yaw
                    )
                player_status_entries_by_actor[int(target_actor_id)] = tuple(
                    (entry, float(expires_at))
                    for (status_actor_id, _effect_id), (entry, expires_at)
                    in tuple(
                        target_session.gameplay_victim_status_effect_instances.items()
                    )
                    if int(status_actor_id) == int(target_actor_id)
                    and float(expires_at) > now
                )
        player_status_aura_visuals = combat.active_player_status_aura_visuals(
            player_status_entries_by_actor,
            player_world_positions,
            now=now,
            server_tick=int(owner_snapshot.server_tick),
            player_yaws=player_world_yaws,
        )
        player_status_aura_visuals = tuple(
            replace(
                visual,
                player_damage_range=(
                    prepared_target_stats[int(visual.owner_actor_id)].minimum_damage,
                    prepared_target_stats[int(visual.owner_actor_id)].maximum_damage,
                ),
            )
            if int(visual.owner_actor_id) in prepared_target_stats
            else visual
            for visual in player_status_aura_visuals
        )

        with combat.lock:
            if (
                not visible_monster_actor_ids
                and not combat.player_summons
                and not combat.has_regenerating_players
                and not has_periodic_socket_auras
                and not combat.active_player_location_visuals(now=now)
                and not combat.player_location_owner_auras
                and not player_status_aura_visuals
                # Authored impacts and monster swings outlive the visible set.
                # Reporting idleness while either is pending would let the
                # worker retire with authoritative work still queued.
                and not combat.pending_runtime_player_hits
                and not combat.pending_monster_attacks
                and not combat.pending_monster_projectile_attacks
                # Status effects can schedule the next encounter wave after
                # the current pack is gone. Keep the empty-viewer fast path
                # from skipping a due spawn; future timers can still wait at
                # the reduced idle cadence.
                and not combat.pending_monster_summons
                and not any(
                    due_at <= now
                    for due_at, _request
                    in combat._delayed_monster_summons
                )
                # A DoT can outlive the direct hit and the monster's visible
                # delivery window. The worker owner is already a connected
                # player, so peer presence is irrelevant here: a solo PvE
                # player still needs every remaining poison/burning tick.
                and not combat.monster_status_damage
            ):
                idle = True
            else:
                idle = False
        if idle:
            # Advance the owner clock even with nothing to simulate. Otherwise
            # the elapsed-time cap in the next active tick turns a quiet
            # stretch into one oversized movement step.
            CharacterService._commit_monster_tick_owner(
                s,
                generation,
                combat,
                owner_snapshot,
                now=now,
            )
            return MONSTER_TICK_IDLE

        mark_phase(s, "simulation")
        with combat.lock:
            elapsed = owner_snapshot.elapsed
            server_tick = owner_snapshot.server_tick
            wanted_actor_ids = {
                actor_id
                for actor_id in set(visible_monster_actor_ids) | set(combat.holdground_targets)
                if (
                    actor_id in combat.monsters
                    and combat.monster_health.get(actor_id, 0) > 0
                )
            }
            inactive_actor_ids = (
                set(combat.active_monster_actor_ids) - wanted_actor_ids
            )
            if inactive_actor_ids:
                combat.deactivate_monsters(
                    tuple(sorted(inactive_actor_ids)), reset=False
                )
            newly_active_actor_ids = (
                wanted_actor_ids - set(combat.active_monster_actor_ids)
            )
            if newly_active_actor_ids:
                combat.activate_monsters(
                    tuple(sorted(newly_active_actor_ids))
                )
            out_of_range_summons = ()
            tick_inputs = {"combat_targets": len(combat_targets)}
            if not combat_targets:
                movements = ()
                attacks = ()
                # The shared world can outlive its last player briefly while
                # delayed player-owned effects finish. Keep the fan-out
                # collections initialized on this empty-viewer path too.
                hostile_resolutions = ()
                resolutions = ()
                player_owned_resolutions = ()
                pvp_summon_resolutions = ()
                support_applications = ()
                location_aura_applications = ()
                location_aura_resolutions = ()
            else:
                living_actor_ids = combat.living_actor_ids
                ordinary_actor_ids = set(living_actor_ids)
                movements = []
                attacks = []
                taunt_claimed_ids: set[int] = set()
                for taunting_summon, taunted_actor_ids in (
                    combat.player_summon_taunt_assignments(now=now)
                ):
                    taunt_claimed_ids.update(taunted_actor_ids)
                    ordinary_actor_ids.difference_update(
                        taunted_actor_ids
                    )
                    taunt_position = (
                        combat.encounter.coordinate_frame.world_to_wire(
                            taunting_summon.position
                        )
                    )
                    movements.extend(combat.advance_monsters(
                        taunt_position,
                        elapsed_seconds=elapsed,
                        server_tick=server_tick,
                        eligible_actor_ids=taunted_actor_ids,
                        now=now,
                    ))
                    attacks.extend(combat.maybe_start_monster_attacks(
                        taunt_position,
                        server_tick=server_tick,
                        now=now,
                        target_actor_id=taunting_summon.actor_id,
                        eligible_actor_ids=taunted_actor_ids,
                    ))
                # A construction that damaged a monster is its new target:
                # the pack charges the Guardian instead of ignoring it.
                for aggro_summon, aggro_actor_ids in (
                    combat.player_summon_aggro_assignments(now=now)
                ):
                    aggro_actor_ids = frozenset(
                        aggro_actor_ids - taunt_claimed_ids
                    )
                    if not aggro_actor_ids:
                        continue
                    ordinary_actor_ids.difference_update(aggro_actor_ids)
                    aggro_position = (
                        combat.encounter.coordinate_frame.world_to_wire(
                            aggro_summon.position
                        )
                    )
                    movements.extend(combat.advance_monsters(
                        aggro_position,
                        elapsed_seconds=elapsed,
                        server_tick=server_tick,
                        eligible_actor_ids=aggro_actor_ids,
                        now=now,
                    ))
                    attacks.extend(combat.maybe_start_monster_attacks(
                        aggro_position,
                        server_tick=server_tick,
                        now=now,
                        target_actor_id=aggro_summon.actor_id,
                        eligible_actor_ids=aggro_actor_ids,
                    ))
                aggro_targets = tuple(
                    target
                    for target in combat_targets
                    if (
                        id(target[2]) not in untargetable_session_ids
                        and bool(
                            spawned_by_viewer.get(id(target[2]), set())
                            .intersection(ordinary_actor_ids)
                        )
                    )
                )
                tick_inputs.update(
                    aggro_targets=len(aggro_targets),
                    living=len(living_actor_ids),
                    ordinary=len(ordinary_actor_ids),
                    untargetable=len(untargetable_session_ids),
                    spawned=max(
                        (
                            len(spawned_by_viewer.get(id(target[2]), ()))
                            for target in combat_targets
                        ),
                        default=0,
                    ),
                )
                assignments = combat.assign_monster_targets(
                    ordinary_actor_ids,
                    tuple((actor_id, combat.encounter.coordinate_frame.wire_to_world(position),
                           spawned_by_viewer.get(id(viewer), set()))
                          for actor_id, position, viewer in aggro_targets),
                )
                for actor_id, scripted_target in tuple(
                    combat.scripted_monster_targets.items()
                ):
                    if actor_id in ordinary_actor_ids:
                        assignments[actor_id] = (
                            LOCAL_PLAYER_ACTOR_ID, scripted_target,
                        )
                # One movement pass preserves the map's A* budget and collision
                # separation while each pack pursues its own nearby player.
                fallback = combat_targets[0][1]
                movements.extend(combat.advance_monsters(
                    fallback, elapsed_seconds=elapsed, server_tick=server_tick,
                    eligible_actor_ids=ordinary_actor_ids, now=now,
                    targets_by_actor=assignments,
                ))
                attacks.extend(combat.maybe_start_monster_attacks(
                    fallback, server_tick=server_tick, now=now,
                    eligible_actor_ids=ordinary_actor_ids,
                    targets_by_actor=assignments,
                    # A multi-meteor falls on every player in its reach.
                    enemy_positions={
                        int(actor_id): (
                            combat.encounter.coordinate_frame.wire_to_world(
                                position
                            )
                        )
                        for actor_id, position, _viewer in aggro_targets
                    },
                ))
                movements.extend(combat.advance_player_summons(
                    elapsed_seconds=elapsed,
                    server_tick=server_tick,
                    now=now,
                    player_positions={
                        actor_id: combat.encounter.coordinate_frame.wire_to_world(position)
                        for actor_id, position, _viewer in combat_targets
                    },
                ))
                movements = tuple(movements)
                attacks = tuple(attacks)
                # Defenders use their own summon health, without entering the
                # player regeneration/resource tables. Resolve them before
                # the last player's pass retires shared area attacks.
                hostile_resolutions = list(combat.resolve_due_holdground_attacks(now=now))
                # Blows a monster aimed at a construction land on it, so a
                # Guardian under fire loses health and can be destroyed.
                hostile_resolutions.extend(
                    combat.resolve_due_player_summon_aggro_attacks(now=now)
                )
                periodic_monster_resolutions = []
                periodic_owner_resolutions = []
                target_stats_by_actor = prepared_target_stats
                monster_damage_multipliers_by_player = {}
                for target_index, (actor_id, position, target_session) in enumerate(
                    combat_targets
                ):
                    incoming_multipliers = 1.0
                    block_chance = 0.0
                    block_damage_reduction = 0.0
                    due_periodic_auras = (
                        due_periodic_auras_by_actor.get(int(actor_id), ())
                    )
                    target_stats = target_stats_by_actor.get(int(actor_id))
                    if target_stats is not None:
                        # The client tooltip recalculates mitigation for the
                        # attacking monster's level and this map's tier. The
                        # cached player snapshot is calculated at player
                        # level, so resolve the threshold once per attacker.
                        mitigation_by_attacker = {}
                        block_chances_by_attacker = {}
                        fallback_level = max(
                            1,
                            int(getattr(
                                target_session.gameplay_character,
                                "level", 1,
                            ) or 1),
                        )
                        difficulty = target_difficulties.get(
                            int(actor_id), 0
                        )

                        def incoming_multipliers(
                            attacker_actor_id, damage_type,
                            *,
                            _stats=target_stats,
                            _fallback_level=fallback_level,
                            _difficulty=difficulty,
                            _mitigation_cache=mitigation_by_attacker,
                        ):
                            if attacker_actor_id is None:
                                return _stats.incoming_damage_multiplier(
                                    damage_type
                                )
                            attacker_id = int(attacker_actor_id)
                            multipliers = _mitigation_cache.get(attacker_id)
                            if multipliers is None:
                                attacker = combat.monsters.get(attacker_id)
                                attacker_level = max(
                                    1,
                                    int(getattr(
                                        attacker, "level", _fallback_level
                                    ) or _fallback_level),
                                )
                                multipliers = dict(
                                    incoming_damage_multipliers_for_opponent(
                                        combat_database,
                                        _stats,
                                        opponent_level=attacker_level,
                                        difficulty=_difficulty,
                                    )
                                )
                                _mitigation_cache[attacker_id] = multipliers
                            normalized = str(damage_type or "Physical").casefold()
                            if normalized == "andermagic":
                                normalized = "darkmagic"
                            return multipliers.get(normalized, 1.0)

                        def block_chance_for_attacker(attacker_actor_id):
                            attacker_id = int(attacker_actor_id)
                            chance = block_chances_by_attacker.get(attacker_id)
                            if chance is None:
                                attacker = combat.monsters.get(attacker_id)
                                attacker_level = max(
                                    1,
                                    int(getattr(
                                        attacker, "level", fallback_level
                                    ) or fallback_level),
                                )
                                chance = block_chance_for_opponent(
                                    combat_database,
                                    target_stats,
                                    opponent_level=attacker_level,
                                    difficulty=difficulty,
                                )
                                block_chances_by_attacker[attacker_id] = chance
                            return chance

                        block_chance = block_chance_for_attacker
                        block_damage_reduction = (
                            target_stats.block_damage_reduction
                        )
                    invulnerable = bool(getattr(
                        target_session, "gameplay_gm_invulnerable", False
                    ))
                    if invulnerable or id(target_session) in damage_locked_session_ids:
                        incoming_multipliers = 0.0
                    monster_damage_multipliers_by_player[int(actor_id)] = (
                        incoming_multipliers
                    )
                    hostile_resolutions.extend(
                        combat.resolve_due_monster_attacks(
                            position,
                            now=now,
                            player_actor_id=actor_id,
                            incoming_damage_multiplier=incoming_multipliers,
                            block_chance=block_chance,
                            block_damage_reduction=(
                                block_damage_reduction
                            ),
                            finalize_area_attacks=(
                                target_index == len(combat_targets) - 1
                            ),
                            herald_ring_visuals=herald_ring_visuals,
                        )
                    )
                    # Standing in a boss's flood, quake or breath.
                    hostile_resolutions.extend(
                        combat.resolve_monster_location_auras(
                            position,
                            player_actor_id=actor_id,
                            now=now,
                            incoming_damage_multiplier=incoming_multipliers,
                        )
                    )
                    if due_periodic_auras:
                        world_position = (
                            combat.encounter.coordinate_frame.wire_to_world(
                                position
                            )
                        )
                        monster_ticks, owner_ticks = (
                            combat.resolve_socket_periodic_auras(
                                actor_id,
                                world_position,
                                tuple(due_periodic_auras),
                                player_damage_range=(
                                    target_stats.minimum_damage,
                                    target_stats.maximum_damage,
                                ),
                                player_incoming_damage_multipliers=(
                                    target_stats.incoming_damage_multipliers
                                ),
                                player_invulnerable=invulnerable,
                                now=now,
                                server_tick=server_tick,
                            )
                        )
                        periodic_monster_resolutions.extend(monster_ticks)
                        periodic_owner_resolutions.extend(owner_ticks)
                hostile_resolutions.extend(periodic_owner_resolutions)
                hostile_resolutions = tuple(hostile_resolutions)
                reflected_resolutions = tuple(
                    reflected
                    for hostile in hostile_resolutions
                    for target_stats in (
                        target_stats_by_actor.get(
                            int(hostile.target_actor_id)
                        ),
                    )
                    if target_stats is not None
                    for reflected in (
                        combat.reflect_player_damage(
                            hostile,
                            player_actor_id=int(hostile.target_actor_id),
                            fraction=(
                                target_stats.damage_reflection_fraction
                            ),
                        ),
                    )
                    if reflected is not None
                )
                (
                    out_of_range_summons,
                    summon_attacks,
                    summon_resolutions,
                    pvp_summon_resolutions,
                    support_applications,
                ) = CharacterService._resolve_player_summon_cycle(
                    combat,
                    combat_targets,
                    player_world_positions,
                    server_tick=server_tick,
                    now=now,
                    hostile_player_actor_ids_by_owner=summon_context[0],
                    player_damage_multipliers=summon_context[1],
                    lethal_player_actor_ids_by_owner=summon_context[2],
                )
                (
                    location_aura_resolutions,
                    location_aura_applications,
                ) = (
                    combat.apply_player_location_auras(
                        now=now, server_tick=server_tick,
                        player_positions=player_world_positions,
                        player_yaws=player_world_yaws,
                        player_allies_by_owner=player_allies_by_owner,
                        hostile_player_actor_ids_by_owner=(
                            hostile_player_actor_ids_by_owner
                        ),
                        lethal_player_actor_ids_by_owner=(
                            lethal_player_actor_ids_by_owner
                        ),
                        player_stats_by_actor=target_stats_by_actor,
                        monster_damage_multipliers_by_player=(
                            monster_damage_multipliers_by_player
                        ),
                        player_status_aura_visuals=(
                            player_status_aura_visuals
                        ),
                    )
                )
                status_resolutions = (
                    combat.resolve_due_monster_status_damage(
                        now=now, server_tick=server_tick
                    )
                )
                attacks = tuple(attacks) + tuple(summon_attacks)
                # Autonomous summons and status ticks are still owned by a
                # player.  They must use the player-combat dispatch path so
                # elemental combat text, lethal actor cleanup, and loot all
                # behave exactly like a direct spell impact.  Sending them
                # as monster activity mislabeled the source and left dead
                # actors registered in each viewer's vicinity set.
                resolutions = tuple(hostile_resolutions)
                player_owned_resolutions = (
                    tuple(summon_resolutions)
                    + tuple(location_aura_resolutions)
                    + tuple(status_resolutions)
                    + tuple(periodic_monster_resolutions)
                    + reflected_resolutions
                )
            out_of_range_actor_ids = {
                int(summon.actor_id)
                for summon in out_of_range_summons
            }
            summon_aura_refreshes = tuple(
                command
                for command in combat.due_player_summon_aura_refreshes(
                    server_tick=server_tick
                )
                if int(command.actor_id) not in out_of_range_actor_ids
            )
            if out_of_range_actor_ids:
                attacks = tuple(
                    attack
                    for attack in attacks
                    if int(attack.attacker_actor_id)
                    not in out_of_range_actor_ids
                )
            return_home_transitions = (
                combat.drain_return_home_transitions()
            )
            combat.release_due_monster_summons(now=now)
            monster_summons = tuple(combat.pending_monster_summons)
            combat.pending_monster_summons.clear()
            health_regeneration = combat.regenerate_players(now=now)
            resource_regeneration = (
                combat.regenerate_player_resources(now=now)
            )

        mark_phase(s, "commit-owner")
        if not CharacterService._commit_monster_tick_owner(
            s,
            generation,
            combat,
            owner_snapshot,
            now=now,
        ):
            return False

        if monster_summons and callback is not None:
            callback(s, ("monster_summons", monster_summons))

        mark_phase(s, "console-heartbeat")
        CharacterService._report_monster_control(
            combat, movements, attacks, tick_inputs
        )

        mark_phase(s, "resolution-fanout")
        target_sessions = {
            actor_id: target_session
            for actor_id, _position, target_session in combat_targets
        }
        for actor_id, effect, position, yaw in herald_ring_visuals:
            for viewer in target_sessions.values():
                CharacterService._send_entity_status_effects(
                    viewer, (effect,), actor_id=actor_id, server_tick=server_tick,
                    position=position, yaw=yaw, label="herald-nova-ring",
                )

        # Player summon UserStatusEffects travel on MonsterAttack for client
        # playback, but their enemy auras also need an authoritative server
        # location visual. That visual is what applies Tesla's lightning DoT
        # and Tactical Turret's support-missile blast to nearby enemies.
        for attack in summon_attacks:
            summon = combat.player_summons.get(
                int(attack.attacker_actor_id)
            )
            if summon is None:
                continue
            geometry = combat._load_player_skill_geometry(
                int(attack.skill_index)
            )
            if geometry is not None:
                from dso_server.gameplay.minion_auras import (
                    minion_geometry_overrides,
                    minion_modifier_sources,
                )
                hosted_sources = minion_modifier_sources(
                    combat, int(summon.actor_id), now=now
                )
                geometry = combat._modified_player_skill_geometry(
                    geometry,
                    tuple(summon.modifier_sources) + hosted_sources,
                )
                geometry = minion_geometry_overrides(
                    combat,
                    geometry,
                    hosted_sources,
                    summon.modifier_sources,
                )
            effect_candidates = list(attack.user_status_effects)
            if geometry is not None:
                effect_candidates.extend(geometry.location_status_effects)
                effect_candidates.extend(geometry.location_visual_effects)
                effect_candidates.extend(geometry.bullet_death_effects)
                effect_candidates.extend(
                    geometry.bullet_death_visual_effects
                )
            effects = tuple({
                int(effect.effect_id): effect
                for effect in effect_candidates
                if float(getattr(effect, "aura_radius", 0.0)) > 0.0
                and "enemies" in {
                    value.strip().casefold()
                    for value in str(
                        getattr(effect, "aura_targets", "")
                    ).replace(",", ";").split(";")
                }
                and combat._effect_applies(
                    effect,
                    cast_id=int(attack.cast_id),
                    killed=False,
                )
            }.values())
            if not effects:
                continue
            owner_actor_id = int(summon.owner_actor_id)
            owner_session = target_sessions.get(owner_actor_id)
            if owner_session is None:
                continue
            impact_at_owner = int(attack.target_actor_id) == owner_actor_id
            position = (
                tuple(float(value) for value in attack.target_position[:3])
                if impact_at_owner
                else tuple(float(value) for value in summon.position)
            )
            CharacterService._schedule_player_location_visuals(
                owner_session,
                combat,
                effects,
                position=position,
                yaw=(0.0 if impact_at_owner else float(summon.yaw)),
                server_tick=int(attack.server_tick),
                owner_actor_id=owner_actor_id,
                cast_id=int(attack.cast_id),
                delay_seconds=max(0.0, float(attack.due_at) - now),
                source_skill_index=int(attack.skill_index),
                player_damage_range=tuple(summon.player_damage_range),
                player_pvp_damage_range=summon.pvp_damage_range,
                critical_hit_chance=float(summon.critical_hit_chance),
                critical_damage_multiplier=float(
                    summon.critical_damage_multiplier
                ),
            )
        death_save_events = []
        death_saved_actor_ids = set()
        # PvE monster hits and hosted auras can kill a player too. Resolve
        # that player's authored ON:Die passive chain after leaving the map
        # transaction, then place its aura at the death position under the
        # dead player's actor ownership (Deathcry / Supernova).
        def resolve_player_death_auras(values):
            resolved = []
            for resolution in values:
                target_actor_id = int(resolution.target_actor_id)
                target_session = target_sessions.get(target_actor_id)
                if resolution.killed and target_session is not None:
                    if target_actor_id in death_saved_actor_ids:
                        with combat.lock:
                            health = combat.player_health.get(target_actor_id)
                            current = int(health[0]) if health else 0
                            maximum = int(health[1]) if health else int(
                                resolution.maximum_health
                            )
                            current = max(
                                0, current - max(0, int(resolution.damage))
                            )
                            if health is not None:
                                health[0] = current
                            if target_actor_id == combat.player_actor_id:
                                combat.player_current_health = current
                        with target_session.flow_lock:
                            if target_session.gameplay_inventory is not None:
                                target_session.gameplay_inventory.health_points = float(
                                    current
                                )
                        resolution = replace(
                            resolution,
                            current_health=current,
                            maximum_health=max(1, maximum),
                            killed=current <= 0,
                        )
                    else:
                        resolution_batch, save_events = (
                            CharacterService._rescue_wisdom_death_trigger(
                                target_session, (resolution,)
                            )
                        )
                        resolution = resolution_batch[0]
                        if save_events:
                            death_saved_actor_ids.add(target_actor_id)
                            death_save_events.extend(
                                (target_session, server_tick, event_seed)
                                for server_tick, event_seed in save_events
                            )
                existing_triggered = tuple(
                    getattr(resolution, "triggered_location_effects", ())
                )
                if existing_triggered:
                    owner_id = (
                        resolution.triggered_location_owner_actor_id
                        if resolution.triggered_location_owner_actor_id is not None
                        else (
                            resolution.source_actor_id
                            if resolution.source_actor_id is not None
                            else resolution.attacker_actor_id
                        )
                    )
                    owner_session = target_sessions.get(int(owner_id))
                    owner_stats = prepared_target_stats.get(int(owner_id))
                    if owner_session is not None:
                        damage_range = (
                            (owner_stats.minimum_damage, owner_stats.maximum_damage)
                            if owner_stats is not None else (1.0, 1.0)
                        )
                        CharacterService._activate_triggered_location_effects(
                            owner_session, combat, resolution,
                            player_damage_range=damage_range,
                        )
                    resolved.append(resolution)
                    continue
                if not resolution.killed or target_session is None:
                    resolved.append(resolution)
                    continue
                status_sources = CharacterService._active_skill_modifier_sources(
                    target_session
                )
                effect_ids = tuple(
                    int(source.effect_id)
                    for source in status_sources
                    if hasattr(source, "effect_id")
                ) + tuple(
                    int(effect.effect_id)
                    for effect in resolution.victim_status_effects
                )
                triggered = combat.status_event_location_effects(
                    effect_ids, "die",
                    cast_id=int(resolution.server_tick) * 257 + target_actor_id,
                    event_host_actor_id=target_actor_id,
                    event_host_is_player=True,
                )
                if triggered:
                    resolution = replace(
                        resolution,
                        triggered_location_effects=tuple(triggered),
                        triggered_location_owner_actor_id=target_actor_id,
                    )
                    target_stats = prepared_target_stats.get(target_actor_id)
                    if target_stats is not None:
                        CharacterService._activate_triggered_location_effects(
                            target_session, combat, resolution,
                            player_damage_range=(
                                target_stats.minimum_damage,
                                target_stats.maximum_damage,
                            ),
                        )
                resolved.append(resolution)
            return tuple(resolved)

        hostile_resolutions = resolve_player_death_auras(hostile_resolutions)
        location_aura_resolutions = resolve_player_death_auras(
            location_aura_resolutions
        )
        pvp_summon_resolutions = resolve_player_death_auras(
            pvp_summon_resolutions
        )
        # Non-player-owned location auras (notably monster death explosions)
        # can damage players. They are produced by apply_player_location_auras,
        # but must use the monster-hit fanout: the player-owned dispatcher
        # looks up the source as an owning player and drops unmapped sources.
        nonplayer_player_aura_hit_ids = {
            id(resolution)
            for resolution in location_aura_resolutions
            if int(resolution.target_actor_id) in target_sessions
            and int(
                resolution.source_actor_id
                if resolution.source_actor_id is not None
                else resolution.attacker_actor_id
            ) not in target_sessions
        }
        if nonplayer_player_aura_hit_ids:
            hostile_resolutions = tuple(hostile_resolutions) + tuple(
                resolution
                for resolution in location_aura_resolutions
                if id(resolution) in nonplayer_player_aura_hit_ids
            )
        resolutions = tuple(hostile_resolutions)
        player_owned_resolutions = (
            tuple(summon_resolutions)
            + tuple(
                resolution
                for resolution in location_aura_resolutions
                if id(resolution) not in nonplayer_player_aura_hit_ids
            )
            + tuple(status_resolutions)
            + tuple(periodic_monster_resolutions)
            + tuple(reflected_resolutions)
        )
        pvp_location_aura_resolutions = tuple(
            resolution for resolution in location_aura_resolutions
            if (
                int(resolution.target_actor_id) in target_sessions
                and int(resolution.source_actor_id or resolution.attacker_actor_id)
                in target_sessions
                and int(resolution.source_actor_id or resolution.attacker_actor_id)
                != int(resolution.target_actor_id)
            )
        )
        if pvp_location_aura_resolutions:
            pvp_location_ids = {
                id(resolution) for resolution in pvp_location_aura_resolutions
            }
            player_owned_resolutions = tuple(
                resolution for resolution in player_owned_resolutions
                if id(resolution) not in pvp_location_ids
            )
        resolutions = tuple(
            replace(
                resolution,
                victim_status_effects=(
                    CharacterService._filter_player_status_effects(
                        target_sessions[int(resolution.target_actor_id)],
                        resolution.victim_status_effects,
                    )
                ),
            )
            if int(resolution.target_actor_id) in target_sessions
            else resolution
            for resolution in resolutions
        )
        # A hit cancels the victim's switch-character countdown.
        for resolution in resolutions:
            if int(getattr(resolution, "damage", 0)) > 0:
                victim = target_sessions.get(int(resolution.target_actor_id))
                if victim is not None:
                    CharacterService._cancel_home_teleport(
                        victim, "attacked by monster"
                    )
        with _post_commit_step("health-regeneration"):
            CharacterService._apply_base_health_regeneration(
                target_sessions, health_regeneration
            )
        with _post_commit_step("resource-regeneration"):
            CharacterService._apply_base_resource_regeneration(
                target_sessions, resource_regeneration
            )
        with _post_commit_step("pvp-summon-resolutions"):
            CharacterService._dispatch_pvp_summon_resolutions(
                combat, target_sessions, pvp_summon_resolutions
            )
        with _post_commit_step("pvp-location-aura-resolutions"):
            CharacterService._dispatch_pvp_summon_resolutions(
                combat, target_sessions, pvp_location_aura_resolutions
            )
        with _post_commit_step("location-aura-applications"):
            CharacterService._dispatch_location_aura_applications(
                target_sessions, location_aura_applications
            )
        with _post_commit_step("player-owned-resolutions"):
            CharacterService._dispatch_player_owned_resolutions(
                combat, target_sessions, player_owned_resolutions
            )
        for summon in out_of_range_summons:
            owner_session = target_sessions.get(summon.owner_actor_id)
            if owner_session is None:
                continue
            with _post_commit_step("summon-owner-range-expiry"):
                CharacterService._expire_player_summon(
                    owner_session,
                    owner_session.gameplay_chase_generation,
                    (
                        "player-summon-owner-range",
                        int(summon.actor_id),
                    ),
                    int(summon.actor_id),
                )
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] despawning "
                    f"{summon.definition.monster_template_id} "
                    f"{summon.actor_id}: owner crossed "
                    f"{summon.definition.owner_despawn_range:.1f}-unit range"
                )
        for killed_summon_actor_id in sorted({
            int(resolution.target_actor_id)
            for resolution in resolutions
            if resolution.killed
            and int(resolution.target_actor_id) in combat.player_summons
        }):
            killed_summon = combat.player_summons.get(
                killed_summon_actor_id
            )
            if killed_summon is None:
                continue
            owner_session = target_sessions.get(
                int(killed_summon.owner_actor_id)
            )
            if owner_session is None:
                continue
            with _post_commit_step("player-summon-slain-expiry"):
                CharacterService._expire_player_summon(
                    owner_session,
                    owner_session.gameplay_chase_generation,
                    (
                        "player-summon-slain",
                        killed_summon_actor_id,
                    ),
                    killed_summon_actor_id,
                )
        for application in support_applications:
            target_session = target_sessions.get(
                application.target_actor_id
            )
            with _post_commit_step("summon-support-status-effects"):
                if target_session is None:
                    if application.target_actor_id in combat.player_summons:
                        for viewer in {id(v): v for v in target_sessions.values()}.values():
                            CharacterService._send_entity_status_effects(
                                viewer, application.status_effects,
                                actor_id=application.target_actor_id,
                                server_tick=application.server_tick,
                                label="player-summon-causer-status-effects",
                            )
                    continue
                if int(getattr(application, "healed_amount", 0)) > 0:
                    with target_session.flow_lock:
                        inventory = target_session.gameplay_inventory
                        if inventory is not None:
                            inventory.health_points = float(
                                application.current_health
                            )
                            heal_tick = max(
                                int(application.server_tick),
                                int(target_session.gameplay_chase_server_tick),
                                int(target_session.gameplay_last_heal_server_tick) + 1,
                            ) & 0xFFFFFFFF
                            target_session.gameplay_last_heal_server_tick = heal_tick
                        else:
                            heal_tick = None
                    if inventory is not None:
                        CharacterService._send_player_heal_transition(
                            target_session,
                            current_health=int(application.current_health),
                            maximum_health=int(application.maximum_health),
                            recovered=int(application.healed_amount),
                            server_tick=heal_tick,
                            label="player-summon-heal",
                        )
                if application.status_effects:
                    CharacterService._send_player_skill_status_effects(
                        target_session,
                        application.status_effects,
                        server_tick=application.server_tick,
                        label="player-summon-support-status-effects",
                    )

        if summon_aura_refreshes:
            with _post_commit_step("summon-aura-refreshes"):
                if callback is not None:
                    callback(
                        s,
                        (
                            "player_summon_aura_refresh",
                            summon_aura_refreshes,
                        ),
                    )
                else:
                    CharacterService._send_player_summon_aura_refreshes_to(
                        s, summon_aura_refreshes
                    )

        mark_phase(s, "monster-activity-fanout")
        with _post_commit_step("monster-activity-fanout"):
            if callback is not None:
                callback(
                    s,
                    (
                        "monster_activity",
                        combat,
                        movements,
                        attacks,
                        return_home_transitions,
                        resolutions,
                    ),
                )
            else:
                CharacterService._send_monster_activity_to(
                    s,
                    combat,
                    movements,
                    attacks,
                    return_home_transitions,
                    resolutions,
                )

        for target_session, server_tick, event_seed in death_save_events:
            with _post_commit_step("second-chance-event"):
                CharacterService._dispatch_socket_event(
                    target_session,
                    "nohealth",
                    server_tick=int(server_tick),
                    event_seed=int(event_seed),
                )
        mark_phase(s, "socket-status-updates")
        for resolution in resolutions:
            target_session = target_sessions.get(
                int(resolution.target_actor_id)
            )
            if target_session is None:
                continue
            with _post_commit_step("socket-status-updates"):
                if (
                    int(getattr(resolution, "damage", 0)) > 0
                    and CharacterService._player_is_frozen(target_session)
                ):
                    CharacterService._dispatch_socket_event(
                        target_session,
                        "hitfrost",
                        server_tick=int(resolution.server_tick),
                        event_seed=(
                            int(resolution.attacker_actor_id)
                            ^ int(resolution.skill_index)
                        ),
                    )
                if bool(getattr(resolution, "blocked", False)):
                    CharacterService._dispatch_socket_event(
                        target_session,
                        "hitblocked",
                        server_tick=int(resolution.server_tick),
                        event_seed=(
                            int(resolution.attacker_actor_id)
                            ^ int(resolution.skill_index)
                        ),
                    )
                if combat.status_sources_have_group(
                    getattr(resolution, "victim_status_effects", ()),
                    ("disabled",),
                ):
                    CharacterService._dispatch_socket_event(
                        target_session,
                        "disabled",
                        server_tick=int(resolution.server_tick),
                        event_seed=(
                            int(resolution.attacker_actor_id)
                            ^ int(resolution.skill_index)
                        ),
                    )
                if bool(getattr(resolution, "killed", False)):
                    CharacterService._dispatch_socket_event(
                        target_session,
                        "nohealth",
                        server_tick=int(resolution.server_tick),
                        event_seed=(
                            int(resolution.attacker_actor_id)
                            ^ int(resolution.skill_index)
                        ),
                    )
                CharacterService._update_low_health_socket_state(
                    target_session,
                    current_health=int(resolution.current_health),
                    maximum_health=int(resolution.maximum_health),
                    server_tick=int(resolution.server_tick),
                    event_seed=int(resolution.attacker_actor_id),
                )
        mark_phase(s, "console-attacks")
        if attacks and (
            VERBOSE_PACKET_LOGGING
            or now - s.gameplay_last_monster_attack_log_at >= 1.0
        ):
            s.gameplay_last_monster_attack_log_at = now
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] started autonomous attack(s) "
                + ", ".join(
                    f"{(
                        value.definition.resource_id
                        if value.definition is not None
                        else (
                            combat.monsters[
                                value.attacker_actor_id
                            ].attack.resource_id
                            if value.attacker_actor_id in combat.monsters
                            # Living player summons are kept apart from
                            # monsters; only a missing actor has expired.
                            else "player-summon:"
                            + combat.player_summons[
                                value.attacker_actor_id
                            ].definition.monster_template_id
                            if value.attacker_actor_id in combat.player_summons
                            else "expired-player-summon"
                        )
                    )}"
                    f"/0x{value.command_id:02x}"
                    f"@{value.attacker_actor_id}"
                    f"#skill={value.skill_index}"
                    f"#cast={value.cast_id}"
                    f"#tick={value.server_tick}"
                    for value in attacks
                )
            )
        if VERBOSE_PACKET_LOGGING:
            for resolution in resolutions:
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] monster actor "
                    f"{resolution.attacker_actor_id} hit "
                    f"player for {resolution.damage}; health="
                    f"{resolution.current_health}/{resolution.maximum_health}"
                )
        return True

    @staticmethod
    def _expire_runtime_status_effects(s: Session) -> None:
        """Drop lapsed runtime buffs and reconcile the vitals they changed.

        Shared by the full modifier-source build and by the cheap
        effect-id-only walk that answers the ActorFeature gates, so both see
        the same expiry instant and neither can observe a stale buff.
        """

        now = time.perf_counter()
        candidates = tuple(
            instance_id
            for instance_id, (_entry, expires_at)
            in tuple(s.gameplay_runtime_status_effects.items())
            if expires_at is not None and expires_at <= now
        )
        if not candidates:
            return
        tracked = getattr(s, "gameplay_item_set_programs", {})
        set_expiries = tuple((identity, tracked[identity]) for identity in candidates if identity in tracked)
        if set_expiries:
            from dso_server.services.item_set_programs import stop_item_set_effects
            generation = s.gameplay_chase_generation
            for identity, definition in set_expiries:
                stop_item_set_effects(s, (definition.effect_id,), server_tick=s.gameplay_chase_server_tick,
                                     reason="done", expected_instance_id=identity,
                                     expected_generation=generation)
            candidates = tuple(identity for identity in candidates if identity not in dict(set_expiries))
            if not candidates:
                return
        with s.flow_lock:
            # Another cast can refresh an occurrence between the read-only
            # snapshot and this mutation. Never remove its renewed lease.
            expired = False
            for instance_id in candidates:
                current = s.gameplay_runtime_status_effects.get(instance_id)
                if (
                    current is not None
                    and current[1] is not None
                    and current[1] <= now
                ):
                    s.gameplay_runtime_status_effects.pop(instance_id)
                    expired = True
            combat = s.gameplay_combat_state
        # Vitals reconciliation can acquire the map lock and send packets.
        # Never run it under flow_lock or invalidate unchanged equipment.
        if expired and combat is not None:
            CharacterService._refresh_player_combat_vitals(
                s, inventory_changed=False,
            )
            # Summons retain a snapshot of their owner's modifier sources.
            # Rebuild it on expiry so temporary Fairy Fire cannot persist.
            # This lookup can call the presence handler, which acquires
            # session.flow_lock while collecting nearby party members. Keep
            # it outside that non-reentrant lock to avoid reacquiring it.
            modifier_sources = tuple(
                CharacterService._active_skill_modifier_sources(s)
            )
            with s.flow_lock:
                owner_actor_id = int(
                    getattr(s, "gameplay_remote_actor_id", 0)
                    or combat.player_actor_id
                )
            with combat.lock:
                for actor_id, summon in tuple(combat.player_summons.items()):
                    if int(summon.owner_actor_id) == owner_actor_id:
                        combat.player_summons[actor_id] = replace(
                            summon, modifier_sources=modifier_sources,
                        )

    @staticmethod
    def _active_status_effect_ids(s: Session) -> tuple[int, ...]:
        """Return the sorted effect ids of every live status source.

        The ActorFeature gates only ever need effect ids, but they used to get
        them by building the complete modifier-source tuple: every persistent,
        item-set, socket and runtime entry, plus the item-set modifier list and
        a ``parse_socket_modifier`` call per socket cast rule -- none of which
        carry an ``effect_id`` at all. The map's simulation thread does this
        once per viewer per 25 Hz tick, so on a populated map that discarded
        work scaled with the player count.
        """

        CharacterService._expire_runtime_status_effects(s)
        banned_ids = CharacterService._battleground_banned_status_effect_ids(s)
        return tuple(sorted(
            int(source.effect_id)
            for group in (
                tuple(s.gameplay_persistent_status_effects.values()),
                tuple(s.gameplay_item_set_effects.values()),
                tuple(s.gameplay_socket_effects.values()),
                (
                    entry
                    for entry, _expires_at
                    in tuple(s.gameplay_runtime_status_effects.values())
                ),
            )
            for source in group
            if (hasattr(source, "effect_id")
                and int(source.effect_id) not in banned_ids)
        ))

    @staticmethod
    def _battleground_banned_status_effect_ids(s: Session) -> frozenset[int]:
        """Return the DB-authored banned effect ids for this active match."""

        match = getattr(s, "gameplay_match", None)
        if match is None:
            return frozenset()
        combat = getattr(s, "gameplay_combat_state", None)
        path = getattr(
            getattr(combat, "encounter", None),
            "static_database_path",
            DEFAULT_STATIC_DB_PATH,
        )
        return battleground_banned_status_effect_ids(
            str(path), match.battleground_id,
        )

    @staticmethod
    def _active_skill_modifier_sources(s: Session) -> tuple[object, ...]:
        """Return unexpired player effects plus active set/socket rules."""

        CharacterService._expire_runtime_status_effects(s)
        victim_sources = tuple(
            CharacterService._active_pvp_victim_modifier_sources(s)
        )
        banned_ids = CharacterService._battleground_banned_status_effect_ids(s)
        if banned_ids:
            victim_sources = tuple(
                source for source in victim_sources
                if int(getattr(source, "effect_id", -1)) not in banned_ids
            )
        # Entries are immutable; copy each container before iterating. Pure
        # modifier reads must not hold gameplay locks during evaluation.
        sources = (
            snapshot_active_status_entries(
                dict(s.gameplay_persistent_status_effects),
                dict(getattr(s, "gameplay_timed_status_effect_expiries", {})),
                dict(s.gameplay_runtime_status_effects),
                dict(s.gameplay_item_set_effects),
                dict(s.gameplay_socket_effects),
            )
            + tuple(getattr(s.gameplay_item_set_evaluation, "modifiers", ()))
        )
        if banned_ids:
            sources = tuple(
                source for source in sources
                if int(getattr(source, "effect_id", -1)) not in banned_ids
            )
        cast_rules = tuple(
            getattr(s.gameplay_socket_effect_evaluation, "cast_rules", ())
        )
        group_aura_sources = ()
        character = getattr(s, "gameplay_character", None)
        combat = getattr(s, "gameplay_combat_state", None)
        path = getattr(
            getattr(combat, "encounter", None),
            "static_database_path",
            DEFAULT_STATIC_DB_PATH,
        )
        nearby_grouped_sessions = []
        callback = getattr(s, "gameplay_presence_callback", None)
        if callback is not None and character is not None:
            target_rows = callback(s, ("combat_targets",)) or ()
            # Presence has already scoped these sessions to the same map
            # instance. Do not also require the exact same combat-state
            # object here: a party member may still be initializing that
            # object, while their in-range Group talents must activate as
            # soon as the presence and position snapshots are available.
            peers = tuple(
                peer for _actor_id, _position, peer in target_rows
                if peer is not s
            )
            group_peers = callback(
                s, ("group_peers_in_instance", peers)
            ) or ()
            from dso_server.services.presence_movement import (
                remote_player_position,
            )
            with s.flow_lock:
                source_position = remote_player_position(s)
            if source_position is not None:
                from dso_server.gameplay.group_talents import GROUP_TALENT_RANGE
                for peer in group_peers:
                    with peer.flow_lock:
                        peer_position = remote_player_position(peer)
                    if peer_position is None:
                        continue
                    distance = math.hypot(
                        float(source_position[0])
                        - float(peer_position[0]),
                        float(source_position[2])
                        - float(peer_position[2]),
                    )
                    if distance <= GROUP_TALENT_RANGE:
                        nearby_grouped_sessions.append(peer)
        group_active = bool(nearby_grouped_sessions)
        grouped_sessions = (
            [s, *nearby_grouped_sessions] if group_active else []
        )
        if not group_active:
            from dso_server.gameplay.group_talents import (
                group_talent_effect_ids,
            )
            inactive_group_effects = group_talent_effect_ids(path)
            sources = tuple(
                source for source in sources
                if int(getattr(source, "effect_id", -1))
                not in inactive_group_effects
            )
        aura_signature = tuple(
            (
                int(getattr(
                    getattr(peer, "gameplay_character", None),
                    "character_id", 0,
                )),
                max(1, int(getattr(
                    getattr(peer, "gameplay_character", None),
                    "level", 1,
                ))),
                int(getattr(peer, "gameplay_remote_actor_id", 0) or 0),
                tuple(
                    (str(entry.resource_id), int(entry.field_00))
                    for entry in (
                        tuple(peer.gameplay_talent_categories[2].selected_skills)
                        if len(peer.gameplay_talent_categories) > 2 else ()
                    )
                    if str(entry.resource_id).casefold().startswith(
                        "trait_groupaura_"
                    )
                ),
            )
            for peer in grouped_sessions
            if getattr(peer, "gameplay_character", None) is not None
        )
        cached_aura = getattr(s, "_gameplay_group_aura_source_cache", None)
        if cached_aura is not None and cached_aura[0] == aura_signature:
            group_aura_sources = cached_aura[1]
        else:
            from dso_server.gameplay.group_talents import (
                group_aura_modifier_sources,
            )
            group_aura_sources = group_aura_modifier_sources(
                path, grouped_sessions,
            )
            s._gameplay_group_aura_source_cache = (
                aura_signature, group_aura_sources,
            )
        if banned_ids:
            group_aura_sources = tuple(
                source for source in group_aura_sources
                if int(getattr(source, "effect_id", -1)) not in banned_ids
            )
        diagnostic_signature = (aura_signature, tuple(sorted(banned_ids)))
        if getattr(
            s, "_gameplay_group_aura_logged_signature", None,
        ) != diagnostic_signature:
            selected_auras = tuple(
                (
                    int(getattr(
                        getattr(peer, "gameplay_character", None),
                        "character_id", 0,
                    )),
                    tuple(
                        (str(entry.resource_id), int(entry.field_00))
                        for entry in (
                            tuple(peer.gameplay_talent_categories[2].selected_skills)
                            if len(peer.gameplay_talent_categories) > 2
                            else ()
                        )
                        if str(entry.resource_id).casefold().startswith(
                            "trait_groupaura_"
                        )
                    ),
                )
                for peer in grouped_sessions
            )
            character_id = int(getattr(character, "character_id", 0) or 0)
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] [GroupAura] "
                f"recipient={character_id}, sources={selected_auras!r}, "
                f"active_effects="
                f"{tuple((int(source.effect_id), tuple(source.values)) for source in group_aura_sources)!r}"
            )
            s._gameplay_group_aura_logged_signature = diagnostic_signature
        from dso_server.gameplay.player_skill_timing import (
            apply_skill_cooldown_effect,
        )
        cooldown_catalog = _group_talent_status_catalog(str(path))
        cooldown_sources = tuple(
            (source, cooldown_catalog.definitions[int(source.effect_id)])
            for source in group_aura_sources
            if int(source.effect_id) in cooldown_catalog.definitions
            and any(
                modifier.kind == "activecooldown"
                for modifier in cooldown_catalog.definitions[
                    int(source.effect_id)
                ].tick_modifiers
            )
        )
        now = time.perf_counter()
        cooldown_ticks = []
        with s.flow_lock:
            s.gameplay_group_aura_modifier_sources = tuple(group_aura_sources)
            previous_ticks = getattr(
                s, "_gameplay_group_aura_cooldown_ticks", {},
            )
            active_tick_ids = {
                int(source.effect_id) for source, _definition in cooldown_sources
            }
            next_ticks = {
                effect_id: last_tick
                for effect_id, last_tick in previous_ticks.items()
                if effect_id in active_tick_ids
            }
            for source, definition in cooldown_sources:
                effect_id = int(source.effect_id)
                interval = max(0.04, float(definition.tick_interval))
                previous = next_ticks.get(effect_id)
                if previous is None:
                    next_ticks[effect_id] = now
                    continue
                due = min(100, int((now - previous) // interval))
                if due <= 0:
                    continue
                next_ticks[effect_id] = previous + due * interval
                cooldown_ticks.extend((source, interval) for _ in range(due))
            s._gameplay_group_aura_cooldown_ticks = next_ticks
        for source, interval in cooldown_ticks:
            apply_skill_cooldown_effect(
                s, source, path, phase="tick",
            )
        combined = victim_sources + sources + group_aura_sources + tuple(
            parse_socket_modifier(rule.raw) for rule in cast_rules
        )
        if not banned_ids:
            return combined
        return combined

    @staticmethod
    def _player_is_low_health(s: Session) -> bool:
        """Read the live authoritative one-third-health threshold."""

        combat = s.gameplay_combat_state
        character = s.gameplay_character
        if combat is None or character is None:
            return False
        actor_id = (
            s.gameplay_remote_actor_id
            or CharacterService._remote_actor_id(character.character_id)
        )
        health = combat.player_health.get(int(actor_id))
        return bool(
            health is not None
            and int(health[0]) <= max(1, round(int(health[1]) / 3.0))
        )

    @staticmethod
    def _conditional_skill_modifier_sources(
            s: Session, sources) -> tuple[object, ...]:
        """Filter wearer-state conditions before materializing skill data.

        ``ON:HitLowHealth`` on ammunition jewels means the wearer is below
        one third health. It is not a test of the monster's remaining HP.
        Filtering the compiled tuple once per cast prevents conditional
        location/bullet modifiers from entering the generic geometry resolver.
        """

        low_health = CharacterService._player_is_low_health(s)
        sources = tuple(sources)
        identity = (low_health, tuple(map(id, sources)))
        remembered = _CONDITIONAL_SOURCES_CACHE.get(identity)
        if remembered is not None:
            return remembered[1]
        frozen = True
        result = []
        for source in sources:
            cached = _SOURCE_TRIGGER_CACHE.get(id(source))
            if cached is not None and cached[0] is source:
                trigger = cached[1]
            else:
                arguments = tuple(
                    str(value) for value in getattr(source, "arguments", ())
                )
                trigger = next(
                    (
                        normalize_socket_trigger(value.partition(":")[2])
                        for value in arguments
                        if value.partition(":")[0].strip().casefold() == "on"
                    ),
                    "",
                )
                parameters = getattr(type(source), "__dataclass_params__", None)
                if parameters is not None and parameters.frozen:
                    if len(_SOURCE_TRIGGER_CACHE) >= 65536:
                        _SOURCE_TRIGGER_CACHE.clear()
                    _SOURCE_TRIGGER_CACHE[id(source)] = (source, trigger)
                else:
                    frozen = False
            if trigger in DISABLED_TRIGGERS:
                continue
            if trigger == "hitlowhealth" and not low_health:
                continue
            result.append(source)
        result = tuple(result)
        if frozen:
            if len(_CONDITIONAL_SOURCES_CACHE) >= 256:
                _CONDITIONAL_SOURCES_CACHE.clear()
            _CONDITIONAL_SOURCES_CACHE[identity] = (sources, result)
        return result
