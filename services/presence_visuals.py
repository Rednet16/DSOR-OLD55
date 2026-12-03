"""Remote-player appearance, summon, and status synchronization."""

from __future__ import annotations
from contextlib import nullcontext
import os
from dso_server.protocol.item_customization_protocol import item_tint

from dso_server.protocol.gameplay_protocol import (
    LocationEffectInfo,
    LocationEffectInfoBatch,
    StatusEffectCommandBatch,
    encode_location_effect_info_batch,
    encode_status_effect_command_batch,
)

from dso_server.gameplay.combat_entities import projectile_emit_delay, shifted_skill_phases
from dso_server.runtime.context import *
from dso_server.runtime.transport import Session
from dso_server.gameplay.player_summon_lifecycle import player_summon_preparation_batch

_REMOTE_PROJECTILE_MIN_IMPACT_LEAD_TICKS = 3


class PresenceVisualService:
    """Build and publish remote player, summon, and effect snapshots."""

    @staticmethod
    def _forget_remote_visual_status(
            viewer: Session, source_actor_id: int) -> None:
        """Forget client-local visual status state when its actor is gone."""

        source_actor_id = int(source_actor_id)
        with viewer.flow_lock:
            cache = viewer.gameplay_remote_visual_status_effects
            for key in tuple(cache):
                if int(key[0]) == source_actor_id:
                    cache.pop(key, None)

    @staticmethod
    def _observe_remote_visual_status_removals(
            viewer: Session, source_actor_id: int, values) -> None:
        """Retire visual-cache entries removed by ordinary status relay."""

        source_actor_id = int(source_actor_id)
        removed_ids = {
            int(entry.field_04)
            for value in values
            for entry in value.entries
            if not entry.has_details and not entry.field_25
        }
        if not removed_ids:
            return
        with viewer.flow_lock:
            cache = viewer.gameplay_remote_visual_status_effects
            for instance_id in removed_ids:
                cache.pop((source_actor_id, instance_id), None)

    @staticmethod
    def _remote_visual_status_commands(
            viewer: Session, source_actor_id: int, modifier_sources,
            visual_modifier_effects):
        """Reconcile persistent remote spell-VFX selectors exactly once.

        The client handler treats a detailed entry as construction. Reusing
        that entry's instance id before every cast is therefore a duplicate
        ADD, not a harmless refresh. Keep a bounded viewer-local mirror and
        emit fresh creates plus no-details cleanup only when the caster's
        active modifier generation actually changes.
        """

        source_actor_id = int(source_actor_id)
        remapped = CharacterService._remap_player_status_effect(
            StatusEffect(False, tuple(visual_modifier_effects)),
            source_actor_id,
        ).entries
        active_instance_ids = {
            int(source.field_04)
            for source in (*tuple(modifier_sources), *tuple(remapped))
            if isinstance(source, StatusEffectEntry)
        }
        created = []
        removed = []
        with viewer.flow_lock:
            cache = viewer.gameplay_remote_visual_status_effects
            for key, previous in tuple(cache.items()):
                if (
                    int(key[0]) != source_actor_id
                    or int(key[1]) in active_instance_ids
                ):
                    continue
                cache.pop(key, None)
                removed.append(replace(
                    previous,
                    field_25=False,
                    has_details=False,
                    values=(),
                    field_38=False,
                    field_3c=0xFF,
                    shape_values=(),
                ))
            for entry in remapped:
                key = (source_actor_id, int(entry.field_04))
                if key in cache:
                    continue
                canonical = replace(
                    entry,
                    field_20=source_actor_id,
                    field_25=False,
                    has_details=True,
                )
                cache[key] = canonical
                created.append(canonical)
        commands = [
            StatusEffectServerCommand(
                StatusEffect(False, (entry,)), source_actor_id
            )
            for entry in created
        ]
        if removed:
            commands.append(StatusEffectServerCommand(
                StatusEffect(False, tuple(removed)), source_actor_id
            ))
        return tuple(commands)

    @staticmethod
    def _send_player_location_visuals_to(session: Session, visuals) -> None:
        send_lock = getattr(
            session, "gameplay_location_visual_send_lock", None,
        )
        with (send_lock if send_lock is not None else nullcontext()):
            combat = getattr(session, "gameplay_combat_state", None)
            if combat is not None:
                with combat.lock:
                    visuals = combat.active_player_location_visuals()
            CharacterService._send_player_location_visual_snapshot(
                session, visuals,
            )

    @staticmethod
    def _send_player_location_visual_snapshot(
        session: Session, visuals,
    ) -> None:
        """Reconcile native world effects with one client's registrations."""

        # Actor-hosted auras already render through StatusEffect. Their
        # internal receiver areas must not create duplicate ground VFX.
        visuals = tuple(v for v in visuals if not getattr(v, "follows_owner", False))
        current_by_id = {int(visual.instance_id): visual for visual in visuals}
        trace_effect_lifecycle = (
            os.getenv("DSO_TRACE_STATUS_EFFECT_CAUSER_LEVEL", "")
            .strip()
            .casefold() in {"1", "true", "yes", "on"}
        )
        server_tick = int(
            getattr(session, "gameplay_chase_server_tick", 0)
        ) & 0xFFFFFFFF
        with session.flow_lock:
            known = set(session.gameplay_location_effect_ids)
            current = set(current_by_id)
            created_ids = tuple(sorted(current - known))
            discarded_ids = tuple(sorted(known - current))
            session.gameplay_location_effect_ids = current

        if discarded_ids:
            if trace_effect_lifecycle:
                print(
                    "[PlayerLocationEffectLifecycle] "
                    f"operation=discard server_tick={server_tick} "
                    f"instance_ids={discarded_ids}"
                )
            session.send_reliable_ordered(
                encode_discard_location_effect_batch(discarded_ids, actor_id=0),
                track=True,
                label="player-location-effect-discard",
            )

        if not current and not discarded_ids:
            return

        snapshot_entries = tuple(
            CharacterService._player_location_effect_info(session, visual)
            for visual in visuals
        )

        # NewLocationEffect registers one native effect in the client manager;
        # it does not replace the collection. Re-sending an existing ID makes
        # RegisterLocationEffect reject it and can trip the client's
        # LocationEffect destructor assertion. Publish only newly-created IDs.
        if not created_ids:
            CharacterService._send_player_location_effect_info_snapshot(
                session, snapshot_entries,
            )
            return

        entries_by_owner = {}
        for instance_id in created_ids:
            visual = current_by_id[instance_id]
            if trace_effect_lifecycle and instance_id in created_ids:
                starts_tick = int(visual.starts_tick) & 0xFFFFFFFF
                expires_tick = int(visual.expires_tick) & 0xFFFFFFFF
                duration_ticks = (expires_tick - starts_tick) & 0xFFFFFFFF
                remaining_ticks = (expires_tick - server_tick) & 0xFFFFFFFF
                print(
                    "[PlayerLocationEffectLifecycle] "
                    f"operation=create server_tick={server_tick} "
                    f"instance_id={instance_id} "
                    f"resource_id={visual.definition.resource_id!r} "
                    f"skill_index={int(visual.source_skill_index)} "
                    f"cast_id={int(visual.cast_id)} "
                    f"starts_tick={starts_tick} expires_tick={expires_tick} "
                    f"duration_ticks={duration_ticks} "
                    f"remaining_ticks={remaining_ticks}"
                )
            entry = CharacterService._player_location_effect_info(
                session, visual,
            )
            viewer_owner_actor_id = int(entry.owner_actor_id)
            entries_by_owner.setdefault(viewer_owner_actor_id, []).append(entry)

        for owner_actor_id, entries in entries_by_owner.items():
            session.send_reliable_ordered(
                encode_new_location_effect_batch(
                    LocationEffectInfoBatch(
                        tuple(entries),
                        actor_id=owner_actor_id,
                    )
                ),
                track=True,
                label="player-location-effect-new",
            )
        CharacterService._send_player_location_effect_info_snapshot(
            session, snapshot_entries,
        )

    @staticmethod
    def _send_player_location_effect_info_snapshot(
            session: Session, entries: tuple[LocationEffectInfo, ...],
    ) -> None:
        """Refresh the complete live ground-effect collection for a client."""

        # LocationEffectInfo is the client's complete map snapshot. Re-send it
        # on the one-second refresh even when no IDs changed; the client can
        # otherwise drop a live ground aura while the server still owns it.
        session.send_reliable_ordered(
            encode_location_effect_info_batch(
                LocationEffectInfoBatch(entries, actor_id=0)
            ),
            track=True,
            label="player-location-effect-snapshot",
        )

    @staticmethod
    def _player_location_effect_info(
            session: Session, visual,
    ) -> LocationEffectInfo:
        """Build one viewer-relative wire value for a live ground effect."""

        viewer_owner_actor_id = CharacterService._viewer_actor_id(
            session, visual.owner_actor_id
        )
        return LocationEffectInfo(
            instance_id=int(visual.instance_id),
            effect_type="SphereEffect",
            instance_guid="\0" * 16,
            enabled=False,
            transform_mode=2,
            position=tuple(float(value) for value in visual.position),
            yaw=float(visual.yaw),
            scale=(
                max(1.0, float(visual.definition.aura_radius)),
                max(1.0, float(visual.definition.aura_height)),
            ),
            effect_resource_id=visual.definition.resource_id,
            field_78=True,
            field_79=False,
            expires_tick=int(visual.expires_tick) & 0xFFFFFFFF,
            ticks_per_second=round(SERVER_TICKS_PER_SECOND),
            starts_tick=int(visual.starts_tick) & 0xFFFFFFFF,
            values=tuple(
                float(value) for value in visual.definition.values
            ),
            strength_percent=100,
            owner_actor_id=viewer_owner_actor_id,
            placement=ActorPlacement(
                0x00010004,
                viewer_owner_actor_id,
                0,
                False,
                False,
            ),
            field_b0=0,
        )

    @staticmethod
    def _reconcile_active_monster_union(combat, sessions) -> tuple[int, int]:
        """Simulate exactly the alive monsters visible to at least one client.

        Visibility is per session while ``LocalCombatState`` is shared by the
        map. Previously a partial vicinity cull removed actors only from the
        viewer, so the shared active set grew monotonically as players walked
        through a dense map. Movement, A*, attacks and status ticks then kept
        running for actors no client could see.
        """

        sessions = tuple(
            session
            for session in sessions
            if session.gameplay_combat_state is combat
            and session.connected
            and not session.gameplay_presence_departed
        )
        visible: set[int] = set()
        for session in sessions:
            with session.flow_lock:
                visible.update(session.gameplay_spawned_monster_actor_ids)
        with combat.lock:
            wanted = visible.intersection(combat.alive_actor_ids)
            inactive = set(combat.active_monster_actor_ids) - wanted
            if inactive:
                combat.deactivate_monsters(
                    tuple(sorted(inactive)), reset=False
                )
            if wanted:
                combat.activate_monsters(tuple(sorted(wanted)))
            return len(wanted), len(inactive)

    @staticmethod
    def _send_player_summon_despawn_to(
            session: Session, actor_ids: tuple[int, ...]) -> None:
        with session.flow_lock:
            visible = tuple(
                int(actor_id)
                for actor_id in actor_ids
                if int(actor_id) in session.gameplay_summon_actor_ids
            )
            session.gameplay_summon_actor_ids.difference_update(visible)
            for key in tuple(session.gameplay_victim_status_effect_instances):
                if key[0] in visible:
                    session.gameplay_victim_status_effect_instances.pop(key, None)
        if not visible:
            return
        session.send_reliable_ordered(
            encode_discard_monster_batch(visible),
            track=True,
            label="player-summon-despawn",
        )

    @staticmethod
    def _send_player_summon_set_despawn_to(
            session: Session, retirements) -> None:
        """Start the client's authored despawn clip for retiring summons."""

        with session.flow_lock:
            visible = tuple(
                (int(actor_id), tuple(position), int(animation_ticks))
                for actor_id, position, animation_ticks in retirements
                if int(actor_id) in session.gameplay_summon_actor_ids
            )
            server_tick = (
                int(session.gameplay_chase_server_tick) & 0xFFFFFFFF
            )
        if not visible:
            return
        commands = tuple(
            KillServerCommand(
                Kill(
                    server_tick=server_tick,
                    hit_tags=(),
                    animation_time=animation_ticks,
                    field_4c=0,
                    killer_actor_id=0,
                    position=tuple(position),
                    skill_id=0,
                    projectile_id=0xFFFFFFFF,
                    # Native KillCommand +0x78 = Messaging::Kill::SetDespawn:
                    # pause the ordinary Death clip and load
                    # despawn/<DespawnSequence> for this actor.
                    field_78=True,
                ),
                actor_id,
            )
            for actor_id, position, animation_ticks in visible
        )
        session.send_reliable_ordered(
            encode_combat_batch(CombatBatch(commands)),
            track=True,
            label="player-summon-set-despawn",
        )

    @staticmethod
    def _remote_status_snapshot(
            session: Session, actor_id: int) -> StatusEffect:
        """Build only visual status state meaningful on a remote actor."""

        with session.flow_lock:
            ride = copy.deepcopy(session.gameplay_mount_ride)
            cast = copy.deepcopy(session.gameplay_mount_cast)
            persistent = copy.deepcopy(
                session.gameplay_persistent_status_effects
            )
            # Item-set and socket effects carry the visible auras/glows the
            # local player shows for equipped gear. They are stored outside
            # gameplay_persistent_status_effects, so remote viewers never saw
            # them and the other character's item VFX were missing.
            item_set_effects = copy.deepcopy(
                getattr(session, "gameplay_item_set_effects", {}) or {}
            )
            socket_effects = copy.deepcopy(
                getattr(session, "gameplay_socket_effects", {}) or {}
            )
            visual_instance_ids = (
                session.gameplay_active_costume_effect_instance_id,
                session.gameplay_active_pet_effect_instance_id,
                *(instance for _resource, instance
                  in session.gameplay_active_decorations.values()),
            )
        entries = []
        for state in (ride, cast):
            if state is None:
                continue
            entries.extend(
                mount_status_effect(
                    state,
                    causer_level=max(1, int(getattr(
                        session.gameplay_character, "level", 1
                    ))),
                    active=True,
                ).entries
            )
        entries.extend(
            persistent[int(instance_id)]
            for instance_id in visual_instance_ids
            if (
                instance_id is not None
                and int(instance_id) in persistent
            )
        )
        entries.extend(item_set_effects.values())
        entries.extend(socket_effects.values())
        banned_effect_ids = (
            CharacterService._battleground_banned_status_effect_ids(session)
        )
        if banned_effect_ids:
            entries = [
                entry for entry in entries
                if int(getattr(entry, "effect_id", -1))
                not in banned_effect_ids
            ]
        return CharacterService._remap_player_status_effect(
            StatusEffect(False, tuple(entries)), actor_id
        )

    @staticmethod
    def _remote_skill_impact_tick(
            session: Session, skill, geometry, context_position,
            hit_frame: int, timing_scale: float,
            pending) -> tuple[int, int]:
        """Resolve the visual deadline independently from target discovery.

        Retail's execution context describes the visual controller, while a
        pending hit describes authoritative damage.  Coupling the two made a
        missed projectile expire on its cast tick and made an untargeted
        Meteor serialize a zero-length shifted phase (a native client assert).
        """

        cast_tick = int(skill.server_tick) & 0xFFFFFFFF
        is_projectile = isinstance(
            skill, (BulletSkill, TargetBulletSkill, TargetPointBulletSkill)
        )

        def keep_projectile_deadline_live(impact_tick: int) -> int:
            if not is_projectile:
                return int(impact_tick) & 0xFFFFFFFF
            current_tick = int(
                getattr(session, "gameplay_chase_server_tick", 0) or 0
            ) & 0xFFFFFFFF
            if current_tick == 0:
                return int(impact_tick) & 0xFFFFFFFF
            elapsed = (current_tick - cast_tick) & 0xFFFFFFFF
            if elapsed >= 0x80000000:
                # The session clock is behind this cast, or it belongs to an
                # uninitialized timing domain; retain the authored deadline.
                return int(impact_tick) & 0xFFFFFFFF
            remaining = (int(impact_tick) - current_tick) & 0xFFFFFFFF
            if (
                remaining >= 0x80000000
                or remaining < _REMOTE_PROJECTILE_MIN_IMPACT_LEAD_TICKS
            ):
                # A queued cast can reach a peer after its short authored
                # flight deadline. Retail drops that projectile as already
                # impacted, so retain a small visible flight window from the
                # caster's current shared server tick.
                return (
                    current_tick + _REMOTE_PROJECTILE_MIN_IMPACT_LEAD_TICKS
                ) & 0xFFFFFFFF
            return int(impact_tick) & 0xFFFFFFFF

        if isinstance(skill, ShiftedSkill):
            release, impact = (
                shifted_skill_phases(geometry, timing_scale)
                if geometry is not None else (max(1, int(hit_frame)), 1)
            )
            return ((cast_tick + release + impact) & 0xFFFFFFFF, impact)

        scheduled_ticks = []
        if pending is not None:
            value = getattr(pending, "impact_tick", None)
            if value is None:
                value = getattr(pending, "server_tick", None)
            if value is not None:
                scheduled_ticks.append(int(value) & 0xFFFFFFFF)
        # PvP impacts are registered before the presence callback, but are
        # intentionally stored separately from monster impacts.  Use the same
        # deadline so both viewers see the projectile arrive when damage does.
        with session.flow_lock:
            pvp_hits = tuple(session.gameplay_pending_pvp_hits.values())
        for value in pvp_hits:
            if (
                int(getattr(value, "source_actor_id", -1))
                == int(getattr(session, "gameplay_remote_actor_id", -2))
                and int(getattr(value, "cast_id", -1))
                == int(skill.cast_id)
            ):
                scheduled_ticks.append(
                    int(getattr(value, "server_tick")) & 0xFFFFFFFF
                )
        future = tuple(
            (tick - cast_tick) & 0xFFFFFFFF
            for tick in scheduled_ticks
            if 0 < ((tick - cast_tick) & 0xFFFFFFFF) < 0x80000000
        )
        if future:
            return (
                keep_projectile_deadline_live(cast_tick + min(future)), 0,
            )

        if geometry is not None and is_projectile:
            emit_seconds = projectile_emit_delay(geometry, timing_scale)
            travel_seconds = max(0.0, float(geometry.projectile_lifetime)) * max(
                0.01, float(geometry.skill_timing_multiplier)
            )
            target_position = None
            if isinstance(skill, TargetPointBulletSkill):
                target_position = skill.target_position
            elif isinstance(skill, TargetBulletSkill) and skill.target_positions:
                target_position = skill.target_positions[0]
            velocity = float(geometry.projectile_velocity) / max(
                0.01, float(geometry.skill_timing_multiplier)
            )
            if target_position is not None and velocity > 1e-6:
                travel_seconds = math.dist(
                    tuple(float(value) for value in context_position[:3]),
                    tuple(float(value) for value in target_position[:3]),
                ) / velocity
            elif travel_seconds <= 0.0 and velocity > 1e-6:
                travel_seconds = float(geometry.projectile_range) / velocity
            lifetime_ticks = max(
                int(hit_frame) + 1,
                int(round(
                    (emit_seconds + travel_seconds)
                    * SERVER_TICKS_PER_SECOND
                )),
            )
            return (
                keep_projectile_deadline_live(cast_tick + lifetime_ticks), 0,
            )

        impact_tick = cast_tick + max(1, int(hit_frame))
        return keep_projectile_deadline_live(impact_tick), 0

    @staticmethod
    def _send_remote_player_skill(
            session: Session, event, viewers, source_move,
            batch_collector=None) -> None:
        """Publish one caster-framed, talent-aware spell to map peers."""

        if len(event) >= 7:
            (
                _kind,
                skill,
                pending,
                position,
                source_actor_id,
                modifier_sources,
                skill_speed_multiplier,
            ) = event[:7]
        else:
            _kind, skill, pending, position, source_actor_id = event
            modifier_sources = ()
            skill_speed_multiplier = 1.0

        def world_target(actor_id):
            # An input addressed to self refers to the caster on every peer.
            return source_actor_id if actor_id == LOCAL_PLAYER_ACTOR_ID else actor_id
        if isinstance(
            skill, (BulletSkill, TargetBulletSkill, TargetPointBulletSkill)
        ):
            current_tick = int(
                getattr(session, "gameplay_chase_server_tick", 0) or 0
            ) & 0xFFFFFFFF
            cast_age = (current_tick - int(skill.server_tick)) & 0xFFFFFFFF
            if current_tick and 0 < cast_age < 0x80000000:
                # The input worker can publish a cast after its client tick
                # has already elapsed. Anchor remote playback to this shared
                # server tick so peers start the projectile on receipt.
                skill = replace(skill, server_tick=current_tick)
        combat = session.gameplay_combat_state
        geometry = (
            combat._load_player_skill_geometry(skill.skill_index)
            if combat is not None
            else None
        )
        if geometry is not None and modifier_sources:
            geometry = combat._modified_player_skill_geometry(
                geometry, tuple(modifier_sources)
            )
        timing_scale = (
            max(0.1, min(10.0, float(skill_speed_multiplier)))
            if geometry is not None and geometry.scale_skill_timing
            else 1.0
        )
        animation_frame = (
            geometry.loop_start_frame
            if geometry is not None and isinstance(
                skill,
                (
                    ShiftedSkill,
                    BulletSkill,
                    TargetBulletSkill,
                    TargetPointBulletSkill,
                ),
            )
            else (geometry.hit_frame if geometry is not None else 0)
        )
        hit_frame = (
            max(
                0,
                int(round(
                    float(animation_frame)
                    * float(geometry.skill_timing_multiplier)
                    / timing_scale
                )),
            )
            if geometry is not None
            else 0
        )
        if isinstance(skill, ShiftedSkill):
            # ShiftedSkillVisualizer feeds this value directly to
            # CalculateSequenceFPS.  At high attack speed, Python's ties-to-
            # even round(5 / 10) produced zero for Meteor's LoopStartFrame
            # and tripped ``0.0f < phaseLength`` on remote clients.  Retail's
            # high-speed Meteor packet carries one frame here.
            hit_frame = max(1, hit_frame)
        motion_unblock_frame = (
            max(
                0,
                int(round(
                    float(geometry.motion_unblock_frame)
                    * float(geometry.skill_timing_multiplier)
                    / timing_scale
                )),
            )
            if geometry is not None
            else 0
        )
        skill_unblock_frame = (
            max(
                0,
                int(round(
                    float(geometry.skill_unblock_frame)
                    * float(geometry.skill_timing_multiplier)
                    / timing_scale
                )),
            )
            if geometry is not None
            else 0
        )
        context_position = tuple(float(value) for value in position)
        if combat is not None:
            # Skill contexts use absolute database/world coordinates. Move is
            # the exception and remains in the map-relative wire frame.
            context_position = (
                combat.encounter.coordinate_frame.wire_to_world(
                    context_position
                )
            )
        impact_tick, shifted_pre_impact_delay = (
            PresenceVisualService._remote_skill_impact_tick(
                session,
                skill,
                geometry,
                context_position,
                hit_frame,
                timing_scale,
                pending,
            )
        )
        context = SkillExecutionContext(
            impact_tick=impact_tick,
            hit_frame=hit_frame,
            motion_unblock_frame=motion_unblock_frame,
            skill_unblock_frame=skill_unblock_frame,
            reserved=0,
            position=(*context_position, 1.0),
            predicted=False,
        )
        visual_modifier_effects = (
            combat.player_skill_visual_modifier_effects(
                skill.skill_index, tuple(modifier_sources)
            )
            if combat is not None
            else ()
        )
        for viewer in viewers:
            visual_commands = (
                CharacterService._remote_visual_status_commands(
                    viewer,
                    int(source_actor_id),
                    modifier_sources,
                    visual_modifier_effects,
                )
            )
            if visual_commands:
                viewer.send_reliable_ordered(
                    encode_status_effect_command_batch(
                        StatusEffectCommandBatch(visual_commands)
                    ),
                    track=True,
                    label=(
                        f"remote-player-skill-visual-modifiers-"
                        f"{int(source_actor_id)}"
                    ),
                )
            if isinstance(skill, SkillCast):
                playback = SkillServerCommand(
                    skill, int(source_actor_id), context
                )
            elif isinstance(skill, TargetSkillCast):
                playback = TargetSkillServerCommand(
                    TargetSkill(
                        skill.skill_level,
                        skill.skill_index,
                        skill.aim_angle,
                        skill.server_tick,
                        skill.cast_id,
                        world_target(skill.target_actor_id),
                        context,
                        skill.derived_flag,
                    ),
                    int(source_actor_id),
                )
            elif isinstance(skill, ShiftedSkill):
                playback = ShiftedSkillServerCommand(
                    skill,
                    int(source_actor_id),
                    context,
                    shifted_pre_impact_delay,
                )
            elif isinstance(skill, TargetPointBulletSkill):
                playback = TargetPointBulletSkillServerCommand(
                    skill,
                    int(source_actor_id),
                    context,
                    max(0, int(round(geometry.attack_range)))
                    if geometry is not None
                    else 0,
                )
            elif isinstance(skill, TargetBulletSkill):
                playback = TargetBulletSkillServerCommand(
                    replace(
                        skill,
                        target_actor_id=world_target(skill.target_actor_id),
                        additional_target_actor_ids=tuple(
                            world_target(target_actor_id)
                            for target_actor_id in (
                                skill.additional_target_actor_ids
                            )
                        ),
                    ),
                    int(source_actor_id),
                    context,
                )
            else:
                playback = BulletSkillServerCommand(
                    BulletSkillServer(
                        skill.skill_level,
                        skill.skill_index,
                        skill.aim_angle,
                        skill.server_tick,
                        skill.cast_id,
                        skill.direction,
                        skill.variant,
                        skill.derived_flag,
                    ),
                    int(source_actor_id),
                    context,
                )
            movement = ()
            if (
                source_move is not None
                and not (
                    geometry is not None
                    and geometry.skill_type.casefold() == "charge"
                    and geometry.resource_id.casefold() != "whirlwind"
                )
            ):
                # Retail co-frames the caster's latest movement snapshot.  It
                # does not blanket-retime it: the supplied PvP Meteor has Move
                # and ShiftedSkill on the same tick with the original duration.
                movement = (
                    MoveServerCommand(
                        source_move,
                        int(source_actor_id),
                    ),
                )
            if batch_collector is not None:
                bucket = batch_collector.setdefault(
                    id(viewer),
                    {
                        "viewer": viewer,
                        "source_actor_id": int(source_actor_id),
                        "attacks": [],
                        "movement": (),
                    },
                )
                bucket["attacks"].append(playback)
                bucket["movement"] = movement
                continue
            packet = encode_monster_attack_batch(
                MonsterAttackBatch(movement, (playback,))
            )
            viewer.send_reliable_ordered(
                packet,
                track=True,
                label=(
                    f"remote-player-skill-" f"{int(source_actor_id)}-{skill.cast_id}"
                ),
            )

    @staticmethod
    def _send_remote_player_skill_batch(session: Session, queued_events) -> None:
        """Send a short burst of projectile casts as one attack batch per peer."""

        collected = {}
        for event, viewers, source_move in queued_events:
            combat = session.gameplay_combat_state
            viewers = tuple(
                viewer for viewer in viewers
                if (
                    getattr(viewer, "connected", False)
                    and not getattr(viewer, "gameplay_presence_departed", False)
                    and viewer.gameplay_combat_state is combat
                )
            )
            if not viewers:
                continue
            CharacterService._send_remote_player_skill(
                session, event, viewers, source_move,
                batch_collector=collected,
            )
        for bucket in collected.values():
            viewer = bucket["viewer"]
            attacks = tuple(bucket["attacks"])
            movements = tuple(bucket["movement"])
            source_actor_id = int(bucket["source_actor_id"])
            # Keep each message comfortably below RakNet's datagram limit.
            # A batch still reaches the viewer in one receive turn, while
            # longer bursts retain their original order across several frames.
            for start in range(0, len(attacks), 4):
                group = attacks[start:start + 4]
                movement = movements if start == 0 else ()
                packet = encode_monster_attack_batch(
                    MonsterAttackBatch(movement, group)
                )
                first_cast = getattr(group[0].value, "cast_id", 0)
                last_cast = getattr(group[-1].value, "cast_id", first_cast)
                viewer.send_reliable_ordered(
                    packet,
                    track=True,
                    label=(
                        f"remote-player-skill-batch-{source_actor_id}-"
                        f"{first_cast}-{last_cast}"
                    ),
                )

    @staticmethod
    def _flush_remote_player_skill_batch(session: Session) -> None:
        """Flush eligible casts deferred by the ordered gameplay dispatcher."""

        lock = getattr(session, "gameplay_remote_skill_batch_lock", None)
        if lock is None:
            return
        with lock:
            pending = getattr(session, "gameplay_remote_skill_batch", None)
            if not pending:
                return
            queued_events = tuple(pending)
            pending.clear()
        if (
            session.connected
            and not getattr(session, "gameplay_presence_departed", False)
        ):
            CharacterService._send_remote_player_skill_batch(
                session, queued_events,
            )

    @staticmethod
    def _remote_actor_id(character_id: int) -> int:
        # Actor ids are generational: the client indexes ActorManager's fixed
        # array with the low 16 bits, not with the whole integer.  0x18001
        # therefore selected index 0x8001 and was rejected.  Retail remote
        # players in the captured Kingshill session use ids around 0x103c0,
        # whose indices are the valid, compact 0x03c0 range.
        ordinal = max(1, int(character_id) - LOCAL_CHARACTER_ID_BASE + 1)
        if ordinal > 0xFF:
            raise ValueError("character id exceeds local remote-actor capacity")
        # Keep the low indices close to known-good retail values while
        # remaining clear of player=1 and the map's low-index NPC actors.
        return 0x000103C0 + ordinal

    @staticmethod
    def _session_remote_actor_id(server, session: Session) -> int:
        """Allocate one generational actor id for a character map session."""

        with session.flow_lock:
            if session.gameplay_remote_actor_id is not None:
                return int(session.gameplay_remote_actor_id)
            character = session.gameplay_character
        if character is None:
            raise ValueError("remote-player session has no character")
        character_id = int(character.character_id)
        low_index = (
            CharacterService._remote_actor_id(character_id) & 0xFFFF
        )
        with server.gameplay_world_lock:
            generation = (
                int(server.gameplay_remote_actor_generations.get(
                    character_id, 0
                ))
                + 1
            )
            if generation > 0x7FFF:
                generation = 1
            server.gameplay_remote_actor_generations[character_id] = generation
        actor_id = (generation << 16) | low_index
        with session.flow_lock:
            if session.gameplay_remote_actor_id is None:
                session.gameplay_remote_actor_id = actor_id
            return int(session.gameplay_remote_actor_id)

    @staticmethod
    def _remote_animation_for(character, inventory, fallback: str) -> str:
        """Select the equipped armament's client animation set."""

        allocations = (
            tuple(inventory.equipment_slots.values())
            if inventory is not None
            else ()
        )
        has_right_hand = any(5 in slots for slots in allocations)
        has_left_hand = any(6 in slots for slots in allocations)
        has_two_hand = any(
            5 in slots and 6 in slots for slots in allocations
        )
        if not has_right_hand:
            return fallback

        class_id = int(character.class_id)
        female = int(character.gender) == 1
        if class_id in (0, 1):
            class_name = "warrior" if class_id == 0 else "mage"
            gender_part = "_female" if female else ""
            if has_two_hand:
                return f"{class_name}{gender_part}_2h_weapon"
            if has_left_hand:
                return f"{class_name}{gender_part}_1h_weapon_shield"
            return f"{class_name}{gender_part}_1h_weapon"
        if class_id == 2:
            gender_part = "_female" if female else ""
            size = "large" if has_two_hand else "small"
            return f"ranger{gender_part}_{size}_weapon"
        if class_id == 3:
            gender_part = "_female" if female else ""
            if has_two_hand:
                return f"dwarf{gender_part}_2h_weapon"
            if has_left_hand:
                return f"dwarf{gender_part}_1h_weapon_shield"
            return f"dwarf{gender_part}_1h_weapon"
        return fallback

    def _remote_equipment_visuals(
            self, inventory, hidden_skins=None) -> tuple[RemoteEquipmentVisual, ...]:
        if inventory is None or self.static_database is None:
            return ()
        items_by_id = {
            int(item.item_id): item for item in inventory.items
        }
        visuals: dict[int, RemoteEquipmentVisual] = {}
        hidden_skins = hidden_skins or {}
        for item_id, slots in sorted(inventory.equipment_slots.items()):
            visible_slots = tuple(sorted(
                int(slot) for slot in slots if 0 <= int(slot) <= 7
            ))
            if not visible_slots:
                continue
            item = items_by_id.get(int(item_id))
            if item is None:
                continue
            item_skin = str(item.field_f8 or item.field_80 or "")
            visible_slot_indices = tuple(
                (index, slot)
                for index, slot in enumerate(visible_slots)
                if not (
                    (hidden_skin := str(
                        hidden_skins.get(12 if slot == 7 else slot, "")
                    ))
                    and (not item_skin or hidden_skin == item_skin)
                )
            )
            if not visible_slot_indices:
                continue
            try:
                skin = self.static_database.remote_equipment_skin(
                    item.template_id,
                    item.field_f8 or item.field_80,
                )
            except (OSError, ValueError, CharacterSelectionError):
                continue
            # Some equipment is made from multiple graphics. Ranger two-hand
            # bows, for example, author ``bow;quiver`` and occupy both hand
            # slots. RemotePlayerInfo expects the bow in slot 5 and quiver in
            # slot 6; sending the semicolon-delimited database value as one
            # skin makes both graphics fail to load on other clients.
            skin_parts = tuple(
                part.strip() for part in str(skin).split(";") if part.strip()
            )
            if not skin_parts:
                continue
            color = item_tint(item)
            for index, slot in visible_slot_indices:
                # RemotePlayerInfo's additional-skin slots 0..7 are the
                # visible helmet, shoulders, torso, gloves, boots, both hands
                # and cloak. Accessories do not create actor geometry.
                if len(skin_parts) == len(visible_slots):
                    slot_skins = (skin_parts[index],)
                else:
                    slot_skins = skin_parts
                visuals[slot] = RemoteEquipmentVisual(
                    slot, slot_skins, color
                )
        return tuple(visuals[slot] for slot in sorted(visuals))

    def _remote_equipment_effect_sequences(
            self, inventory, hidden_skins=None) -> tuple[str, ...]:
        """Collect the weapon VFX sequences of one remote player's gear.

        The local client renders an enchanted weapon's glow by binding the
        authored ``equipment_effects/wfx_*`` sequence to the actor's hard
        point, and the only wire path for that binding on another player is
        the ``RemotePlayerInfo`` sequence vector. Nothing else in the remote
        appearance stream carries it, which is why remote weapons previously
        showed no effect while their owner's client drew it locally.
        """

        if inventory is None or self.static_database is None:
            return ()
        items_by_id = {
            int(item.item_id): item for item in inventory.items
        }
        hidden_skins = hidden_skins or {}
        sequences: list[str] = []
        seen: set[str] = set()
        for item_id, slots in sorted(inventory.equipment_slots.items()):
            visible_slots = tuple(
                int(slot) for slot in slots if 0 <= int(slot) <= 7
            )
            if not visible_slots:
                continue
            item = items_by_id.get(int(item_id))
            if item is None:
                continue
            item_skin = str(item.field_f8 or item.field_80 or "")
            if all(
                (hidden_skin := str(
                    hidden_skins.get(12 if slot == 7 else slot, "")
                )) and (not item_skin or hidden_skin == item_skin)
                for slot in visible_slots
            ):
                continue
            try:
                sequence = self.static_database.remote_equipment_effect_sequence(
                    item.template_id,
                    item.field_f8 or item.field_80,
                )
            except (OSError, ValueError, CharacterSelectionError):
                continue
            if sequence and sequence not in seen:
                seen.add(sequence)
                sequences.append(sequence)
        return tuple(sequences)

    @staticmethod
    def _remote_emblem_id(inventory) -> str:
        """Return the template id used by the client's remote emblem icon."""

        if inventory is None:
            return ""
        items_by_id = {
            int(item.item_id): item for item in inventory.items
        }
        for item_id, slots in sorted(inventory.equipment_slots.items()):
            if 23 not in tuple(int(slot) for slot in slots):
                continue
            item = items_by_id.get(int(item_id))
            if item is not None:
                return str(item.template_id or "")
        return ""

    @staticmethod
    def _remap_player_status_effect(
            value: StatusEffect, actor_id: int) -> StatusEffect:
        return StatusEffect(
            value.clear_existing,
            tuple(
                replace(entry, field_20=int(actor_id))
                if int(entry.field_20) == LOCAL_PLAYER_ACTOR_ID
                else entry
                for entry in value.entries
            ),
        )

    @staticmethod
    def _send_player_summon_spawn_to(
            session: Session, spawn) -> None:
        """Send the retail lifecycle appropriate for each friendly summon.

        Dwarf turrets are stationary constructions: retail prepares their
        health/faction/aura actor and publishes a fixed transform before the
        ``NewMonster`` command.  Mobile summons such as the Mage Guardians are
        ordinary friendly monsters.  Sending the turret-only pre-registration
        commands for those actors makes the client consume movement/state for
        an actor that does not exist yet and stops the ordered stream.

        Mobile summons register their ``NewMonster`` before the vicinity
        announcement, the same order the champion path in
        ``services/world.py`` documents: ``ActorsEnterVicinity`` creates the
        client's placeholder for the announced id, and a ``NewMonster`` that
        arrives afterwards is treated as a duplicate registration and dropped
        silently.  The placeholder is not a combat actor, so hits aimed at the
        summon are discarded as an unknown actor id.
        """

        if spawn.discarded_actor_ids:
            CharacterService._send_player_summon_despawn_to(
                session, spawn.discarded_actor_ids
            )
        for summon in spawn.actors:
            for group in summon.spawn_groups:
                viewer_owner_actor_id = CharacterService._viewer_actor_id(
                    session, summon.owner_actor_id
                )
                group = CharacterService._summon_group_for_session(session, summon, group)
                actor_id = int(group.actor_ids[0])
                stationary_construction = bool(
                    summon.definition.stationary
                )
                if stationary_construction:
                    session.send_reliable_ordered(
                        encode_monster_update_batch(
                            player_summon_preparation_batch(
                                group,
                                summon.definition.aura,
                                owner_actor_id=viewer_owner_actor_id,
                                instance_id=(summon.initial_aura_instance_id),
                            )
                        ),
                        track=True,
                        label=f"player-summon-prepare-{actor_id}",
                    )
                    vicinity_packet = encode_actors_enter_vicinity_batch(
                        group.vicinity
                    )
                    session.send_reliable_ordered(
                        vicinity_packet,
                        track=True,
                        label=f"player-summon-vicinity-{actor_id}",
                    )
                    # Retail publishes this stationary transform between
                    # vicinity registration and NewMonster; its second
                    # orientation value fixes a turret's sustained-fire
                    # direction. Mobile summons receive their first transform
                    # only after NewMonster has registered the actor.
                    combat = session.gameplay_combat_state
                    spawn_command = group.spawn_batch.commands[0]
                    spawn_tick = int(spawn_command.value.field_c4)
                    wire_position = (
                        combat.encounter.coordinate_frame.world_to_wire(
                            summon.position
                        )
                        if combat is not None
                        else summon.position
                    )
                    session.send_reliable_ordered(
                        encode_move_batch(
                            MoveBatch(
                                (
                                    MoveServerCommand(
                                        Move.from_values(
                                            wire_position,
                                            0.0,
                                            0.0,
                                            float(summon.yaw),
                                            spawn_tick,
                                            0,
                                        ),
                                        actor_id,
                                    ),
                                )
                            )
                        ),
                        track=True,
                        label=f"player-summon-transform-{actor_id}",
                    )
                    CharacterService._send_monster_spawn_batch(
                        session,
                        group.spawn_batch,
                        label=f"player-summon-spawn-{actor_id}",
                    )
                else:
                    # Register the mobile summon before ActorsEnterVicinity
                    # creates the client's placeholder for the same id.
                    CharacterService._send_monster_spawn_batch(
                        session,
                        group.spawn_batch,
                        label=f"player-summon-spawn-{actor_id}",
                    )
                    session.send_reliable_ordered(
                        encode_actors_enter_vicinity_batch(group.vicinity),
                        track=True,
                        label=f"player-summon-vicinity-{actor_id}",
                    )
                with session.flow_lock:
                    session.gameplay_summon_actor_ids.add(actor_id)
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] published player summon "
                    f"actor={actor_id} "
                    f"template={summon.definition.monster_template_id!r} "
                    f"owner={summon.owner_actor_id} "
                    f"order={'prepare-vicinity-transform-spawn' if stationary_construction else 'spawn-then-vicinity'}"
                )

    @staticmethod
    def _summon_group_for_session(session, summon, group):
        owner = session if session.gameplay_remote_actor_id == summon.owner_actor_id else None
        if owner is None and session.gameplay_presence_callback is not None:
            targets = session.gameplay_presence_callback(session, ("combat_targets",)) or ()
            owner = next((s for actor_id, _position, s in targets
                          if actor_id == summon.owner_actor_id), None)
        hostile = owner is not None and CharacterService._pvp_target_is_hostile(session, owner)
        team = getattr(owner, "gameplay_match_team", None) if owner is not None else None
        health = None
        combat = session.gameplay_combat_state
        if combat is not None:
            with combat.lock:
                pool = getattr(combat, "player_summon_health", {}).get(summon.actor_id)
                health = tuple(pool) if pool is not None else None
        return CharacterService._player_summon_group_for_viewer(
            group, source_owner_actor_id=summon.owner_actor_id,
            viewer_owner_actor_id=CharacterService._viewer_actor_id(session, summon.owner_actor_id),
            hostile=hostile, team_id=team, health=health,
        )

    @staticmethod
    def _player_summon_group_for_viewer(
            group, *, source_owner_actor_id: int,
            viewer_owner_actor_id: int, hostile=False, team_id=None, health=None):
        """Remap a construction's owner identity for one receiving client."""

        source_owner_actor_id = int(source_owner_actor_id)
        viewer_owner_actor_id = int(viewer_owner_actor_id)
        if (source_owner_actor_id == viewer_owner_actor_id and not hostile
                and team_id is None and health is None):
            return group
        commands = []
        for command in group.spawn_batch.commands:
            if isinstance(command, NewMonsterServerCommand):
                commands.append(
                    NewMonsterServerCommand(
                        replace(
                            command.value,
                            field_d8=viewer_owner_actor_id,
                            field_e0=int(team_id) if team_id is not None else 0xFFFFFFFF,
                            field_88=int(health[0]) if health is not None else command.value.field_88,
                            field_90=int(health[1]) if health is not None else command.value.field_90,
                            placement=replace(command.value.placement,
                                              field_00=(0x00010001 if hostile or command.value.category == 2
                                                        else 0x00010004),
                                              field_08=2 if hostile else 0),
                        )
                    )
                )
            elif isinstance(command, StatusEffectServerCommand):
                commands.append(
                    StatusEffectServerCommand(
                        StatusEffect(
                            command.value.clear_existing,
                            tuple(
                                replace(
                                    entry,
                                    field_20=viewer_owner_actor_id,
                                )
                                if int(entry.field_20)
                                == source_owner_actor_id
                                else entry
                                for entry in command.value.entries
                            ),
                        ),
                        command.actor_id,
                    )
                )
            else:
                commands.append(command)
        return replace(
            group,
            spawn_batch=MonsterSpawnBatch(tuple(commands)),
        )

    @staticmethod
    def _send_player_summon_aura_refreshes_to(
            session: Session, commands) -> None:
        """Send rolling aura leases through native StatusEffectCommand."""

        commands = tuple(
            StatusEffectServerCommand(
                StatusEffect(
                    command.value.clear_existing,
                    tuple(
                        replace(
                            entry,
                            field_20=CharacterService._viewer_actor_id(
                                session, entry.field_20
                            ),
                        )
                        for entry in command.value.entries
                    ),
                ),
                command.actor_id,
            )
            for command in commands
        )
        if not commands:
            return
        for command in commands:
            # Retail uses standalone command 0x004f after the actor exists.
            # A 0x002a compound batch is reserved for NewMonster state.
            session.send_reliable_ordered(
                encode_status_effect_batch(
                    command.value,
                    actor_id=int(command.actor_id),
                ),
                track=True,
                label="player-summon-aura-refresh",
            )
