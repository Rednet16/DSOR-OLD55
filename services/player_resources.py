"""Authoritative player health/resource reconciliation and regeneration."""

from __future__ import annotations

import os
import sqlite3
import random
import threading
from functools import lru_cache

from dso_server.runtime.context import *
from dso_server.runtime.transport import Session
from dso_server.gameplay.status_runtime_catalog import load_status_runtime_catalog
from dso_server.persistence.static_schema_compat import LEGACY_HUB_MAPS
from dso_server.gameplay.status_modifier_runtime import (
    evaluate_active_status_modifiers, load_status_modifier_catalog,
    snapshot_player_modifier_sources,
)

# R225 routes every Hit addressed to the local player into its hit-reaction
# branch, even with damage=0 and attacker/source=0. Frozen Sphere's final
# explosion mana talent is a CurrSkillResource restore, so the old server
# announced it with a ResourceMage popup Hit that flashed the character. The
# resource change itself is authoritative in ActorStatsUpdate; only this one
# redundant popup is suppressed.
_RESOURCE_POPUP_SILENT_EFFECT_IDS = frozenset({
    "mage_frozen_orb_final_explosion_mana_talent_aura_effect",
})
_RESOURCE_POPUP_SILENT_NUMERIC_EFFECT_IDS = frozenset({3552})


def _resource_popup_is_hit_flinch(definition) -> bool:
    """True for a resource effect whose popup would flash the local player."""

    resource_id = str(
        getattr(definition, "resource_id", "") or ""
    ).strip().casefold()
    if resource_id in _RESOURCE_POPUP_SILENT_EFFECT_IDS:
        return True
    try:
        effect_id = int(getattr(definition, "effect_id", -1))
    except (TypeError, ValueError):
        return False
    return effect_id in _RESOURCE_POPUP_SILENT_NUMERIC_EFFECT_IDS


def _reconciled_pool_value(
        previous_current: float, previous_maximum: float,
        new_maximum: float, *, minimum: float) -> float:
    """Preserve fullness across a max change; never turn a bonus into healing."""

    bounded_maximum = max(float(minimum), float(new_maximum))
    old_maximum = max(float(minimum), float(previous_maximum))
    old_current = max(float(minimum), float(previous_current))
    if old_current >= old_maximum:
        return bounded_maximum
    return min(bounded_maximum, old_current)


@lru_cache(maxsize=8)
def _resource_bound_effect_ids(database_path: str) -> frozenset[int]:
    """Effects a skill starts with ``OFF:noskillresource``.

    Effects bound to a skill resource use the status row's authored OFF
    trigger, so they are removed when the resource is exhausted.
    """

    ids = set()
    try:
        with sqlite3.connect(
            f"file:{Path(database_path).as_posix()}?mode=ro", uri=True
        ) as database:
            rows = database.execute(
                "SELECT UserStatusEffects FROM _Template_Skill "
                "WHERE UserStatusEffects LIKE '%noskillresource%'"
            ).fetchall()
            for (column,) in rows:
                for raw in str(column or "").split(";"):
                    parts = [part.strip() for part in raw.split(",")]
                    if not any(
                        part.casefold() == "off:noskillresource"
                        for part in parts[1:]
                    ):
                        continue
                    row = database.execute(
                        "SELECT rowid - 1 FROM _Template_StatusEffect "
                        "WHERE Id=? LIMIT 1",
                        (parts[0],),
                    ).fetchone()
                    if row is not None:
                        ids.add(int(row[0]))
    except (OSError, sqlite3.Error):
        return frozenset()
    return frozenset(ids)


def _player_stats_actor_id(actor_id: int) -> int:
    """Address ActorStatsUpdate to this connection's own player actor.

    R225 resolves actor-scoped commands against the local player's
    generational actor id (the value stored at ``world[0x60]`` and compared
    by 0x1401aa3e0); id 1 is unknown and the packet is dropped, so the class
    resource gauge (rage/mana/concentration/steam) never moves. Older clients
    bind the HUD to the fixed local-player alias instead.
    """

    if int(actor_id) > 0:
        return int(actor_id)
    return LOCAL_PLAYER_ACTOR_ID


class PlayerResourceService:
    """Own live vitality limits, skill payments, and resource regeneration."""

    @staticmethod
    def _publish_player_vitals_update(
            s: Session, combat, actor_id: int, *, label: str,
            include_health_snapshot: bool = False,
            health_snapshot_label: str | None = None):
        """Publish the latest live HP/resource pair in socket order.

        Resource-only ActorStatsUpdate packets still contain current HP. Read
        that value after acquiring the per-session publication lock so a
        queued resource update cannot restore HP captured before a maximum
        changed and clamped the player's live pool.
        """

        publication_lock = getattr(
            s, "gameplay_player_vitals_publication_lock", None
        )
        if publication_lock is None:
            with s.flow_lock:
                publication_lock = getattr(
                    s, "gameplay_player_vitals_publication_lock", None
                )
                if publication_lock is None:
                    publication_lock = threading.RLock()
                    s.gameplay_player_vitals_publication_lock = publication_lock

        if combat is None:
            return None
        with publication_lock:
            with s.flow_lock:
                inventory = s.gameplay_inventory
                if inventory is None or s.gameplay_combat_state is not combat:
                    return None
                death_pending = bool(s.gameplay_death_pending)
            with combat.lock:
                health = combat.player_health.get(int(actor_id))
                if health is None:
                    maximum = max(1, int(combat.player_maximum_health))
                    current = min(
                        maximum, max(0, int(round(inventory.health_points)))
                    )
                else:
                    maximum = max(
                        1, int(health[1] if len(health) > 1 else health[0])
                    )
                    current = min(maximum, max(0, int(health[0])))
                    health[0] = current
                if int(actor_id) == int(combat.player_actor_id):
                    combat.player_current_health = current
                resource = combat.player_resource.get(int(actor_id))
                current_resource = (
                    max(0.0, float(resource[0]))
                    if resource is not None
                    else max(0.0, float(inventory.secondary_resource))
                )
            published_health = 0 if death_pending else current
            with s.flow_lock:
                if (
                    s.gameplay_inventory is not inventory
                    or s.gameplay_combat_state is not combat
                ):
                    return None
                if not death_pending:
                    inventory.health_points = float(current)
                inventory.secondary_resource = float(current_resource)
            s.send_reliable_ordered(
                encode_actor_stats_update_batch(
                    ActorStatsUpdate(published_health, current_resource),
                    actor_id=_player_stats_actor_id(actor_id),
                ),
                track=True,
                label=label,
            )
            if include_health_snapshot:
                CharacterService._send_player_vitals_snapshot(
                    s,
                    current_health=published_health,
                    maximum_health=maximum,
                    label=(health_snapshot_label or f"{label}-max"),
                )
            result = published_health, maximum, current_resource

        presence_callback = getattr(s, "gameplay_presence_callback", None)
        if (callable(presence_callback)
                and getattr(s, "gameplay_presence_ready", False)
                and not getattr(s, "gameplay_presence_departed", False)):
            presence_callback(
                s,
                (
                    "player_vitals",
                    int(actor_id),
                    int(published_health),
                    int(maximum),
                    float(current_resource),
                ),
            )
        return result

    @staticmethod
    def _end_player_runtime_effects(s: Session, matches, *, label: str) -> bool:
        """End the player's own running effects that ``matches`` selects.

        Each one is dropped with its timers, removed on the client with the
        retail no-details cleanup (also relayed to the viewers) and the vitals
        it changed are reconciled. Returns whether any ended.
        """

        from dso_server.services.item_set_programs import stop_item_set_effects
        tracked = getattr(s, "gameplay_item_set_programs", {})
        set_ids = {entry.effect_id for instance_id, (entry, _expiry)
                   in tuple(s.gameplay_runtime_status_effects.items())
                   if instance_id in tracked and matches(entry)}
        if set_ids:
            stop_item_set_effects(s, set_ids, server_tick=s.gameplay_chase_server_tick)
        timers = []
        removed = []
        with s.flow_lock:
            now = time.perf_counter()
            for instance_id, (entry, expires_at) in tuple(
                s.gameplay_runtime_status_effects.items()
            ):
                if expires_at is not None and expires_at <= now:
                    continue
                if not matches(entry):
                    continue
                s.gameplay_runtime_status_effects.pop(instance_id, None)
                for prefix in ("player-status-tick", "runtime-effect-expire"):
                    timer = s.gameplay_projectile_timers.pop(
                        (prefix, int(instance_id)), None
                    )
                    if timer is not None:
                        timers.append(timer)
                removed.append(entry)
            server_tick = int(s.gameplay_chase_server_tick) & 0xFFFFFFFF
            if removed:
                s.gameplay_disabled_feature_cache = None
        for timer in timers:
            timer.cancel()
        if not removed:
            return bool(set_ids)
        value = StatusEffect(False, tuple(
            CharacterService._consumable_cleanup_entry(
                entry, server_tick=server_tick
            )
            for entry in removed
        ))
        s.send_reliable_ordered(
            encode_status_effect_batch(
                value, actor_id=CharacterService._inventory_actor_id(s)
            ),
            track=True,
            label=label,
        )
        if s.gameplay_presence_callback is not None:
            s.gameplay_presence_callback(s, ("status_effects", (value,)))
        CharacterService._refresh_player_combat_vitals(
            s, inventory_changed=False
        )
        CharacterService._apply_player_status_resource(
            s, tuple(removed), phase="stop",
        )
        return True

    @staticmethod
    def _end_resource_bound_effects(s: Session) -> bool:
        """End the effects that last only while the skill resource does."""

        combat = s.gameplay_combat_state
        path = (
            combat.encounter.static_database_path
            if combat is not None else DEFAULT_STATIC_DB_PATH
        )
        ids = _resource_bound_effect_ids(str(path))
        if not ids:
            return False
        return CharacterService._end_player_runtime_effects(
            s,
            lambda entry: int(entry.effect_id) in ids,
            label="player-resource-exhausted",
        )

    @staticmethod
    def _refresh_player_combat_vitals(
            s: Session, *, inventory_changed: bool = True) -> None:
        """Refresh maxima/recovery and clamp both live pools."""

        combat = s.gameplay_combat_state
        character = s.gameplay_character
        inventory = s.gameplay_inventory
        if character is None or inventory is None:
            return
        character_id = int(getattr(character, "character_id", 0))
        if combat is None and character_id <= 0:
            # An actor-less inventory snapshot is not a live player and has
            # no valid ActorStatsUpdate target (used by offline tooling).
            return
        if inventory_changed:
            invalidate_player_combat_stats(s, inventory_changed=True)
        database_path = (
            combat.encounter.static_database_path
            if combat is not None else DEFAULT_STATIC_DB_PATH
        )
        modifier_sources = CharacterService._active_skill_modifier_sources(s)
        stats = calculate_player_combat_stats(
            database_path,
            cache_owner=s,
            class_name=CLASS_NAMES.get(int(character.class_id), "mage"),
            level=max(1, int(getattr(character, "level", 1))),
            inventory=inventory,
            modifier_sources=modifier_sources,
        )
        town_rest = str(getattr(s, "gameplay_map", "")) in LEGACY_HUB_MAPS
        # Refreshes also run on talent edits. Rage is generated by gameplay.
        rest_resource = town_rest and CLASS_NAMES.get(int(character.class_id)) != "warrior"
        CharacterService._refresh_admin_speed(s, stats=stats)
        actor_id = (
            s.gameplay_remote_actor_id
            or (
                CharacterService._remote_actor_id(character_id)
                if character_id > 0
                else (
                    combat.player_actor_id
                    if combat is not None else LOCAL_PLAYER_ACTOR_ID
                )
            )
        )
        from dso_server.gameplay.fighting_capability import (
            calculate_fighting_capability,
        )
        from dso_server.protocol.player_init_protocol import (
            FIGHTING_CAPABILITY_UPDATE_COMMAND,
            FightingCapability,
            ServerCommand,
            encode_server_command_batch,
        )

        capability = calculate_fighting_capability(
            database_path,
            class_name=CLASS_NAMES.get(int(character.class_id), "mage"),
            level=max(1, int(getattr(character, "level", 1))),
            inventory=inventory,
            modifier_sources=modifier_sources,
            stats=stats,
            pvp=bool(getattr(s, "gameplay_pvp_enabled", False)),
        )
        with s.flow_lock:
            previous_capability = getattr(
                s, "gameplay_fighting_capability", None
            )
            if previous_capability != capability:
                s.gameplay_fighting_capability = capability
                publish_capability = True
            else:
                publish_capability = False
        if publish_capability:
            capability_packet, capability_bits = encode_server_command_batch(
                (ServerCommand(
                    FIGHTING_CAPABILITY_UPDATE_COMMAND,
                    FightingCapability(capability),
                    int(actor_id),
                ),),
                include_terminator=True,
            )
            s.send_reliable_ordered_split(
                capability_packet,
                total_bit_length=capability_bits,
                track=True,
                label_prefix="fighting-capability-update",
            )
        health_maximum_changed = False
        if combat is None:
            previous_current = max(1, int(round(inventory.health_points)))
            previous_resource = max(
                0.0, float(inventory.secondary_resource)
            )
            current = (
                int(stats.maximum_health)
                if town_rest
                else min(int(stats.maximum_health), previous_current)
            )
            current_resource = (
                float(stats.maximum_resource)
                if rest_resource
                else min(float(stats.maximum_resource), previous_resource)
            )
            publish = (
                int(current) != previous_current
                or abs(float(current_resource) - previous_resource) > 1e-6
            )
        else:
            background_work_started = False
            with combat.lock:
                had_background_work = bool(
                    getattr(combat, "player_summons", ())
                    or getattr(combat, "has_regenerating_players", False)
                )
                old_health = combat.player_health.get(
                    int(actor_id),
                    [int(stats.maximum_health), int(stats.maximum_health)],
                )
                old_resource = combat.player_resource.get(
                    int(actor_id),
                    [float(inventory.secondary_resource), float(stats.maximum_resource)],
                )
                previous = (
                    int(old_health[0]),
                    int(old_health[1]),
                    float(old_resource[0]),
                    float(old_resource[1]),
                )
                reconciled_health = _reconciled_pool_value(
                    previous[0],
                    previous[1],
                    stats.maximum_health,
                    minimum=0.0,
                )
                if town_rest:
                    reconciled_health = int(stats.maximum_health)
                reconciled_resource = _reconciled_pool_value(
                    previous[2],
                    previous[3],
                    stats.maximum_resource,
                    minimum=0.0,
                )
                if rest_resource:
                    reconciled_resource = float(stats.maximum_resource)
                combat.register_player(
                    actor_id,
                    stats.maximum_health,
                    current_health=reconciled_health,
                    regeneration_fraction=stats.health_regeneration_fraction,
                    regeneration_absolute=stats.health_regeneration_absolute,
                    regeneration_interval=stats.health_regeneration_interval,
                    maximum_resource=stats.maximum_resource,
                    current_resource=reconciled_resource,
                    resource_regeneration_fraction=(
                        stats.resource_regeneration_fraction
                    ),
                    resource_regeneration_absolute=(
                        stats.resource_regeneration_absolute
                    ),
                    resource_regeneration_interval=(
                        stats.resource_regeneration_interval
                    ),
                    resource_regeneration_delay=(
                        stats.resource_regeneration_delay
                    ),
                )
                background_work_started = (
                    not had_background_work
                    and bool(
                        getattr(combat, "player_summons", ())
                        or getattr(combat, "has_regenerating_players", False)
                    )
                )
                current, maximum = combat.player_health[int(actor_id)]
                current_resource, maximum_resource = (
                    combat.player_resource[int(actor_id)]
                )
            publish = previous != (
                int(current),
                int(maximum),
                float(current_resource),
                float(maximum_resource),
            )
            health_maximum_changed = int(previous[1]) != int(maximum)
            if health_maximum_changed and os.getenv("DSO_VITALS_TRACE", "1") != "0":
                # A refresh that moves the pool maximum also rescales the
                # current value, which is what pushes the client's globe above
                # the sheet maximum it computed at initialization.
                print(
                    f"[Vitals] refresh max_health={int(previous[1])} -> "
                    f"{int(maximum)} (current {int(previous[0])} -> "
                    f"{int(current)}) map={getattr(s, 'gameplay_map', None)!r} "
                    f"sources={len(modifier_sources)} "
                    f"inventory_changed={bool(inventory_changed)}"
                )
        with s.flow_lock:
            if s.gameplay_inventory is not inventory:
                return
            inventory.health_points = float(current)
            inventory.secondary_resource = float(current_resource)
        if combat is not None and (publish or health_maximum_changed):
            # ActorStatsUpdate has no maximum. Keep it ordered with the paired
            # Hit snapshot, and read the latest pool only after taking the
            # publication lock in case a concurrent resource tick was queued.
            PlayerResourceService._publish_player_vitals_update(
                s, combat, actor_id,
                label="player-vitals-reconciled",
                include_health_snapshot=health_maximum_changed,
                health_snapshot_label="player-vitals-max-reconciled",
            )
        elif publish:
            s.send_reliable_ordered(
                encode_actor_stats_update_batch(
                    ActorStatsUpdate(current, current_resource),
                    actor_id=_player_stats_actor_id(actor_id),
                ),
                track=True,
                label="player-vitals-reconciled",
            )
        if (
            combat is not None
            and background_work_started
            and getattr(s, "gameplay_presence_ready", False)
        ):
            # Equipping a regeneration jewel can turn an idle, already
            # wounded player into background work without any monster or cast
            # event to restart the map worker. Re-arm it after the stat update
            # so the newly registered recovery rate starts ticking.
            CharacterService._start_monster_chase(s)

    @staticmethod
    def _apply_player_skill_resource(
            s: Session, combat, *, skill_index: int,
            modifier_sources: tuple[object, ...], now: float,
            on_commit=None, defer_gain=False, hit_gain_fraction=None, hit_cast_id=None) -> bool:
        """Atomically pay/gain one cast and publish its exact resource pool.

        ``on_commit`` marks a successful debit before publication can fail.
        It runs under combat.lock and must only update caller-local state;
        callbacks must not take another lock or perform I/O.
        """

        with s.flow_lock:
            character = s.gameplay_character
            inventory = s.gameplay_inventory
            if character is None or s.gameplay_combat_state is not combat:
                return False
            # Production skill ingress always follows InventoryInfo. Minimal
            # protocol harnesses have no authoritative resource pool to debit.
            if inventory is None:
                return True
            actor_id = (
                s.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(character.character_id)
            )
            class_name = CLASS_NAMES.get(int(character.class_id), "mage")
            level = max(1, int(getattr(character, "level", 1)))
        if hit_gain_fraction is not None:
            cost_fraction, gain_fraction = 0.0, hit_gain_fraction
        else:
            cost_fraction, gain_fraction = combat.player_skill_resource_fractions(
                skill_index,
                modifier_sources=tuple(modifier_sources),
            )
            if defer_gain:
                gain_fraction = 0.0
        # The client prices skills against the class's base pool for its
        # level, not the maximum pets and wisdom raise (see
        # LocalCombatState.apply_player_skill_resource).
        resource_pool = prime_player_combat_database(
            combat.encounter.static_database_path
        ).base_resource(class_name, level)
        if os.getenv("DSO_SKILL_TRACE", "0").strip().lower() in {"1", "true", "yes"}:
            # What a cast pays and which active effects priced it (Banner of
            # War's ResourceCost -100% is effect 5530).
            effect_ids = sorted({int(getattr(m, "effect_id", -1)) for m in modifier_sources
                                 if getattr(m, "effect_id", None) is not None})
            print(f"[skill-resource] skill {skill_index} cost {cost_fraction:.3f} "
                  f"gain {gain_fraction:.3f} pool {resource_pool:g} effects {effect_ids}")
        if cost_fraction <= 0.0 and gain_fraction <= 0.0:
            return True
        with combat.lock:
            # One base grant per damaging swing, shared by monster and PvP impacts.
            if hit_cast_id is not None and not combat.claim_player_proc_cast(
                actor_id, 0x30000000 | int(skill_index), hit_cast_id, now=now,
            ):
                return True
            pool = combat.player_resource.get(int(actor_id))
            before = float(pool[0]) if pool is not None else resource_pool
            accepted, current, _maximum, cost, gain = (
                combat.apply_player_skill_resource(
                    actor_id,
                    cost_fraction=cost_fraction,
                    gain_fraction=gain_fraction,
                    now=now,
                    resource_pool=resource_pool,
                )
            )
            if accepted and on_commit is not None:
                on_commit()
            current_health = combat.player_health.get(
                int(actor_id), [max(1, int(round(inventory.health_points)))]
            )[0]
        with s.flow_lock:
            if s.gameplay_inventory is not inventory:
                return False
            inventory.secondary_resource = float(current)
            rage_feedback = None
            if accepted and hit_gain_fraction is not None and current > before:
                effect_id = load_status_runtime_catalog(
                    combat.encounter.static_database_path
                ).effect_ids["warrior_resourceonhit"]
                tick = CharacterService._next_session_tick(s.gameplay_chase_server_tick, now)
                rage_feedback = StatusEffectEntry(
                    effect_id=effect_id, field_04=s.gameplay_next_status_effect_instance_id,
                    field_08=tick, field_0c=((tick + 1) & 0xFFFFFFFF) or 1,
                    field_10=1, field_14=SERVER_TICKS_PER_SECOND, field_18=0,
                    field_1c=level, field_20=actor_id, field_25=False, field_26=False,
                    field_39=False, has_details=True, values=(float(current - before),),
                )
                s.gameplay_next_status_effect_instance_id += 1
        try:
            if rage_feedback is not None:
                # The native gain effect draws signed resource text. Follow it
                # with the absolute balance so the client applies the gain once.
                s.send_reliable_ordered(
                    encode_status_effect_batch(StatusEffect(False, (rage_feedback,)), actor_id=actor_id),
                    track=True, label="rage-attack-hit-feedback",
                )
            PlayerResourceService._publish_player_vitals_update(
                s, combat, actor_id,
                label=(
                    "player-skill-resource"
                    if accepted else "player-skill-resource-rejected"
                ),
            )
        finally:
            # A rejected cast, a generator, or a free cast never spent a
            # resource. Successful debits still proc if publication fails.
            if accepted and float(cost) > 0.0:
                from dso_server.services.item_set_events import dispatch_item_set_event
                dispatch_item_set_event(
                    s, "costskillresource",
                    server_tick=int(s.gameplay_chase_server_tick),
                    event_seed=int(skill_index),
                )
        if accepted:
            CharacterService._request_account_save(s, "skill resource changed")
            if float(current) <= 1e-6:
                CharacterService._end_resource_bound_effects(s)
        else:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] rejected skill index "
                f"{int(skill_index)}: resource={current:.0f}, "
                f"cost={cost:.0f}, gain={gain:.0f}"
            )
        return bool(accepted)

    @staticmethod
    def _consume_active_essence(
            s: Session, combat, *, skill_index: int) -> bool:
        """Spend the active essence's ``AmmoCost`` for one accepted cast.

        Only the essence in the active ammunition slot burns; the parked one
        waits for the switch key. A stack smaller than the cost is used up
        rather than blocking the cast, matching the client's own bookkeeping.
        When the stack is gone its allocation is dropped, the combat stats are
        rebuilt so the damage factor and ammunition type stop applying, and
        the change is saved eagerly; ordinary decrements ride the coalesced
        save. Battlegrounds are exempt: essences do nothing there.

        Returns whether anything was spent.
        """

        if not ESSENCE_CONSUMPTION_ENABLED or combat is None:
            return False
        if getattr(s, "gameplay_match", None) is not None:
            return False
        cost = combat.player_skill_ammo_cost(skill_index)
        if cost <= 0:
            return False
        with s.flow_lock:
            inventory = s.gameplay_inventory
            character = s.gameplay_character
        if inventory is None or character is None:
            return False
        essence_id = next(
            (
                item_id
                for item_id, slots in active_equipment_slots(inventory).items()
                if active_ammunition_equipment_slot() in slots
            ),
            None,
        )
        if essence_id is None:
            return False
        essence = next(
            (item for item in inventory.items if int(item.item_id) == essence_id),
            None,
        )
        if essence is None or int(essence.amount) <= 0:
            return False
        with s.flow_lock:
            modifiers = snapshot_player_modifier_sources(s)
        bonuses = evaluate_active_status_modifiers(
            load_status_modifier_catalog(combat.encounter.static_database_path),
            modifiers,
        )
        # Called only after ingress/cooldown/resource validation accepts the
        # cast. Roll once here, never during a preflight or a rejected cast.
        cost = bonuses.essence_cost(
            int(cost), roll=random.random() if bonuses.ignore_essence_cost > 0 else 1.0,
        )
        if cost <= 0:
            return False
        spent = min(int(cost), int(essence.amount))
        try:
            updated, delta, depleted = consume_equipped_stack(
                inventory, essence_id, spent
            )
        except ValueError as exc:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] could not spend essence "
                f"{essence.template_id!r}: {exc}"
            )
            return False
        with s.flow_lock:
            # Another inventory mutation won the race; keep this cast free
            # rather than spending from a snapshot that is no longer live.
            if s.gameplay_inventory is not inventory:
                return False
            s.gameplay_inventory = updated
        packet, packet_bits = encode_server_command_batch(
            (
                ServerCommand(
                    INVENTORY_INFO_COMMAND,
                    delta,
                    (
                        CharacterService._inventory_actor_id(s)
                    ),
                ),
            ),
            include_terminator=True,
        )
        CharacterService._send_world_loot_state_batch(
            s, packet, packet_bits, label="essence-consumed"
        )
        if depleted:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] essence {essence.template_id!r} "
                f"used up by skill index {int(skill_index)}"
            )
            # The damage factor and ammunition type came from this item.
            CharacterService._refresh_player_combat_vitals(s)
            CharacterService._request_account_save(
                s, "essence depleted", flush=True
            )
        else:
            CharacterService._request_account_save(s, "essence consumed")
        return True

    @staticmethod
    def _resource_combat_text_type(
            character, *, deadly_blow_restore: bool) -> str:
        """Return the R225 combat text template matching the character's class."""

        class_id = getattr(character, "class_id", None)
        class_name = (
            CLASS_NAMES.get(
                int(class_id), str(getattr(character, "class_name", "") or "")
            )
            if class_id is not None
            else str(getattr(character, "class_name", "") or "")
        ).casefold()
        by_class = {
            "ranger": "ResourceRanger",
            "warrior": "ResourceWarrior",
            "mage": "ResourceMage",
            "dwarf": "ResourceDwarf",
        }
        return by_class.get(
            class_name,
            "ResourceRanger" if deadly_blow_restore else "ResourceOther",
        )

    @staticmethod
    def _apply_player_status_resource(
            s: Session, definitions, *, ticks: bool = False,
            show_combat_text: bool = True, phase: str = "start") -> None:
        """Apply start, periodic, or terminal ``CurrSkillResource`` programs."""

        definitions = tuple(
            definition for definition in definitions
            if str(phase).casefold() in {"done", "stop"}
            or "currskillresource" in definition.modifier_kinds
        )
        if not definitions:
            return
        deadly_blow_restore = any(
            str(getattr(definition, "resource_id", "")).casefold()
            == "ranger_mightystab_kill"
            for definition in definitions
        )
        popup_suppressed = any(
            _resource_popup_is_hit_flinch(definition)
            for definition in definitions
        )
        with s.flow_lock:
            combat = s.gameplay_combat_state
            character = s.gameplay_character
            inventory = s.gameplay_inventory
            if combat is None or character is None or inventory is None:
                return
            actor_id = (
                s.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(character.character_id)
            )
            combat_text_type = PlayerResourceService._resource_combat_text_type(
                character, deadly_blow_restore=deadly_blow_restore,
            )
        with combat.lock:
            resource = combat.player_resource.get(int(actor_id))
            if resource is None:
                return
            current, maximum = resource
            previous_current = float(current)
            if ticks:
                delta = combat.player_status_resource_delta(
                    definitions, maximum_resource=maximum, ticks=True
                )
            elif str(phase).casefold() in {"done", "stop"}:
                delta = combat.player_status_resource_delta(
                    definitions,
                    maximum_resource=maximum,
                    phase=str(phase).casefold(),
                )
            else:
                # Keep compatibility with small protocol harnesses and other
                # callers whose combat adapter only implements start grants.
                delta = combat.player_status_resource_delta(
                    definitions, maximum_resource=maximum
                )
            next_current = min(
                float(maximum), max(0.0, float(current) + float(delta))
            )
            resource_changed = abs(next_current - float(current)) > 1e-6
            if not resource_changed and not deadly_blow_restore:
                return
            current = next_current
            recovered = max(0.0, float(current) - previous_current)
            health = combat.player_health.get(
                int(actor_id),
                [max(1, int(round(inventory.health_points)))] * 2,
            )
            current_health = health[0]
            maximum_health = health[1] if len(health) > 1 else health[0]
            if resource_changed:
                resource[0] = current
                resource_now = time.perf_counter()
                combat.last_player_resource_change_at[int(actor_id)] = resource_now
                combat.last_player_resource_regeneration_at[
                    int(actor_id)
                ] = resource_now
        if resource_changed:
            published_vitals = PlayerResourceService._publish_player_vitals_update(
                s, combat, actor_id, label="player-status-resource",
            )
            if published_vitals is not None:
                current_health, maximum_health, current = published_vitals
        popup_amount = (
            recovered
            if recovered > 0.0
            else (max(0.0, float(delta)) if deadly_blow_restore else 0.0)
        ) if show_combat_text else 0.0
        if popup_amount > 0.0 and not popup_suppressed:
            from dso_server.services.combat_resolution import (
                _note_published_vitals,
                _player_feedback_damage,
                _trace_player_feedback_hit,
            )
            hit_actor_id = int(actor_id or LOCAL_PLAYER_ACTOR_ID)
            with CharacterService._player_vitals_publication_lock(s):
                current_health, maximum_health = (
                    CharacterService._latest_player_vitals(
                        s, actor_id, current_health, maximum_health
                    )
                )
                resource_hit = Hit(
                    server_tick=int(s.gameplay_chase_server_tick) & 0xFFFFFFFF,
                    hit_tags=(0,),
                    field_48=False,
                    field_49=False,
                    current_health=max(1, int(current_health)),
                    maximum_health=max(1, int(maximum_health)),
                    absorbed_damage=0,
                    shield_damage=0,
                    damage=_player_feedback_damage(
                        max(1, int(round(popup_amount)))
                    ),
                    damage_type=0,
                    # R225 HandleHitCommand skips AddCombatText whenever
                    # target_actor_id == attacker_actor_id for the local player.
                    attacker_actor_id=0,
                    source_actor_id=0,
                    skill_id=0,
                    impact_strength=0.0,
                    field_80=False,
                    field_81=False,
                    combat_text_type=combat_text_type,
                )
                _trace_player_feedback_hit(
                    "player-status-resource-popup", resource_hit
                )
                # The client's HUD follows this Hit, so keep the record used
                # to suppress a redundant republish in step with it.
                _note_published_vitals(
                    s,
                    current_health=resource_hit.current_health,
                    maximum_health=resource_hit.maximum_health,
                )
                if os.getenv("DSO_HIT_TRACE", "").strip().casefold() in {
                    "1", "true", "yes", "on",
                }:
                    # This popup is a Hit addressed to the local player, so it
                    # belongs in the same trace as real hits.
                    print(
                        f"[Combat] player-resource-popup "
                        f"actor={hit_actor_id} "
                        f"damage={resource_hit.damage} "
                        f"text={combat_text_type!r} "
                        f"hp={resource_hit.current_health}/"
                        f"{resource_hit.maximum_health}"
                    )
                s.send_reliable_ordered(
                    encode_combat_batch(CombatBatch((
                        HitServerCommand(resource_hit, hit_actor_id),
                    ))),
                    track=True,
                    label=(
                        "deadly-blow-concentration-popup"
                        if deadly_blow_restore
                        else "player-status-resource-popup"
                    ),
                )
        elif popup_suppressed and popup_amount > 0.0 and resource_changed:
            # No popup Hit is sent for the Frozen Sphere talent, so record the
            # ActorStatsUpdate pair here. Otherwise the next pool republish
            # would be treated as a change it has to announce with another Hit.
            from dso_server.services.combat_resolution import (
                _note_published_vitals,
            )
            with CharacterService._player_vitals_publication_lock(s):
                current_health, maximum_health = (
                    CharacterService._latest_player_vitals(
                        s, actor_id, current_health, maximum_health
                    )
                )
                _note_published_vitals(
                    s,
                    current_health=current_health,
                    maximum_health=maximum_health,
                )

    @staticmethod
    def _apply_base_resource_regeneration(
            target_sessions, resource_regeneration) -> None:
        """Publish class resource regeneration/decay without combat text."""

        latest_by_actor = {
            int(actor_id): float(current)
            for actor_id, current, _maximum, _delta in resource_regeneration
        }
        for actor_id, current_resource in latest_by_actor.items():
            target_session = target_sessions.get(actor_id)
            if target_session is None:
                continue
            PlayerResourceService._publish_player_vitals_update(
                target_session,
                target_session.gameplay_combat_state,
                actor_id,
                label="passive-resource-regeneration",
            )
            if current_resource <= 1e-6:
                CharacterService._end_resource_bound_effects(target_session)


__all__ = ["PlayerResourceService"]
