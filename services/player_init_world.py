"""Map load, command construction, and delivery for player initialization.

The phases here run after
:class:`~dso_server.services.player_init_state.PlayerInitializationState` is
committed to the session: the map and its encounter are loaded, the typed 0x85
batch is built and split, and the follow-up snapshots the client does not
request on its own are sent.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from dso_server.runtime.context import *
from dso_server.runtime.transport import Session
from dso_server.persistence.static_schema_compat import LEGACY_HUB_MAPS
from dso_server.services.player_init_state import PlayerInitializationState
from dso_server.gameplay.local_map_state import load_local_item_spawn_points
from dso_server.gameplay.moon_attire import MOON_ATTIRE_BY_PRODUCT
from dso_server.gameplay.dragan_state import (
    dragan_secret_portal_target_flag,
)
from dso_server.protocol.world_loot_protocol import (
    build_map_item_spawnpoint_drops,
)
from dso_server.protocol.reward_protocol import (
    DAILY_LOGIN_NOTIFICATION_KIND, daily_login_notification_guid,
    ANNIVERSARY_OCP_PRODUCT_KEYS,
    daily_login_offers,
    resolve_ocp_booking_reward,
    storage_extension_offers,
)
from dso_server.protocol.gem_protocol import encode_item_info_response
from dso_server.protocol.player_init_protocol import (
    ACTORS_ENTER_VICINITY_COMMAND,
    CURRENCY_CHANGED_COMMAND,
    CurrencyChanged,
    FIGHTING_CAPABILITY_UPDATE_COMMAND,
    FightingCapability,
    GROUP_XP_CHANGED_COMMAND,
    GroupXPChanged,
    NEW_NPC_COMMAND,
    NEW_PLAYER_COMMAND,
    OBSTACLE_UPDATE_COMMAND,
    ObstacleState,
    ObstacleUpdate,
    PLAYER_READY_COMMAND,
    SKILL_BOOK_INFO_COMMAND,
    QuickSlotInfo,
    QuickSlotsInfo,
    TIMED_CHALLENGES_INFO_COMMAND,
    VARIATION_INFO_COMMAND,
)
from dso_server.protocol.gameplay_protocol import (
    ActorStatsUpdate,
    ActorsEnterVicinity,
    ActorsEnterVicinityBatch,
    encode_actor_stats_update_batch,
    encode_actors_enter_vicinity_batch,
)
from dso_server.protocol.command_ids import command_names
from dso_server.protocol.skill_book_protocol import skill_book_snapshot
from dso_server.protocol.currency_protocol import (
    GAME_CURRENCY_CHANGED_COMMAND,
    GameCurrencyChanged,
    normalize_game_currency_balances,
)
from dso_server.gameplay.skin_unlocks import load_skin_unlock_customizations
from dso_server.gameplay.stickerbook_state import (
    release225_mount_quickbar_resources,
)


_INIT_SKIP_ENV = "DSO_INIT_SKIP_COMMANDS"
_INIT_TRACE_ENV = "DSO_INIT_COMMAND_TRACE"
_FOLLOWUP_SKIP_ENV = "DSO_FOLLOWUP_SKIP_COMMANDS"
_FOLLOWUP_OFF_ENV = "DSO_INIT_SKIP_FOLLOWUPS"
_CURRENCY_TRACE_ENV = "DSO_CURRENCY_TRACE"
_CURRENCY_NOTIFY_ENV = "DSO_CURRENCY_SNAPSHOT_NOTIFY"
_SKIP_STRUCTURAL = (NEW_PLAYER_COMMAND, PLAYER_READY_COMMAND)

# The 0x85 batch of a level-capped character is ~220 KB, i.e. ~185 split
# fragments, and it is handed to the socket as one burst.
#
# Pacing those fragments was tried and measured on 2026-12-04; it is off by
# default because it made the reliable backlog worse, not better. The pending
# table is filled at enqueue time, not at transmit time, so a paced batch keeps
# ~185 entries "pending" for the whole pacing window. Two map entries of nearly
# identical size:
#
#   burst   227281 B, recovered 0.019 s, peak 189, max_ack 42.7 ms
#   paced   222636 B, recovered 0.574 s, peak 314, max_ack 81.7 ms
#
# The 0.574 s is the pacing window itself (185 x 3.07 ms = 0.568 s); every
# follow-up snapshot queues behind it and the soft-limit suppression that stops
# optional monster traffic stays armed for that whole time. `DSO_INIT_PACE_KBPS`
# remains as an A/B switch for links where the burst really is the problem.
_INIT_PACE_ENV = "DSO_INIT_PACE_KBPS"
_INIT_PACE_DEFAULT_KBPS = 0.0


def _init_command_label(command_id: int) -> str:
    """Return a short, greppable name for an initialization command."""

    names = command_names(command_id)
    if not names:
        return f"0x{command_id:04x}"
    short = names[0].split("::")[-1]
    return short.removesuffix("Command") or short


def _switch_enabled(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() not in {
        "0", "false", "no", "off", "",
    }


def _initialization_pace_seconds() -> float:
    """Per-fragment send spacing for the 0x85 batch, in seconds.

    ``DSO_INIT_PACE_KBPS`` is a byte-rate budget in KiB/s. The default ``0``
    disables pacing and keeps the single burst: pacing lengthened the reliable
    backlog window from 19 ms to 574 ms on a real entry (see the constant
    above). A non-zero value spreads the fragments over the loading screen
    without reordering them -- order indexes are still allocated in one atomic
    transaction and only the send deadline moves.
    """

    raw = os.getenv(_INIT_PACE_ENV, "").strip()
    try:
        kbps = float(raw) if raw else _INIT_PACE_DEFAULT_KBPS
    except ValueError:
        kbps = _INIT_PACE_DEFAULT_KBPS
    if not kbps > 0:
        return 0.0
    return FRAG_SIZE / (kbps * 1024.0)


def _currency_snapshot_notify() -> bool:
    """Whether the init ``CurrencyChanged`` rebuilds the pouch UI.

    The keyed wallet now rides in ``NewPlayer`` (+0x1d0), so no gain feedback
    is involved: a notified ``CurrencyChanged`` merely tells the already
    filled pouch to redraw. Earlier runs with ``notify=False`` left the badge
    rendering zeroes even though the wallet was present, so the notified form
    is the default. ``DSO_CURRENCY_SNAPSHOT_NOTIFY=0`` remains an A/B switch.
    """

    return os.getenv(_CURRENCY_NOTIFY_ENV, "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _currency_pouch_restore_actor(*wallets) -> bool:
    """Whether the client's currency badge is already showing a balance.

    A cold login builds the pouch from scratch, so the client-side wallet
    still reads as "empty" while the initialization batch (NewPlayer and the
    snapshot commands) is consumed -- the badge renders itself from what it
    receives and plays no gain feedback. Every later entry reuses the same
    client process and pouch instance, so it must treat the incoming wallet as
    a *restore* and stay silent.

    Zero balances are not evidence of a fresh pouch: a character can hold 0
    Gold or 0 realm fragments and still have a live badge, so only the
    presence of a wallet (any structure applied before) counts.
    """

    from dso_server.protocol.player_init_protocol import CurrencyChanged

    for wallet in wallets:
        if isinstance(wallet, CurrencyChanged):
            return True
        if isinstance(wallet, Mapping) and wallet:
            return True
    return False


def _parse_init_skip_spec(raw: str, tag: str):
    """Parse a skip spec into opcodes, name prefixes and index ranges.

    ``#12-40`` selects positions in the batch, ``0x0050``/``80`` selects an
    opcode, and a bare word such as ``QuickSlots`` matches a command name by
    prefix.  Everything is optional and comma separated.
    """

    ids: set[int] = set()
    names: set[str] = set()
    ranges: list[tuple[int, int]] = []
    for token in re.split(r"[,;\s]+", raw):
        if not token:
            continue
        if token.startswith("#"):
            first_raw, _, last_raw = token[1:].partition("-")
            last_raw = last_raw.lstrip("#")
            try:
                first = int(first_raw)
                last = int(last_raw) if last_raw else first
            except ValueError:
                print(f"[{tag}] ignoring malformed range {token!r}")
                continue
            ranges.append((min(first, last), max(first, last)))
        elif token.lower().startswith("0x"):
            ids.add(int(token, 16))
        elif token.isdigit():
            ids.add(int(token))
        else:
            names.add(token.lower().removesuffix("command"))
    return ids, names, tuple(ranges)


def _filter_initialization_commands(
        commands: tuple,
        spec_env: str = _INIT_SKIP_ENV,
        tag: str = "InitSkip",
        structural: tuple = _SKIP_STRUCTURAL,
        trace_label: str = "InitBatch") -> tuple:
    """Print and optionally prune a batch for diagnosis.

    ``DSO_INIT_COMMAND_TRACE=1`` lists the batch as ``index:Name`` so a
    bisection range can be picked; ``spec_env`` drops the selected commands
    before the batch is encoded.  A leading ``!`` inverts the selection, which
    keeps only the listed commands -- the quickest way to prove whether a
    client-side reaction (a sound or animation with no server-side
    counterpart) comes from the batch at all.  Both switches are diagnostics:
    with neither set the batch is byte-for-byte unchanged.
    """

    if _switch_enabled(_INIT_TRACE_ENV):
        for start in range(0, len(commands), 8):
            chunk = " | ".join(
                f"{index}:{_init_command_label(commands[index].command_id)}"
                for index in range(start, min(start + 8, len(commands)))
            )
            print(f"[{trace_label}] {chunk}")
    raw = os.getenv(spec_env, "").strip()
    if not raw:
        return commands
    invert = raw.startswith("!")
    ids, names, ranges = _parse_init_skip_spec(
        raw[1:] if invert else raw, tag
    )
    if not ids and not names and not ranges:
        print(f"[{tag}] spec={raw!r} selected nothing")
        return commands
    labels = [_init_command_label(command.command_id) for command in commands]
    matched = [
        command.command_id in ids
        or any(labels[index].lower().startswith(name) for name in names)
        or any(first <= index <= last for first, last in ranges)
        for index, command in enumerate(commands)
    ]
    # Without "!" the spec lists what to drop; with it, what to keep.
    keep_flags = list(matched) if invert else [not flag for flag in matched]
    # NewPlayer must stay first and PlayerReady must end the batch, otherwise
    # the encoder rejects the stream and the client never leaves the loading
    # screen. Both modes keep them regardless of the spec.
    for index, command in enumerate(commands):
        if command.command_id not in structural:
            continue
        if not keep_flags[index]:
            print(f"[{tag}] keeping structural #{index}:{labels[index]}")
        keep_flags[index] = True
    kept = [
        command
        for command, keep in zip(commands, keep_flags)
        if keep
    ]
    dropped = [
        (index, labels[index])
        for index, keep in enumerate(keep_flags)
        if not keep
    ]
    print(
        f"[{tag}] spec={raw!r} batch={len(commands)} kept={len(kept)} "
        f"dropped={len(dropped)}"
    )
    if dropped:
        preview = ", ".join(f"#{index}:{label}" for index, label in dropped[:24])
        more = (
            "" if len(dropped) <= 24 else f" (+{len(dropped) - 24} more)"
        )
        print(f"[{tag}] removed {preview}{more}")
    return tuple(kept)


def _insert_wallet_snapshot_into_init(commands: list, wallet: tuple) -> list:
    """Place the keyed-wallet snapshot just before the legacy CurrencyChanged.

    The order matters, and it is the order the post-PlayerReady snapshot used
    before it moved here: the keyed wallet fills the pouch model first, then
    the legacy ``CurrencyChanged`` notification rebuilds the pouch UI from that
    model. Placed after the legacy command the model is still empty when the
    notification fires, so the pouch renders zeroes.
    """

    if not wallet:
        return commands
    anchor = next(
        (
            index
            for index, command in enumerate(commands)
            if command.command_id == CURRENCY_CHANGED_COMMAND
        ),
        None,
    )
    if anchor is None:
        anchor = next(
            (
                index
                for index, command in enumerate(commands)
                if command.command_id == PLAYER_READY_COMMAND
            ),
            len(commands),
        )
    return commands[:anchor] + list(wallet) + commands[anchor:]


def _apply_live_currency_wallet(commands: list, wallet) -> list:
    """Carry the persisted wallet values into the batch's CurrencyChanged.

    The NewPlayer block delivers the same fields through its own set and
    arrives with zero glyphs; the live currency state is the authoritative
    copy. ``values`` holds honor/draken/progression and ``delta`` is the Glyph
    of Power balance, so both have to come from the same source.

    ``notify`` is cleared: it is what makes the currency badge animate and
    play its gain sound during loading. The balances ride along regardless, so
    nothing on screen depends on it.
    """

    if wallet is None:
        return commands
    values = tuple(max(0, int(value)) for value in wallet.values)
    glyphs = max(0, int(wallet.delta))
    notify = _currency_snapshot_notify()
    return [
        replace(
            command,
            value=replace(
                command.value, values=values, delta=glyphs, notify=notify
            ),
        )
        if command.command_id == CURRENCY_CHANGED_COMMAND
        and isinstance(command.value, CurrencyChanged)
        else command
        for command in commands
    ]


@dataclass
class PlayerInitializationWorld:
    """Map content and combat state loaded for one initialization."""

    map_commands: Any
    exit_info: Any
    crafting_props: Any
    monster_encounter: Any
    skill_book_ids: tuple
    combat_state: Any
    event_bound_exit_guids: frozenset[bytes]


class PlayerInitializationWorldService:
    """Load the map, build the initialization batch, and deliver it."""

    @staticmethod
    def _game_currency_snapshot_commands(
            s: Session, actor_id: int):
        """Diagnostic builder for a keyed-wallet snapshot.

        Not published during map entry any more: the wallet rides in
        ``NewPlayer`` (+0x1d0). Kept for packet-trace comparisons and tests.
        """

        with s.flow_lock:
            balances = normalize_game_currency_balances(
                getattr(s, "gameplay_game_currencies", {}) or {},
                include_defaults=False,
            )
        if not balances:
            return ()
        if _switch_enabled(_CURRENCY_TRACE_ENV):
            print(
                "[Currency] wallet snapshot "
                + ", ".join(
                    f"{resource_id}={int(amount)}"
                    for resource_id, amount in balances.items()
                )
            )
        return tuple(
            ServerCommand(
                GAME_CURRENCY_CHANGED_COMMAND,
                GameCurrencyChanged(str(resource_id), max(0, int(amount))),
                actor_id,
            )
            for resource_id, amount in balances.items()
        )

    @staticmethod
    def _live_currency_wallet(s: Session) -> CurrencyChanged | None:
        """The persisted legacy wallet: andermant, gold, three values, glyphs.

        ``CurrencyChanged.delta`` is not a change amount -- the client reads it
        as the Glyph of Power balance (see ``CurrencyChanged.glyph_of_power``),
        so a resync has to carry it verbatim or the glyph counter drops to 0.
        """

        with s.flow_lock:
            currency = getattr(s, "gameplay_currency_state", None)
        if not isinstance(currency, CurrencyChanged):
            return None
        if len(currency.values) != 3:
            return None
        return currency

    @staticmethod
    def _legacy_currency_snapshot_command(
            s: Session, actor_id: int,
            *,
            notify: bool | None = None) -> ServerCommand | None:
        """Replay the fixed R225 wallet fields.

        ``notify`` is on by default: the client rebuilds the pouches from the
        wallet already carried in NewPlayer when it receives the notified
        form. This command has never been the source of the gain sound -- the
        keyed GameCurrencyChanged commands were -- and those are no longer
        sent on map entry.
        """

        currency = PlayerInitializationWorldService._live_currency_wallet(s)
        if currency is None:
            return None
        if notify is None:
            notify = _currency_snapshot_notify()
        else:
            notify = bool(notify) and _currency_snapshot_notify()
        snapshot = CurrencyChanged(
            max(0, int(currency.currency_type)),
            max(0, int(currency.amount)),
            tuple(max(0, int(value)) for value in currency.values),
            max(0, int(currency.delta)),
            notify,
        )
        return ServerCommand(CURRENCY_CHANGED_COMMAND, snapshot, actor_id)

    def _send_town_rest_vitals(
            self, s: Session, state: PlayerInitializationState) -> None:
        """Publish town-rested health after the client finishes map setup.

        The initialization snapshot updates the server inventory and combat
        state, but the returning client can keep its old HUD health through a
        map handoff. ActorStatsUpdate is the live vital update the HUD consumes.
        """

        try:
            ruleset = self.static_database.gameplay_map_ruleset(
                state.gameplay_map
            )
        except (AttributeError, KeyError, OSError, ValueError):
            ruleset = (
                5
                if state.gameplay_map in {"a0200_kingscity", "b1200_hub"}
                else 1
            )
        if (
            int(ruleset) != 5
            and str(state.gameplay_map) not in LEGACY_HUB_MAPS
        ):
            return

        persisted_inventory = getattr(state.persisted_state, "inventory", None)
        previous_health = max(
            0,
            int(round(getattr(
                persisted_inventory, "health_points", state.maximum_health
            ))),
        )
        actor_id = (
            int(state.local_actor_id)
        )
        maximum_health = max(1, int(state.maximum_health))
        maximum_resource = max(1, int(state.maximum_resource))
        with s.flow_lock:
            combat = s.gameplay_combat_state
            inventory = s.gameplay_inventory or state.inventory
        if combat is not None:
            with combat.lock:
                # The initialization snapshot has just recalculated these
                # maxima from the current equipment and effects. A combat
                # pool carried across a map handoff can still have the old
                # maximum, so town rest must replace both halves of each pool.
                health_pool = combat.player_health.setdefault(
                    actor_id, [maximum_health, maximum_health]
                )
                health_pool[0] = maximum_health
                health_pool[1] = maximum_health
                if int(combat.player_actor_id) == actor_id:
                    combat.player_current_health = maximum_health
                    combat.player_maximum_health = maximum_health
                resource_pool = combat.player_resource.setdefault(
                    actor_id,
                    [float(maximum_resource), float(maximum_resource)],
                )
                resource_pool[0] = float(maximum_resource)
                resource_pool[1] = float(maximum_resource)
        with s.flow_lock:
            if inventory is not None:
                inventory.health_points = float(maximum_health)
                inventory.secondary_resource = float(maximum_resource)
        s.send_reliable_ordered(
            encode_actor_stats_update_batch(
                ActorStatsUpdate(
                    maximum_health,
                    float(maximum_resource),
                ),
                actor_id=actor_id,
            ),
            track=True,
            label="town-rest-vitals",
        )
        # R225's HUD updates its current/max pair from Hit. ActorStatsUpdate
        # alone leaves the old map's current health visible after a transfer.
        update_tick = max(
            int(s.gameplay_chase_server_tick),
            int(s.gameplay_last_heal_server_tick) + 1,
        ) & 0xFFFFFFFF
        with s.flow_lock:
            s.gameplay_last_heal_server_tick = update_tick
        CharacterService._send_player_heal_transition(
            s,
            current_health=maximum_health,
            maximum_health=maximum_health,
            # The persisted current can already be the maximum, so the rest
            # restores nothing. Report that honestly and keep the packet only
            # because the HUD reads the pair from it; inflating the amount to
            # one made the client flash as if a point of damage landed.
            recovered=max(0, maximum_health - min(
                maximum_health, previous_health
            )),
            server_tick=update_tick,
            label="town-rest-health",
            show_combat_text=False,
            publish_when_unchanged=True,
        )

    def _load_initialization_world(
            self, s: Session,
            state: PlayerInitializationState) -> PlayerInitializationWorld:
        """Load map content, join or create the shared encounter state."""

        character = state.character
        gameplay_map = state.gameplay_map
        map_access = state.map_access
        # PropInfo is keyed to the concrete player actor for this map session,
        # even on hub maps that do not create a combat encounter.
        CharacterService._session_remote_actor_id(self, s)
        # Before anything reads the quest log (reveal flags, spawns, the
        # client's QuestLogInfo): event quests out of season are set aside.
        try:
            CharacterService._quest_reset_out_of_season(self, s)
        except Exception as exc:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] parking out-of-season quests "
                f"failed: {type(exc).__name__}: {exc}"
            )
        active_event_flags = frozenset({
            *CharacterService._event_catalog(
                self
            ).active_event_flags(),
            *map_access.event_set_flags,
        })
        try:
            active_event_flags |= frozenset(
                CharacterService._quest_reveal_flags(self, s, gameplay_map)
            )
        except Exception:
            pass
        active_event_flags = CharacterService._quest_filter_character_portal_flags(
            self, s, active_event_flags, map_id=gameplay_map,
        )
        secret_portal_flag = dragan_secret_portal_target_flag(
            gameplay_map,
            CharacterService._gameplay_instance_key(s),
        )
        if secret_portal_flag:
            active_event_flags |= frozenset({secret_portal_flag})
        item_spawn_points = load_local_item_spawn_points(
            self.static_database_path,
            gameplay_map,
            active_event_flags=active_event_flags,
        )
        map_item_drops = build_map_item_spawnpoint_drops(
            self.static_database_path, item_spawn_points,
        )
        map_commands, exit_info = load_local_map_initialization(
            self.static_database_path,
            gameplay_map,
            active_event_flags=active_event_flags,
            # Register every map NPC before a map-local EventUpdate can
            # activate its scene set. The client owns event visibility; if a
            # gated NPC is first announced after that update, the client has
            # already reserved the row's actor id and rejects our NewNPC.
            include_inactive_event_sets=True,
            selected_map_difficulty=map_access.map_difficulty,
            selected_map_access_id=map_access.request_map_id,
        )
        event_bound_exit_guids = frozenset(
            bytes(definition.instance_guid)
            for definition in load_local_map_exits(
                self.static_database_path,
                gameplay_map,
                include_inactive_event_sets=True,
            )
            if int(getattr(definition, "event_set_row", -1)) >= 0
        )
        # Quest state is restored by this phase. Rebuild the authoritative
        # exits from the same reveal flags as the scene snapshot, rather than
        # retaining the earlier snapshot built before quest restoration.
        revealed_exits = tuple(
            definition
            for definition in load_local_map_exits(
                self.static_database_path, gameplay_map,
                active_event_flags=active_event_flags,
            )
            if definition.active and definition.destination_map_id
        )
        with s.flow_lock:
            s.gameplay_map_exits = tuple(filter_parallel_world_exits_for_access(
                self.static_database_path, gameplay_map, revealed_exits,
                selected_map_access_id=map_access.request_map_id,
                selected_map_difficulty=map_access.map_difficulty,
            ))
        native_exit_commands = tuple(
            command for command in map_commands
            if command.command_id == VARIATION_INFO_COMMAND
        )
        if native_exit_commands:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] explicit native exit creation on "
                f"{gameplay_map}: access={map_access.request_map_id!r}, "
                f"entities={sum(len(c.value.entries) for c in native_exit_commands)}"
            )
        boss_player_count = CharacterService._boss_encounter_player_count(
            self, s,
        )
        monster_encounter = load_local_monster_encounter(
            self.static_database_path,
            gameplay_map,
            monster_level=map_access.monster_level,
            scaling_difficulty=map_access.monster_scaling_difficulty,
            player_position=state.spawn_position,
            active_event_flags=active_event_flags,
            boss_player_count=boss_player_count,
        )
        if monster_encounter is None:
            # Some maps spawn every monster from a map-local event (arena
            # waves, boss phases). They still need a combat world to spawn
            # into once the event fires.
            monster_encounter = (
                CharacterService._map_event_encounter_fallback(
                    self.static_database_path, gameplay_map,
                    scaling_difficulty=map_access.monster_scaling_difficulty,
                    boss_player_count=boss_player_count,
                )
            )
        if monster_encounter is None and CharacterService._entering_battleground(
            self, s, gameplay_map
        ):
            # A battleground spawns no monsters, and "no monsters" otherwise
            # means "no combat state", which leaves the players unregistered
            # and every cast rejected. The arena needs the combat world even
            # though nothing in it is a monster.
            monster_encounter = load_local_player_only_encounter(
                self.static_database_path, gameplay_map
            )
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] {gameplay_map} is a battleground "
                "with no monster population; using a player-only combat "
                "encounter"
            )
        if monster_encounter is None and bool(
            getattr(character, "admin_privileges", False)
        ):
            # Hubs normally have no combat world, so the client rejects
            # skill casts there. Give GM characters an empty player-only
            # combat state while keeping city monster spawns disabled.
            try:
                ruleset = self.static_database.gameplay_map_ruleset(gameplay_map)
            except (AttributeError, KeyError, OSError, ValueError):
                ruleset = 5 if gameplay_map in {"a0200_kingscity", "b1200_hub"} else 1
            if int(ruleset) == 5:
                monster_encounter = load_local_player_only_encounter(
                    self.static_database_path, gameplay_map
                )
        skill_book_ids = tuple(
            self.static_database.player_skill_manager_indices(
                character.class_id
            )
        )
        combat_state = None
        if monster_encounter is not None:
            server_player_actor_id = (
                CharacterService._session_remote_actor_id(self, s)
            )
            match_registry = getattr(self, "_pvp_matchmaking", None)
            match = (
                match_registry.match_for_character(
                    int(character.character_id)
                )
                if match_registry is not None
                and CharacterService._entering_battleground(
                    self, s, gameplay_map
                )
                else None
            )

            if match is not None:
                # Match entrants may both be inside world initialization at
                # once, so neither is discoverable through the ready-peer
                # presence list yet. Publish one combat state on the roster
                # under its lock and have both sessions register in that state.
                with match.lock:
                    combat_state = match.gameplay_combat_state
                if combat_state is None:
                    candidate = LocalCombatState(
                        monster_encounter,
                        player_actor_id=server_player_actor_id,
                        player_health=state.maximum_health,
                        player_current_health=max(
                            1, int(round(state.inventory.health_points))
                        ),
                        player_health_regeneration_fraction=(
                            state.health_regeneration_fraction
                        ),
                        player_health_regeneration_absolute=(
                            state.health_regeneration_absolute
                        ),
                        player_health_regeneration_interval=(
                            state.health_regeneration_interval
                        ),
                        player_maximum_resource=state.maximum_resource,
                        player_current_resource=float(
                            state.inventory.secondary_resource
                        ),
                        player_resource_regeneration_fraction=(
                            state.resource_regeneration_fraction
                        ),
                        player_resource_regeneration_absolute=(
                            state.resource_regeneration_absolute
                        ),
                        player_resource_regeneration_interval=(
                            state.resource_regeneration_interval
                        ),
                        player_resource_regeneration_delay=(
                            state.resource_regeneration_delay
                        ),
                        initially_active=False,
                    )
                    with match.lock:
                        if match.gameplay_combat_state is None:
                            match.gameplay_combat_state = candidate
                        combat_state = match.gameplay_combat_state

            def shared_combat_state():
                return next(
                    (
                        peer.gameplay_combat_state
                        for peer in self._active_gameplay_sessions(
                            map_id=gameplay_map,
                            excluding=s,
                            instance_of=s,
                        )
                        if (
                            peer.gameplay_combat_state is not None
                            and peer.gameplay_monster_encounter is not None
                        )
                    ),
                    None,
                )

            if combat_state is None:
                with self.gameplay_world_lock:
                    combat_state = shared_combat_state()
            if combat_state is None:
                candidate = LocalCombatState(
                    monster_encounter,
                    player_actor_id=server_player_actor_id,
                    player_health=state.maximum_health,
                    player_current_health=max(
                        1, int(round(state.inventory.health_points))
                    ),
                    player_health_regeneration_fraction=(
                        state.health_regeneration_fraction
                    ),
                    player_health_regeneration_absolute=(
                        state.health_regeneration_absolute
                    ),
                    player_health_regeneration_interval=(
                        state.health_regeneration_interval
                    ),
                    player_maximum_resource=state.maximum_resource,
                    player_current_resource=float(
                        state.inventory.secondary_resource
                    ),
                    player_resource_regeneration_fraction=(
                        state.resource_regeneration_fraction
                    ),
                    player_resource_regeneration_absolute=(
                        state.resource_regeneration_absolute
                    ),
                    player_resource_regeneration_interval=(
                        state.resource_regeneration_interval
                    ),
                    player_resource_regeneration_delay=(
                        state.resource_regeneration_delay
                    ),
                    initially_active=False,
                )
                # Construction performs database/cache work outside the world
                # registry lock. A second entrant may have published a shared
                # state meanwhile, so select it under one short recheck.
                with self.gameplay_world_lock:
                    combat_state = shared_combat_state() or candidate
            monster_encounter = combat_state.encounter
            with combat_state.lock:
                combat_state.register_player(
                    server_player_actor_id,
                    state.maximum_health,
                    current_health=max(
                        1, int(round(state.inventory.health_points))
                    ),
                    regeneration_fraction=(
                        state.health_regeneration_fraction
                    ),
                    regeneration_absolute=(
                        state.health_regeneration_absolute
                    ),
                    regeneration_interval=(
                        state.health_regeneration_interval
                    ),
                    maximum_resource=state.maximum_resource,
                    current_resource=float(
                        state.inventory.secondary_resource
                    ),
                    resource_regeneration_fraction=(
                        state.resource_regeneration_fraction
                    ),
                    resource_regeneration_absolute=(
                        state.resource_regeneration_absolute
                    ),
                    resource_regeneration_interval=(
                        state.resource_regeneration_interval
                    ),
                    resource_regeneration_delay=(
                        state.resource_regeneration_delay
                    ),
                )
        with self.gameplay_world_lock:
            peers_present = bool(self._active_gameplay_sessions(
                map_id=gameplay_map, excluding=s, instance_of=s,
            ))
        map_event_runtime = CharacterService._attach_map_event_runtime(
            self, s,
            map_id=gameplay_map,
            initial_flags=active_event_flags,
            monster_level=map_access.monster_level,
            scaling_difficulty=map_access.monster_scaling_difficulty,
            boss_player_count=(
                monster_encounter.boss_player_count
                if monster_encounter is not None else boss_player_count
            ),
            # Match entrants initialize concurrently, before either is a
            # presence-ready peer. Their instance key is the match's own
            # (pvp-match-<id>), so they always join one runtime -- like the
            # match's shared combat state -- instead of each starting one.
            fresh_instance=not peers_present and not (
                CharacterService._entering_battleground(self, s, gameplay_map)
            ),
        )
        CharacterService._quest_prepare_map(self, s)
        crafting_props = CharacterService._map_event_prop_info(s)
        if crafting_props is None:
            crafting_props = load_local_crafting_props(
                self.static_database_path,
                gameplay_map,
            )
        if map_event_runtime is not None and map_event_runtime.running:
            # A late joiner sees the exits, props and NPCs the instance's
            # events already revealed.
            with map_event_runtime.lock:
                runtime_flags = map_event_runtime.active_flags()
            try:
                reveal_flags = frozenset(
                    CharacterService._quest_reveal_flags(self, s, gameplay_map)
                )
            except Exception:
                reveal_flags = frozenset()
            viewer_map_flags = CharacterService._quest_filter_character_portal_flags(
                self,
                s,
                active_event_flags | runtime_flags | reveal_flags,
                map_id=gameplay_map,
            )
            map_commands, exit_info = load_local_map_initialization(
                self.static_database_path,
                gameplay_map,
                active_event_flags=viewer_map_flags,
                include_inactive_event_sets=True,
                selected_map_difficulty=map_access.map_difficulty,
                selected_map_access_id=map_access.request_map_id,
            )
            event_bound_exit_guids = frozenset(
                bytes(definition.instance_guid)
                for definition in load_local_map_exits(
                    self.static_database_path,
                    gameplay_map,
                    include_inactive_event_sets=True,
                )
                if int(getattr(definition, "event_set_row", -1)) >= 0
            )
            late_join_exits = tuple(
                definition
                for definition in load_local_map_exits(
                    self.static_database_path,
                    gameplay_map,
                    active_event_flags=viewer_map_flags,
                )
                if definition.active and definition.destination_map_id
            )
            late_join_exits = map_event_runtime.select_circus_boss_exits(
                late_join_exits,
            )
            authorized_late_join_exits = tuple(
                definition
                for definition in filter_parallel_world_exits_for_access(
                    self.static_database_path,
                    gameplay_map,
                    late_join_exits,
                    selected_map_access_id=map_access.request_map_id,
                )
            )
            with s.flow_lock:
                s.gameplay_map_exits = authorized_late_join_exits
        with s.flow_lock:
            old_chase_timer = s.gameplay_chase_timer
            old_projectile_timers = tuple(
                s.gameplay_projectile_timers.values()
            )
            # Track which event NPCs were sent in this map's initialization.
            try:
                from dso_server.protocol.player_init_protocol import (
                    NEW_NPC_COMMAND as _INIT_NEW_NPC,
                )
                s.gameplay_announced_npc_actor_ids = {
                    int(command.value.actor_id)
                    for command in map_commands
                    if getattr(command, "command_id", None) == _INIT_NEW_NPC
                }
            except Exception:
                s.gameplay_announced_npc_actor_ids = set()
            s.gameplay_projectile_timers.clear()
            s.gameplay_runtime_status_effects.clear()
            s.gameplay_victim_status_effect_instances.clear()
            s.gameplay_effect_cast_applications = {}
            s.gameplay_chase_generation += 1
            s.gameplay_chase_timer = None
            s.gameplay_chase_last_at = None
            s.gameplay_chase_server_tick = server_clock_tick()
            s.gameplay_monster_encounter = monster_encounter
            s.gameplay_combat_state = combat_state
            # A session can survive map transfers. Never validate the first
            # move on a new map against its previous map's coordinates.
            s.gameplay_last_move = None
            s.gameplay_move_budget = 0.0
            s.gameplay_movement_allowance = None
            s.gameplay_move_correction_at = 0.0
            s.gameplay_skill_book_ids = frozenset(skill_book_ids)
            s.gameplay_vicinity_announced = False
            s.gameplay_announced_monster_actor_ids.clear()
            s.gameplay_requested_actor_ids.clear()
            s.gameplay_monsters_spawned = False
            s.gameplay_spawned_monster_actor_ids.clear()
            s.gameplay_new_monster_sent_actor_ids.clear()
            s.gameplay_delivered_monster_positions.clear()
            s.gameplay_no_target_cast_streak = 0
            s.gameplay_last_monster_resync_at = 0.0
            s.gameplay_summon_actor_ids.clear()
            s.gameplay_location_effect_ids.clear()
            s.gameplay_remote_visual_status_effects.clear()
        if old_chase_timer is not None:
            old_chase_timer.cancel()
        for projectile_timer in old_projectile_timers:
            projectile_timer.cancel()
        if map_item_drops:
            with s.flow_lock:
                entry_generation = int(s.gameplay_chase_generation)
                entry_is_current = (
                    str(s.gameplay_map or "") == str(gameplay_map)
                    and s.gameplay_monster_encounter is monster_encounter
                )
                session_next_item_id = int(s.gameplay_next_item_id)
                world_instance_key = CharacterService._gameplay_instance_key(s)
            if entry_is_current:
                with self.gameplay_world_lock:
                    first_item_id = max(
                        session_next_item_id,
                        int(self.gameplay_world_next_item_ids.get(
                            world_instance_key, RUNTIME_ITEM_ID_BASE,
                        )),
                    )
                    next_item_id = first_item_id + len(map_item_drops)
                    self.gameplay_world_next_item_ids[
                        world_instance_key
                    ] = next_item_id
                    self.gameplay_world_next_item_ids[str(gameplay_map)] = max(
                        int(self.gameplay_world_next_item_ids.get(
                            str(gameplay_map), RUNTIME_ITEM_ID_BASE,
                        )),
                        next_item_id,
                    )
                for offset, drop in enumerate(map_item_drops):
                    drop.item.item_id = first_item_id + offset
                    drop.item.field_18 = drop.item.item_id & 0xFFFF
                with s.flow_lock:
                    if (
                        int(s.gameplay_chase_generation) == entry_generation
                        and str(s.gameplay_map or "") == str(gameplay_map)
                        and s.gameplay_monster_encounter is monster_encounter
                    ):
                        s.gameplay_world_loot.update({
                            int(drop.item.item_id): drop
                            for drop in map_item_drops
                        })
                        s.gameplay_next_item_id = max(
                            int(s.gameplay_next_item_id), next_item_id,
                        )
        if map_event_runtime is not None and combat_state is not None:
            # Trigger volumes can fire while this first initialization is
            # constructing the combat state. If an event is already running,
            # materialize its gated actors now; the normal post-PlayerReady
            # pass below announces them after the initialization stream.
            with map_event_runtime.lock:
                running_event_sets = frozenset(
                    map_event_runtime.enabled_event_sets
                )
            CharacterService._spawn_event_monsters(
                self, map_event_runtime, (s,), running_event_sets
            )
        return PlayerInitializationWorld(
            map_commands=map_commands,
            exit_info=exit_info,
            crafting_props=crafting_props,
            monster_encounter=monster_encounter,
            skill_book_ids=skill_book_ids,
            combat_state=combat_state,
            event_bound_exit_guids=event_bound_exit_guids,
        )

    def _build_initialization_commands(
            self, s: Session, state: PlayerInitializationState,
            world: PlayerInitializationWorld,
            phases: dict | None = None) -> tuple:
        """Construct the client-supported command list and pin QuickSlots.

        ``phases`` receives one timing per catalog load and decoration step.
        The whole phase is the largest single cost of a hub entry (1335 ms of
        2564 ms) while a dungeon entry spends 105 ms here, so the difference
        has to be attributed per step instead of guessed from the map type.
        """

        def phase(label: str, call):
            return CharacterService._timed_phase(phases, label, call)

        character = state.character
        persisted_state = state.persisted_state
        actor_id = state.local_actor_id
        map_access = state.map_access
        now = datetime.now(timezone.utc)
        claims = (
            dict(persisted_state.timed_offer_purchases)
            if persisted_state is not None
            else {}
        )
        daily_day = pending_daily_login_day(claims, today=now.date())
        class_name = CLASS_NAMES[int(character.class_id)].lower()
        # Attire orders wait for the native receipt. Restore that receipt
        # if the buying character disconnects before accepting it.
        pending_attire_notices = []
        for key, owner_id in claims.items():
            if owner_id != character.character_id:
                continue
            pending = parse_ocp_booking_pending_key(key)
            if pending is None:
                continue
            guid, offer_id = pending
            attire = MOON_ATTIRE_BY_PRODUCT.get(offer_id)
            if attire is not None and attire.item_for_class(class_name) is not None:
                reward = resolve_ocp_booking_reward(
                    offer_id, "external", class_id=character.class_id,
                )
                pending_attire_notices.append(
                    CharacterService._ocp_booking_notification(guid, reward)
                )
            elif offer_id in ANNIVERSARY_OCP_PRODUCT_KEYS:
                reward = resolve_ocp_booking_reward(
                    offer_id,
                    "external",
                    class_id=character.class_id,
                    static_database_path=self.static_database_path,
                )
                pending_attire_notices.append(
                    CharacterService._ocp_booking_notification(guid, reward)
                )
        notifications = tuple(pending_attire_notices)
        if DAILY_LOGIN_REWARDS_ENABLED and daily_day is not None:
            notifications += (
                make_notification_entry(
                    DAILY_LOGIN_NOTIFICATION_KIND,
                    daily_login_notification_guid(character.character_id, now.date()),
                    (
                        0x0DB05EC2,
                        server_time() & 0xFFFFFFFF,
                        server_time() & 0xFFFFFFFF,
                    ),
                    {
                        "reward": daily_login_reward_group(
                            class_name, daily_day
                        ),
                        "dailyLoginCount": daily_day,
                        "rewardIndex": daily_day - 1,
                        "premiumReward": premium_daily_login_reward_group(
                            class_name, daily_day
                        ),
                    },
                ),
            )
        # Announce the active events.json entries once per login session.
        # They ride in the same NotificationCommand as the daily login popup;
        # see docs/EVENT_NOTIFICATIONS.md for the client contract.
        notifications += (
            CharacterService._event_notification_entries_for_session(
                self, s, character, now=now
            )
        )
        activity_days = []
        for key, sequence in sorted(claims.items()):
            if not key.startswith("activity-signin:"):
                continue
            try:
                calendar_date = datetime.strptime(
                    key.removeprefix("activity-signin:"), "%Y-%m-%d"
                ).date()
            except ValueError:
                continue
            activity_days.append(
                ActivitySigninDay(
                    (
                        calendar_date.year * 10000
                        + calendar_date.month * 100
                        + calendar_date.day,
                        0,
                        0xFFFFFFFF,
                        int(sequence),
                    )
                )
            )
        (
            event_update,
            event_progress_info,
            event_participation_info,
        ) = CharacterService._event_initialization_state(
            self,
            s,
            character,
            map_id=state.gameplay_map,
            map_access_group_id=state.map_access.access_group_id,
        )
        route_quick_slots = getattr(character, "route_quick_slots", None)
        route_map_handoff = bool(
            getattr(character, "route_map_handoff", False)
        )
        with s.flow_lock:
            s.gameplay_route_map_handoff = route_map_handoff
        if isinstance(s.gameplay_quick_slots, QuickSlotsInfo):
            quick_slots_info = copy.deepcopy(s.gameplay_quick_slots)
        elif isinstance(route_quick_slots, QuickSlotsInfo):
            quick_slots_info = copy.deepcopy(route_quick_slots)
        elif persisted_state is not None:
            quick_slots_info = copy.deepcopy(persisted_state.quick_slots)
        else:
            quick_slots_info = None
        if isinstance(quick_slots_info, QuickSlotsInfo):
            # Sanitize by ActionSlot index: entry 10 is the dedicated R225
            # MountSlot, while a mount in any other entry is invalid. The
            # initial batch carries the skill slots; an empty client echo is
            # corrected immediately by the QuickSlots command handler.
            empty_slot = QuickSlotInfo(0xFFFFFFFF, None)
            sanitized_bars = []
            discarded_unsupported_icons = []
            accepted_mounts = []
            for bar_index, quickbar in enumerate(quick_slots_info.quickbars):
                slots = list(quickbar)
                for index, slot in enumerate(slots):
                    if not release225_quickbar_slot_allowed(
                        self.static_database_path, slot, slot_index=index
                    ):
                        if slot.kind != 0xFFFFFFFF:
                            discarded_unsupported_icons.append(
                                (bar_index, index, str(slot.resource_id or ""))
                            )
                        slots[index] = empty_slot
                    elif (
                        index == 10
                        and slot.kind == 2
                        and slot.resource_id
                    ):
                        accepted_mounts.append(
                            (bar_index, str(slot.resource_id))
                        )
                sanitized_bars.append(tuple(slots))
            quick_slots_info = QuickSlotsInfo(tuple(sanitized_bars))
            with s.flow_lock:
                s.gameplay_quick_slots = quick_slots_info
            if discarded_unsupported_icons:
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] removed unsupported R225 "
                    "quickbar entries at "
                    + ", ".join(
                        f"bar {bar}:slot {slot}={resource_id}"
                        for bar, slot, resource_id
                        in discarded_unsupported_icons
                    )
                )
            if accepted_mounts:
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] restoring R225 MountSlot "
                    "entry 10: "
                    + ", ".join(
                        f"bar {bar}={resource_id}"
                        for bar, resource_id in accepted_mounts
                    )
                )
        saved_quickbar_skill_slots = getattr(
            character, "quickbar_skill_slots", None
        )
        if (
            isinstance(quick_slots_info, QuickSlotsInfo) and quick_slots_info.quickbars
        ):
            # R225 carries 10 action-slot skills (LMB, RMB, Tab, 1..7). Keep
            # them aligned with QuickSlotsInfo so its older snapshot cannot
            # overwrite recent bar edits during the map handoff.
            active_bar = quick_slots_info.quickbars[0]
            saved_quickbar_skill_slots = tuple(
                slot.resource_id
                if slot.kind == 0 and slot.resource_id else None
                for slot in active_bar[:10]
            )
        # Each catalog below is a separate SQLite read against the static
        # database, and the quest decoration walks every NPCInfo of the map.
        # Time them apart: on the hub they are the whole cost of the phase.
        map_commands = phase(
            "decorate",
            lambda: CharacterService._quest_decorate_map_commands(
                self, s, world.map_commands,
            ),
        )
        quest_log = phase(
            "questlog", lambda: CharacterService._quest_log_info(self, s),
        )
        chapter_progress = phase(
            "chapter",
            lambda: CharacterService._quest_chapter_progress(self, s),
        )
        timed_challenges = phase(
            "challenge",
            lambda: CharacterService._daily_challenge_initialization_info(
                self, s
            ),
        )
        item_customizations = phase(
            "skins",
            lambda: load_skin_unlock_customizations(
                self.static_database_path,
                class_name=class_name,
            ),
        )
        if DAILY_LOGIN_REWARDS_ENABLED:
            special_offer = phase(
                "offers",
                lambda: daily_login_offers(
                    self.static_database_path,
                    class_name,
                    storage_upgrade=state.inventory.storage_upgrade,
                    bank_storage_upgrade=state.inventory.bank_storage_upgrade,
                ),
            )
        else:
            special_offer = phase(
                "offers",
                lambda: storage_extension_offers(
                    self.static_database_path,
                    state.inventory.storage_upgrade,
                    state.inventory.bank_storage_upgrade,
                ),
            )
        skill_book = phase(
            "skillbook",
            lambda: (
                None if route_map_handoff else
                skill_book_snapshot(
                    self.static_database_path,
                    character.class_id,
                    character.level,
                )
            ),
        )
        quickbar_slots = phase(
            "quickbar",
            lambda: self.static_database.quickbar_skill_slots(
                character.class_id,
                character.level,
                saved_quickbar_skill_slots,
            ),
        )
        allowed_sticker_ids = phase(
            "stickers",
            lambda: tuple(
                resource_id
                for resource_id in s.gameplay_stickerbook_entries
                if release225_quickbar_sticker_allowed(
                    self.static_database_path, resource_id
                )
            ),
        )
        allowed_mount_ids = phase(
            "mounts",
            lambda: release225_mount_quickbar_resources(
                self.static_database_path,
                tuple(s.gameplay_stickerbook_entries),
            ),
        )
        achievements = phase(
            "achievements",
            lambda: CharacterService._achievement_init_info(self, s),
        )
        commands = list(phase(
            "assemble",
            lambda: build_local_player_init_commands(
                state.new_player,
                state.inventory,
                map_commands,
                exit_info=world.exit_info,
                event_bound_exit_guids=world.event_bound_exit_guids,
                actor_id=actor_id,
                player_level=max(1, int(character.level)),
                quest_log=quest_log,
                chapter_progress=chapter_progress,
                timed_challenges=timed_challenges,
                item_customizations=item_customizations,
                special_offer=special_offer,
                skill_book_ids=world.skill_book_ids,
                skill_book=skill_book,
                include_skill_book_info=False,
                quickbar_skill_slots=quickbar_slots,
                quick_slots_info=quick_slots_info,
                active_mount_resource_id=(
                    state.mount_ride.definition.stickerbook_resource_id
                    if state.mount_ride is not None else None
                ),
                allowed_quickbar_sticker_ids=allowed_sticker_ids,
                allowed_mount_slot_ids=allowed_mount_ids,
                static_database_path=self.static_database_path,
                stickerbook_entries=tuple(
                    s.gameplay_stickerbook_entries[key]
                    for key in sorted(s.gameplay_stickerbook_entries)
                ),
                recipe_book=RecipeBookInfo(tuple(
                    RecipeBookEntry(resource_id, resource_id)
                    for resource_id in s.gameplay_recipe_book_resources
                )),
                # Replay earned progress and the original completion stamps.
                achievements=achievements,
                persistent_status_effects=(
                    tuple(
                        s.gameplay_persistent_status_effects[key]
                        for key in sorted(
                            s.gameplay_persistent_status_effects
                        )
                    )
                    + tuple(
                        s.gameplay_item_set_effects[key]
                        for key in sorted(s.gameplay_item_set_effects)
                    )
                    + tuple(
                        s.gameplay_socket_effects[key]
                        for key in sorted(s.gameplay_socket_effects)
                    )
                ),
                talent_categories=state.talent_categories,
                talent_category_points=state.talent_category_points,
                unlocked_skill_presets=0,
                prop_info=world.crafting_props,
                notifications=notifications,
                activity_signin_calendar=ActivitySigninCalendar(
                    tuple(activity_days[-32:])
                ),
                membership_update=membership_update_from_expiry(
                    state.membership_expires_at,
                    membership_type=state.membership_type,
                    active=state.membership_active,
                ),
                event_update=event_update,
                event_progress_info=event_progress_info,
                event_participation_info=event_participation_info,
            ),
        ))
        # Restore obstacle collision before PlayerReady, alongside the quest
        # EventUpdate. Scene visibility alone does not open physical gates.
        obstacles = phase(
            "obstacles",
            lambda: CharacterService._quest_obstacle_update(
                self, s, state.gameplay_map,
            ),
        )
        from dso_server.gameplay.map_difficulty_state import (
            secret_lair_obstacle_id,
            secret_lair_obstacle_state,
        )
        obstacle_id = secret_lair_obstacle_id(map_access)
        obstacle_state = secret_lair_obstacle_state(map_access)
        if obstacle_id is not None and obstacle_state is not None:
            # Every elemental lair authors one hidden barrier between its
            # entry section and the deeper rooms. Its scene EventSet is
            # driven by the PW entry flags, but clients that had the barrier
            # open from a previous run keep the stale collision state until
            # the server reasserts it. PW routes open it (2); event/scaling
            # routes must keep it closed (0).
            obstacles = ObstacleUpdate((
                *(
                    entry for entry in obstacles.obstacles
                    if entry.obstacle_id != obstacle_id
                ),
                ObstacleState(obstacle_id, obstacle_state),
            ))
        if obstacles.obstacles:
            commands = [
                ServerCommand(OBSTACLE_UPDATE_COMMAND, obstacles, actor_id)
                if command.command_id == OBSTACLE_UPDATE_COMMAND else command
                for command in commands
            ]
        with s.flow_lock:
            spender_state = s.gameplay_daily_challenges
            spender_progress = int(
                getattr(spender_state, "spender_progress", 0)
            )
        if spender_progress:
            timed_index = next(
                (index for index, command in enumerate(commands)
                 if command.command_id == TIMED_CHALLENGES_INFO_COMMAND),
                None,
            )
            if timed_index is not None:
                commands.insert(timed_index + 1, ServerCommand(
                    UPDATE_PROGRESS_TIER_SPENDER_CHALLENGES_COMMAND,
                    UpdateProgressTierSpenderChallenges(spender_progress),
                    0,
                ))
        # The generic initialization builder defaults to one bar. Restore the
        # character's purchased unlock count whenever they enter a map.
        saved_quickbar_info = getattr(
            s, "gameplay_quickbar_info", QuickbarInfo(1, 0)
        )
        commands = [
            replace(command, value=saved_quickbar_info)
            if command.command_id == QUICKBAR_INFO_COMMAND else command
            for command in commands
        ]
        quick_slots_snapshot = next(
            (
                command.value
                for command in commands
                if command.command_id == QUICK_SLOTS_INFO_COMMAND
            ),
            None,
        )
        if not isinstance(quick_slots_snapshot, QuickSlotsInfo):
            raise ValueError(
                "local initialization did not construct QuickSlotsInfo"
            )
        with s.flow_lock:
            s.gameplay_quick_slots = copy.deepcopy(quick_slots_snapshot)
            s.gameplay_quick_slots_init_echo_until = (
                time.monotonic() + 15.0
            )
            s.gameplay_quick_slots_init_echo_pending_bars = set(
                range(len(quick_slots_snapshot.quickbars))
            )
            s.gameplay_quick_slots_init_echo_correction_sent = False
        # In R225, QuickSlotsInfo is sent in the initial packet so the client
        # displays the skillbar and mount immediately without delay.
        #
        # The NewPlayer block carries the wallet through a different field set
        # and arrives with zero glyphs, so take the fixed values and the Glyph
        # of Power balance from the live currency state instead.
        live_wallet = self._live_currency_wallet(s)
        commands = _apply_live_currency_wallet(commands, live_wallet)
        if _switch_enabled(_CURRENCY_TRACE_ENV):
            if live_wallet is None:
                print("[Currency] live wallet unavailable: batch keeps its own")
            else:
                print(
                    "[Currency] live wallet applied "
                    f"andermant={int(live_wallet.currency_type)} "
                    f"gold={int(live_wallet.amount)} "
                    f"honor={int(live_wallet.values[0])} "
                    f"progression={int(live_wallet.values[1])} "
                    f"draken={int(live_wallet.values[2])} "
                    f"glyphs={int(live_wallet.delta)} "
                    f"notify={_currency_snapshot_notify()}"
                )
        # The keyed wallet is part of NewPlayer (+0x1d0, string -> uint64).
        # No GameCurrencyChanged is published on entry: every one of those
        # commands makes the client play its "currency gained" feedback, so
        # the pouch is filled from the bootstrap packet instead.
        return local_client_player_init_commands(
            _filter_initialization_commands(tuple(commands))
        )

    def _send_initialization_commands(
            self, s: Session, commands: tuple) -> bytes:
        """Encode and split the typed 0x85 initialization batch."""

        # Register map NPC actors in their own reliable-ordered frame before
        # the 0x85 batch creates them. Runtime and quest NPC spawns use this
        # same 0x84 -> NewNPC ordering; embedding ActorsEnterVicinity inside
        # player initialization can leave scene NPCs visible but unselectable.
        npc_actor_ids = tuple(
            int(command.value.actor_id)
            for command in commands
            if command.command_id == NEW_NPC_COMMAND
        )
        if npc_actor_ids:
            packet, _packet_bits = encode_actors_enter_vicinity_batch(
                ActorsEnterVicinityBatch(
                    ActorsEnterVicinity(npc_actor_ids),
                    actor_id=0,
                    commands=(),
                )
            )
            s.send_reliable_ordered(
                packet,
                track=True,
                label="local-initialization-npc-actor-vicinity",
            )
            commands = tuple(
                command for command in commands
                if command.command_id != ACTORS_ENTER_VICINITY_COMMAND
            )
        initialization, initialization_bits = encode_player_init_prefix(
            commands, include_terminator=True
        )
        # Only the queued outbound sender can honour a send deadline. Without
        # one, `send_split` would sleep on this thread instead, so the direct
        # socket path keeps its single burst.
        pace_seconds = (
            _initialization_pace_seconds()
            if getattr(s, "outbound_sender", None) is not None
            else 0.0
        )
        s.send_reliable_ordered_split(
            initialization,
            total_bit_length=initialization_bits,
            track=True,
            label_prefix='local-player-initialization-split',
            pace_seconds=pace_seconds,
        )
        return initialization

    def _send_initialization_followups(
            self, s: Session, state: PlayerInitializationState) -> None:
        """Send the snapshots this client does not request after a handoff."""

        if _switch_enabled(_FOLLOWUP_OFF_ENV):
            print(
                f"[FollowupSkip] {_FOLLOWUP_OFF_ENV}=1: post-PlayerReady "
                "snapshot skipped"
            )
            return
        route_map_handoff = bool(
            getattr(state.character, "route_map_handoff", False)
        )
        # The initial StickerbookInfo precedes PlayerReady. On a cold login,
        # the native RebuildStickerbookUI handler (0x1401a17ce) ignores that
        # event while the collection widget is absent; its later Load builds
        # the default catalog. Publish the owned entries again after readiness
        # using the same UI refresh operation as a favorite change.
        with s.flow_lock:
            stickerbook_entries = tuple(
                s.gameplay_stickerbook_entries[key]
                for key in sorted(s.gameplay_stickerbook_entries)
            )
            quick_slots = copy.deepcopy(s.gameplay_quick_slots)
        # Newer profiles need the allocation-only refresh after PlayerReady.
        # R225 receives allocations with the original ItemInfo array so every
        # item has a primary slot during LocateItem; replaying the equipment
        # map would apply each equip twice.
        followup_commands = []
        with s.flow_lock:
            talent_category_points = tuple(
                s.gameplay_talent_category_points
            )
        if len(talent_category_points) == 4:
            group_xp = max(0, int(talent_category_points[2]))
            group_level = self.talent_database.progression_level(2, group_xp)
            followup_commands.append(ServerCommand(
                GROUP_XP_CHANGED_COMMAND,
                GroupXPChanged(
                    group_xp,
                    group_level,
                ),
                state.local_actor_id,
            ))
        # The keyed wallet was already published inside the loading batch; do
        # NOT repeat it here. A GameCurrencyChanged arriving while the badge
        # is alive is treated as a gain and plays the pouch sound, even when
        # the values are unchanged. Only the fixed legacy fields are repeated,
        # and that command is always silent (notify=False).
        legacy_currency = self._legacy_currency_snapshot_command(
            s, state.local_actor_id
        )
        if legacy_currency is not None:
            followup_commands.append(legacy_currency)
        if isinstance(quick_slots, QuickSlotsInfo):
            # The client can discard the quickbar snapshot sent inside the
            # initial map batch while it is rebuilding its UI. Reapply the
            # server's persisted bars after PlayerReady so shortcuts (notably
            # the mount bound to O) survive map handoffs.
            followup_commands.append(ServerCommand(
                QUICK_SLOTS_INFO_COMMAND,
                quick_slots,
                state.local_actor_id,
            ))
            quickbar_info = getattr(s, "gameplay_quickbar_info", None)
            if isinstance(quickbar_info, QuickbarInfo):
                followup_commands.append(ServerCommand(
                    QUICKBAR_INFO_COMMAND,
                    quickbar_info,
                    state.local_actor_id,
                ))
        followup_commands.append(ServerCommand(
            INVENTORY_INFO_COMMAND,
            equipment_allocation_snapshot(state.inventory),
            state.local_actor_id,
        ))
        from dso_server.gameplay.fighting_capability import (
            calculate_fighting_capability,
        )
        capability = calculate_fighting_capability(
            self.static_database_path,
            class_name=CLASS_NAMES.get(int(state.character.class_id), "mage"),
            level=max(1, int(state.character.level)),
            inventory=state.inventory,
            modifier_sources=CharacterService._active_skill_modifier_sources(s),
            pvp=bool(getattr(s, "gameplay_pvp_enabled", False)),
        )
        followup_commands.append(ServerCommand(
            FIGHTING_CAPABILITY_UPDATE_COMMAND,
            FightingCapability(capability),
            state.local_actor_id,
        ))
        with s.flow_lock:
            s.gameplay_fighting_capability = capability
        followup_commands.append(ServerCommand(
            STICKERBOOK_INFO_COMMAND,
            StickerbookInfo(2, stickerbook_entries),
            state.local_actor_id,
        ))
        CharacterService._send_stickerbook_commands(
            s,
            _filter_initialization_commands(
                tuple(followup_commands),
                spec_env=_FOLLOWUP_SKIP_ENV,
                tag="FollowupSkip",
                structural=(),
                trace_label="FollowupBatch",
            ),
            label="restore-player-ui-state",
        )
        restore_to_full = False
        try:
            restore_to_full = (
                int(self.static_database.gameplay_map_ruleset(
                    state.gameplay_map
                )) == 5
                or str(state.gameplay_map) in LEGACY_HUB_MAPS
            )
        except (AttributeError, KeyError, OSError, ValueError):
            restore_to_full = (
                str(state.gameplay_map) in LEGACY_HUB_MAPS
                or str(state.gameplay_map) in {
                    "a0200_kingscity", "b1200_hub"
                }
            )
        persisted_inventory = getattr(
            state.persisted_state, "inventory", None
        )
        previous_health = max(
            0,
            int(round(getattr(
                persisted_inventory,
                "health_points",
                state.inventory.health_points,
            ))),
        )
        player_vitals = (
            max(0, int(round(state.inventory.health_points))),
            max(1, int(state.maximum_health)),
            max(0.0, float(state.inventory.secondary_resource)),
            max(1, int(state.maximum_resource)),
            previous_health,
            bool(restore_to_full),
        )
        with s.flow_lock:
            old_ui_timer = getattr(
                s, "gameplay_player_ui_refresh_timer", None
            )
            s.gameplay_player_ui_refresh_timer = None
            s.gameplay_player_ui_refresh_vitals = player_vitals
        if old_ui_timer is not None:
            old_ui_timer.cancel()
        # DSO_MAP_ENTRY_STAGGER_MS moves the post-PlayerReady work in time so a
        # client-side reaction can be attributed to it or to the init batch.
        try:
            ui_stagger = max(0, int(os.getenv("DSO_MAP_ENTRY_STAGGER_MS", "0") or 0))
        except ValueError:
            ui_stagger = 0
        ui_timer = threading.Timer(
            0.4 + ui_stagger / 1000.0,
            CharacterService._restore_initial_player_ui_after_load,
            args=(
                self,
                s,
                int(state.local_actor_id),
                str(state.gameplay_map),
                equipment_allocation_snapshot(state.inventory),
                player_vitals,
            ),
        )
        ui_timer.daemon = True
        with s.flow_lock:
            s.gameplay_player_ui_refresh_timer = ui_timer
        ui_timer.start()
        # Global PvP mode belongs to the character, not the socket.  Always
        # restore both values: after a character/map handoff, omitting the
        # false case can leave a client-side PvP nameplate/color from its
        # previous actor state visible until the user relogs.
        pvp_packet = encode_pvp_flag_response(
            PVPFlag(
                bool(s.gameplay_pvp_enabled),
                (server_time() // 40) & 0xFFFFFFFF,
            ),
            actor_id=state.local_actor_id,
        )
        s.send_reliable_ordered(
            pvp_packet,
            track=True,
            label="restore-pvp-flag",
        )

        # Ensure the client's GamePlayer +0x5e4 mirrors the restored career honor points.
        honor = int(getattr(s, "gameplay_honor_points", 0) or 0)
        s.send_reliable_ordered(
            encode_honor_points_changed(
                HonorPointsChanged(honor, state.local_actor_id)
            ),
            track=True,
            label="sync-initial-honor-points",
        )

        # Social membership is durable server state. The client does not
        # reliably request GroupStatus after a relog/map handoff, so without
        # these snapshots it can look groupless while the server correctly
        # rejects invitations as already grouped.
        character_id = getattr(state.character, "character_id", None)
        social_snapshots = []
        if (
            character_id is not None
            and self.social_store.guild_for(character_id) is not None
        ):
            social_snapshots.append(
                (
                    encode_guild_status(
                        self._guild_status_for(character_id)
                    ),
                    "initial-guild-status",
                )
            )
        elif (
            character_id is not None
            and self.social_store.ignored_for(character_id)
        ):
            # The guild snapshot above already carries IgnoredStatus; a
            # guildless character with ignores gets the list on its own.
            social_snapshots.append(
                (
                    CharacterService._ignored_status_packet(self, character_id),
                    "initial-ignored-status",
                )
            )
        if (
            character_id is not None
            and self.social_store.group_for(character_id) is not None
        ):
            social_snapshots.append(
                (
                    encode_group_status(
                        self._group_status_for(character_id)
                    ),
                    "initial-group-status",
                )
            )
        for social_packet, social_label in social_snapshots:
            s.send_reliable_ordered(
                social_packet,
                track=True,
                label=social_label,
            )
        # A complete TalentSelectionInfo snapshot restores every saved tree,
        # but this older client still initializes the skill-layout selector
        # to layout zero. Re-emit the same branch-3 activation used after a
        # live 0x0119 switch so a nonzero last-active layout remains selected
        # after relogging.
        if state.active_skill_preselection:
            activation, activation_bits = encode_server_command_batch(
                (
                    ServerCommand(
                        TALENT_SELECTION_INFO_COMMAND,
                        TalentSelectionInfo(
                            3,
                            preselection=state.active_skill_preselection,
                            selections=state.active_skill_selections,
                        ),
                        0,
                    ),
                ),
                include_terminator=True,
            )
            if activation_bits != len(activation) * 8:
                raise ValueError(
                    "skill-layout activation must be byte aligned"
                )
            s.send_reliable_ordered(
                activation,
                track=True,
                label="restore-active-skill-talent-preset",
            )

        with s.flow_lock:
            active_mercenary = str(s.gameplay_active_mercenary or "")
            restore_mercenary = bool(
                active_mercenary and s.gameplay_mercenary_restore_pending
            )
            if restore_mercenary and s.gameplay_combat_state is not None:
                s.gameplay_mercenary_restore_pending = False
            else:
                restore_mercenary = False
        if restore_mercenary:
            definition = load_sticker_definition(
                self.static_database_path, active_mercenary
            )
            if definition is not None and definition.kind == "mercenary":
                CharacterService._activate_mercenary(
                    self, s, definition, source="map transition restore"
                )

        CharacterService._send_stickerbook_commands(
            s,
            (ServerCommand(
                SKILL_BOOK_INFO_COMMAND,
                skill_book_snapshot(
                    self.static_database_path,
                    state.character.class_id,
                    state.character.level,
                    quick_slots=quick_slots,
                ),
                state.local_actor_id,
            ),),
            label="restore-skill-book-after-map-handoff",
        )

    def _restore_initial_player_ui_after_load(
            self, s: Session, actor_id: int, map_id: str,
            inventory_snapshot: InventoryInfo,
            player_vitals: tuple[float | int | bool, ...] | None = None) -> None:
        """Restore currency and inventory after the map UI finishes loading."""

        if not self.is_session_current(s):
            return
        with s.flow_lock:
            s.gameplay_player_ui_refresh_timer = None
            if (
                not s.gameplay_presence_ready
                or s.gameplay_map != map_id
                or int(s.gameplay_remote_actor_id or 0) != actor_id
            ):
                return
            if player_vitals is None:
                player_vitals = getattr(
                    s, "gameplay_player_ui_refresh_vitals", None
                )
            s.gameplay_player_ui_refresh_vitals = None
        character = s.gameplay_character
        if character is None:
            return
        commands = []
        # This timer also runs after the badge is built, so it must not send
        # the keyed wallet either: every GameCurrencyChanged the live badge
        # sees is a gain and plays its sound, even for an unchanged balance.
        # The wallet is already in the loading batch; only the silent fixed
        # fields are repeated here.
        legacy_currency = self._legacy_currency_snapshot_command(
            s, actor_id
        )
        if legacy_currency is not None:
            commands.append(legacy_currency)
        commands.append(ServerCommand(
            INVENTORY_INFO_COMMAND,
            equipment_allocation_snapshot(inventory_snapshot),
            actor_id,
        ))
        with s.flow_lock:
            quick_slots = copy.deepcopy(s.gameplay_quick_slots)
            quickbar_info = copy.deepcopy(s.gameplay_quickbar_info)
        if isinstance(quick_slots, QuickSlotsInfo):
            commands.append(ServerCommand(
                QUICK_SLOTS_INFO_COMMAND,
                quick_slots,
                actor_id,
            ))
        if isinstance(quickbar_info, QuickbarInfo):
            commands.append(ServerCommand(
                QUICKBAR_INFO_COMMAND,
                quickbar_info,
                actor_id,
            ))
        CharacterService._send_stickerbook_commands(
            s, tuple(commands), label="late-restore-player-ui-state"
        )
        if player_vitals is not None:
            (
                fallback_current_health,
                fallback_maximum_health,
                fallback_current_resource,
                fallback_maximum_resource,
                previous_health,
                restore_to_full,
            ) = player_vitals
            with s.flow_lock:
                if (
                    not s.connected
                    or not s.gameplay_presence_ready
                    or s.gameplay_map != map_id
                    or int(s.gameplay_remote_actor_id or 0) != actor_id
                    or s.gameplay_inventory is None
                ):
                    return
                combat = s.gameplay_combat_state
                inventory = s.gameplay_inventory
                current_health = max(0, int(fallback_current_health))
                maximum_health = max(1, int(fallback_maximum_health))
                current_resource = max(0.0, float(fallback_current_resource))
                maximum_resource = max(1, int(fallback_maximum_resource))
            if combat is not None:
                with combat.lock:
                    pool = combat.player_health.get(actor_id)
                    if pool is None:
                        pool = [current_health, maximum_health]
                        combat.player_health[actor_id] = pool
                    if restore_to_full:
                        pool[1] = maximum_health
                    else:
                        maximum_health = max(1, int(pool[1]))
                    current_health = (
                        maximum_health if restore_to_full
                        else min(maximum_health, max(0, int(pool[0])))
                    )
                    pool[0] = current_health
                    if int(combat.player_actor_id) == actor_id:
                        combat.player_current_health = current_health
                        if restore_to_full:
                            combat.player_maximum_health = maximum_health
                    resource_pool = combat.player_resource.get(actor_id)
                    if resource_pool is None:
                        resource_pool = [
                            float(current_resource), float(maximum_resource)
                        ]
                        combat.player_resource[actor_id] = resource_pool
                    if restore_to_full:
                        resource_pool[1] = float(maximum_resource)
                    else:
                        maximum_resource = max(1, int(resource_pool[1]))
                    current_resource = (
                        float(maximum_resource) if restore_to_full
                        else min(
                            float(maximum_resource),
                            max(0.0, float(resource_pool[0])),
                        )
                    )
                    resource_pool[0] = float(current_resource)
            with s.flow_lock:
                if s.gameplay_inventory is not inventory:
                    return
                inventory.health_points = float(current_health)
                inventory.secondary_resource = float(current_resource)
            s.send_reliable_ordered(
                encode_actor_stats_update_batch(
                    ActorStatsUpdate(current_health, float(current_resource)),
                    actor_id=actor_id,
                ),
                track=True,
                label="late-player-vitals",
            )
            if restore_to_full:
                update_tick = max(
                    int(s.gameplay_chase_server_tick),
                    int(s.gameplay_last_heal_server_tick) + 1,
                ) & 0xFFFFFFFF
                with s.flow_lock:
                    s.gameplay_last_heal_server_tick = update_tick
                CharacterService._send_player_heal_transition(
                    s,
                    current_health=current_health,
                    maximum_health=maximum_health,
                    recovered=max(0, maximum_health - min(
                        maximum_health, int(previous_health)
                    )),
                    server_tick=update_tick,
                    label="late-town-rest-health",
                    show_combat_text=False,
                    publish_when_unchanged=True,
                )
            else:
                CharacterService._send_player_vitals_snapshot(
                    s,
                    current_health=current_health,
                    maximum_health=maximum_health,
                    label="late-map-vitals-sync",
                )
        # Actor-scoped PvP commands must follow the client's post-PlayerReady
        # actor/UI setup. Binding in the immediate map-entry callback sent
        # Revive, PVPFlag and status effects before the client had registered
        # either local or remote players, so it discarded both sides.
        CharacterService._bind_battleground_session(self, s)

    def _refresh_local_equipment_skins_after_model_load(
            self, s: Session, actor_id: int, map_id: str,
            inventory) -> None:
        """Trigger R225's local item skin update after the actor is ready."""

        if os.getenv("DSO_EQUIPMENT_SKIN_REFRESH", "1").strip().casefold() in {
            "0", "false", "no", "off",
        }:
            # Two ItemInfo commands per equipped item land right when the
            # character model becomes visible, which is also when the client
            # starts rendering audio. Kept as a switch while the map-entry
            # sound effect is being traced.
            return
        if not self.is_session_current(s):
            return
        with s.flow_lock:
            if (
                not s.gameplay_presence_ready
                or s.gameplay_map != map_id
                or int(s.gameplay_remote_actor_id or 0) != actor_id
            ):
                return
        items = {int(item.item_id): item for item in inventory.items}
        refreshed = 0
        for item_id in inventory.equipment_slots:
            item = items.get(int(item_id))
            if item is None or not bool(item.field_3e):
                continue
            for render_skins in (False, True):
                update = copy.deepcopy(item)
                update.field_3e = render_skins
                packet, _bits = encode_item_info_response(
                    update, actor_id=actor_id
                )
                s.send_reliable_ordered(
                    packet,
                    track=True,
                    label="local-player-equipment-skin-refresh",
                )
            refreshed += 1
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] applied R225 equipment skin refresh "
            f"for actor {actor_id}: refreshed={refreshed}, "
            f"equipment={len(inventory.equipment_slots)}"
        )

    @staticmethod
    def _log_initialization_summary(
            s: Session, state: PlayerInitializationState,
            world: PlayerInitializationWorld, commands: tuple,
            initialization: bytes) -> None:
        """Report what the finished initialization batch carried."""

        monster_encounter = world.monster_encounter
        monster_population = (
            "0"
            if monster_encounter is None
            else (
                f"{len(monster_encounter.actor_ids)} "
                f"(fixed={monster_encounter.fixed_monster_count}, "
                f"spawn_area={monster_encounter.spawn_area_monster_count}, "
                f"density_target="
                f"{monster_encounter.spawn_area_target_count})"
            )
        )
        map_access = state.map_access
        timed_challenges = next(
            (command.value for command in commands
             if command.command_id == TIMED_CHALLENGES_INFO_COMMAND),
            None,
        )
        timed_challenge_counts = (
            "missing"
            if timed_challenges is None
            else (
                f"daily={len(timed_challenges.daily)}, "
                f"bonus={len(timed_challenges.weekly)}, "
                f"spender={len(timed_challenges.monthly)}"
            )
        )
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] sent complete typed 0x85 player "
            f"initialization ({len(commands)} client-supported commands, "
            f"{len(initialization)} bytes, timed-challenges: "
            f"{timed_challenge_counts}), including InventoryInfo, "
            f"QuickSlots, QuickbarInfo, map entities and PlayerReady "
            f"for actor {state.local_actor_id} "
            f"(template row {state.template_row_index}, "
            f"spawn={state.spawn_position}, "
            f"unlocked_maps={len(state.unlocked_travel_maps)}, "
            f"stickerbook={len(s.gameplay_stickerbook_entries)}, "
            f"difficulty={map_access.map_difficulty}/"
            f"{map_access.scaling_difficulty}, "
            f"monster_level={map_access.monster_level}, "
            f"monsters={monster_population})"
        )
