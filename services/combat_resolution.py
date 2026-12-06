"""Combat result serialization and status-effect delivery."""

from __future__ import annotations
from dso_server.runtime.player_level import PLAYER_LEVEL_CAP

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import os
import sqlite3
import math
import threading
import time

from dso_server.protocol.gameplay_protocol import (
    StatusEffectCommandBatch,
    encode_status_effect_command_batch,
)

from dso_server.runtime.context import *
from dso_server.runtime import latency_stats
from dso_server.runtime.transport import Session
from dso_server.gameplay.local_combat_state import FANATICISM_EFFECTS, damage_type_ids
from dso_server.gameplay.player_skill_timing import apply_skill_cooldown_effect_locked
from dso_server.gameplay.player_combat_stats import (
    incoming_damage_multipliers_for_opponent,
    prime_player_combat_database,
)
from dso_server.gameplay.status_modifier_runtime import (
    cooldown_modifier_phase, load_status_modifier_catalog,
    parse_modifier_program, resolve_modifier_value,
)


COMBAT_BATCH_COMMAND_BUDGET = 16
WIRE_UINT32_MAX = 0xFFFFFFFF
# A ResetRunTime stack that is already at MaxStackSize refreshes every live
# stack to the same new expiry. Re-announcing all of them costs one 34-byte
# wire entry per stack -- 6899 bytes and six datagrams for a character holding
# two unique-item bonuses at their authored 100 stacks, which the stress log
# printed once per kill. Ordered delivery makes every later frame wait behind
# such a split, so a kill burst turned into the "mobs arrive in a burst and
# then drop at once, skills do not register" report. The refresh itself has to
# happen on every application: the buff never drains while the player keeps
# killing. The announcement does not -- the client counts down on its own from
# the duration it was last given -- so announce at most once per interval per
# effect and let the client lag the true expiry by at most that much.
STATUS_REFRESH_ANNOUNCE_INTERVAL_SECONDS = 1.0
ATTACK_SPEED_BONUS_STACK = "AttacksPerSecondBonus_stack"
SECOND_CHANCE_EVENT_EFFECT_RESOURCE_ID = (
    "trait_wisdom_all_death_trigger_effect"
)


def _player_world_actor_id(session: Session) -> int:
    actor_id = int(getattr(session, "gameplay_remote_actor_id", 0) or 0)
    if actor_id:
        return actor_id
    character = getattr(session, "gameplay_character", None)
    if character is None:
        return LOCAL_PLAYER_ACTOR_ID
    return int(CharacterService._remote_actor_id(character.character_id))


def _player_status_owner_ids(session: Session) -> frozenset[int]:
    """Actor ids that mean "this player" inside a status entry's ``field_20``.

    The skill path stamps ``LOCAL_PLAYER_ACTOR_ID`` while the talent,
    item-set, sticker-book and consumable grants stamp the character's map
    actor id. Both denote the same player, so the "is this effect already
    running" lookups have to accept either one. They used to accept only the
    local sentinel, which made every map-stamped buff invisible to the
    replace path: re-granting one added a fresh instance and left the previous
    one alive. A saved character shows the result -- ``sb_pets_*`` bonuses held
    ten, five and three live copies that differed only in ``field_04``, while
    ``item_set_persistence`` restores one occurrence per effect, so the extra
    copies were never intended. Live copies also cost wire time: every status
    refresh re-announces the whole live set of the effect it touches.
    """

    return frozenset((LOCAL_PLAYER_ACTOR_ID, _player_world_actor_id(session)))


# An event that names the same effect many times is a collection artefact, not
# a request to apply it that many times: the caller walks equipped items, set
# rules and talent sources and can return one definition per source. Applying
# each of them turned a single kill into 100 entries of one effect in the
# reliable-ordered status body. The throttle keeps the report to one line per
# minute so a noisy label cannot bury the rest of the log.
_DUPLICATE_DEFINITION_REPORT_SECONDS = 60.0
_duplicate_definition_reported_at: dict[str, float] = {}


def _unique_status_definitions(definitions, *, label: str) -> list:
    """Keep one definition per effect, preserving the first occurrence.

    Stacking is decided across events by ``MaxStackSize``, never by listing the
    same effect twice in one call, so collapsing the duplicates cannot change
    what the player ends up with.
    """

    unique = {}
    duplicates = 0
    for definition in definitions:
        key = (int(definition.effect_id), str(definition.resource_id))
        if key in unique:
            duplicates += 1
            continue
        unique[key] = definition
    if duplicates:
        now = time.perf_counter()
        last = _duplicate_definition_reported_at.get(label, -1e9)
        if now - last >= _DUPLICATE_DEFINITION_REPORT_SECONDS:
            _duplicate_definition_reported_at[label] = now
            print(
                f"[StatusEffect] collapsed {duplicates} duplicate "
                f"definition(s) in one {label!r} event "
                f"({len(definitions)} -> {len(unique)})"
            )
    return list(unique.values())


@lru_cache(maxsize=4)
def _load_attack_speed_bonus_effects(database_path: str):
    path = Path(database_path).resolve()
    with sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro", uri=True
    ) as database:
        stack = LocalCombatState._load_victim_status_effects(
            database,
            f"{ATTACK_SPEED_BONUS_STACK},C:1.0,D:5.0,DP:5.0,ON:Hit",
        )[0]
        buff = LocalCombatState._load_victim_status_effects(
            database,
            "AttacksPerSecondBonus_buff,C:1.0,D:30.0,DP:30.0,ON:Hit",
        )[0]
    # Its authored MaxStackSize child stops the stack at 100. The server
    # consumes that edge instance in the same transaction that applies the
    # linked damage buff.
    return replace(stack, consume_on_max_stack=True), buff


@lru_cache(maxsize=256)
def _keeps_on_death(database_path, resource_id: str) -> bool:
    path = Path(database_path).resolve()
    with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as database:
        row = database.execute(
            "SELECT COALESCE(KeepOnDeath, 0) FROM _Template_StatusEffect WHERE Id=?",
            (str(resource_id),),
        ).fetchone()
    return bool(row and row[0])


@lru_cache(maxsize=4)
def _kill_heal_programs(database_path: str):
    """Hosted effects whose ``On:Kill`` child restores absolute health.

    Hangman's Pride (``trait_wisdom_all_hpPerKill_trigger``) authors
    ``ActorStatusEffect:addAE,trait_wisdom_all_hpPerKill_effect,C:1.0,
    $0:trait_wisdom_all_hpPerKill,On:Kill`` and the child restores
    ``CurrHealthPoints:$0,absolute``. Item sets and sockets have their own
    event dispatchers; nothing fired these talent rules, so the talent never
    healed. Maps the host's wire id to ``(chance, amount operands,
    parameter bindings)``.
    """

    path = Path(database_path)
    with sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro", uri=True
    ) as database:
        rows = database.execute(
            "SELECT rowid - 1, Id, COALESCE(StartModifiers, '') "
            "FROM _Template_StatusEffect"
        ).fetchall()
    programs = {str(resource).casefold(): program for _wire, resource, program in rows}
    result = {}
    for wire_id, _resource, program in rows:
        if "on:kill" not in program.casefold():
            continue
        for instruction in parse_modifier_program(program):
            arguments = instruction.arguments
            if (
                instruction.kind != "actorstatuseffect"
                or len(arguments) < 2
                or not arguments[0].casefold().startswith("add")
            ):
                continue
            options = {
                key.strip().casefold(): value.strip()
                for key, separator, value in (
                    argument.partition(":") for argument in arguments[2:]
                )
                if separator
            }
            if options.get("on", "").casefold() != "kill":
                continue
            amounts = tuple(
                child.arguments[0]
                for child in parse_modifier_program(
                    programs.get(arguments[1].strip().casefold(), "")
                )
                if child.kind == "currhealthpoints"
                and len(child.arguments) >= 2
                and child.arguments[1].strip().casefold() == "absolute"
            )
            if not amounts:
                continue
            try:
                chance = max(0.0, min(1.0, float(options.get("c", "1"))))
            except ValueError:
                chance = 0.0
            bindings = tuple(
                (int(key[1:]), value)
                for key, value in options.items()
                if key[:1] == "$" and key[1:].isdigit()
            )
            result.setdefault(int(wire_id), []).append(
                (chance, amounts, bindings)
            )
    return {wire_id: tuple(rules) for wire_id, rules in result.items()}


@lru_cache(maxsize=8)
def _second_chance_effect_ids(database_path: str):
    """Resolve Second Chance's authored trigger/cooldown IDs per DB build."""

    from dso_server.protocol.talent_protocol import TalentDatabase

    database = TalentDatabase(database_path)
    talent = database.definition("trait_wisdom_all_death_Trigger")
    return (
        database.status_effect_wire_id(talent.base_status_effect_id),
        database.status_effect_wire_id(
            "trait_wisdom_all_death_trigger_effect_cooldown"
        ),
    )


def _wire_uint32(value: int) -> int:
    """Clamp an authoritative value only at the legacy wire boundary."""

    return min(WIRE_UINT32_MAX, max(0, int(value)))


def _wire_hit_damage_type(hit_tags) -> int:
    """Return the R225 DamageType enum carried alongside hit tags.

    ``hit_tags`` already contains the resolved skill/status DamageType ids
    (Physical=0 through Poison=5). Keeping the separate Hit field at a fixed
    value of 3 mislabeled physical, fire, and healing transitions as
    Lightning in the client combat presentation.
    """

    for value in hit_tags or ():
        damage_type = int(value)
        if 0 <= damage_type <= 5:
            return damage_type
    return 0

COMBAT_TEXT_BY_DAMAGE_TYPE = {
    0: "DamageDone",
    1: "DamageDoneFire",
    2: "DamageDoneIce",
    3: "DamageDoneLightning",
    4: "DamageDoneAndermagic",
    5: "DamageDonePoison",
}


def _load_caster_status_effects(database, value):
    """Parse an item-set ``addUE``/``modUE`` payload as a caster effect.

    A skill's own ``UserStatusEffects`` column defaults to ``skillstart``; a
    set rule that names the caster is the same kind of column and must default
    the same way, or the buff waits for a damage resolution that a pure
    self-buff trigger skill never produces.
    """

    return LocalCombatState._load_victim_status_effects(
        database, value, default_trigger="skillstart"
    )


def _load_caster_aura_owner_effects(database, value):
    """Creator/causer payloads of a caster-targeted item-set aura shell."""

    return LocalCombatState._load_aura_owner_effects(
        database, value, default_trigger="skillstart"
    )


def _combat_text_type(hit_tags, *, periodic_damage: bool) -> str:
    """Select an explicit label only for periodic damage overrides.

    R225 renders direct hits from the numeric Hit fields and its ordinary or
    critical reaction. Setting ``DamageDone`` as a string override there
    selects a text-template path that displays zero, even though the
    authoritative health transition is correct. DoT hits still need their
    elemental label to distinguish them from direct damage.
    """
    if not periodic_damage:
        return ""
    for damage_type in hit_tags:
        resource_id = COMBAT_TEXT_BY_DAMAGE_TYPE.get(int(damage_type))
        if resource_id:
            return resource_id
    return ""


def _silent_vitals_mode() -> str:
    """Choose the envelope used to republish the player's pool.

    R225 selects the local player's "took a hit" reaction from the *command
    topology*, not from the damage number: ``HandleHitCommand`` routes a Hit
    whose attacker is the hit actor into the player-hit branch even when
    ``damage=0`` and the text is empty. That is why map entry and aura-driven
    maximum changes flashed the character. The envelope that does not flash
    is the one visible heals already use -- attacker/source 0, damage 0, no
    text, and ``field_81`` cleared -- so it is the default here too.

    ``hit0``   (default) zero damage, empty text, source 0, ``field_81`` off.
    ``notags`` same, with an empty tag list.
    ``self``   the old self-addressed envelope (attacker == target,
               ``field_81`` on). Kept only as an A/B rollback: R225 plays the
               hit reaction for it even at zero damage.
    ``heal``   Heal-marked Hit (``HealingSelf``) addressed to the player itself.
               Live testing showed this still flashes: the envelope carries a
               positive ``damage``, and the client reads that as a hit before
               the heal template gets a chance to suppress the text.
    ``stats``  no Hit at all: the caller has already published the current
               value through ``ActorStatsUpdate``, and the client derives the
               maximum from its own character sheet. Note that
               ``player_init_world`` relies on the Hit to move the HUD pair
               after a map transfer, so this mode can leave a stale globe.

    ``DSO_VITALS_SILENT_MODE`` overrides the default.
    """

    mode = os.getenv("DSO_VITALS_SILENT_MODE", "").strip().casefold()
    return (
        mode
        if mode in {"hit0", "notags", "self", "heal", "stats"}
        else "hit0"
    )


def _silent_vitals_envelope(
        mode: str, *, actor_id: int, amount: int) -> dict:
    """Hit fields that carry the pool without asking for a hit reaction.

    The returned mapping supplies every Hit field that varies by envelope,
    including the attacker/source pair: keeping the pair off the local actor
    is what stops the client from treating a pool republication as a hit.
    """

    if mode == "self":
        # A/B rollback only: self-addressed Hits take the player-hit branch in
        # HandleHitCommand regardless of the zero damage value.
        return {
            "hit_tags": (0,),
            "damage": 0,
            "field_81": True,
            "combat_text_type": "",
            "attacker_actor_id": actor_id,
            "source_actor_id": actor_id,
        }
    if mode == "notags":
        return {
            "hit_tags": (),
            "damage": 0,
            "field_81": False,
            "combat_text_type": "",
            "attacker_actor_id": 0,
            "source_actor_id": 0,
        }
    if mode == "heal":
        # A self-addressed Hit cannot render combat text (R225 skips
        # AddCombatText when target == attacker for the local player), so naming
        # the heal template only tells the client what this transition is.
        # A rest that recovered nothing must not invent a point of damage.
        return {
            "hit_tags": (0,),
            "damage": max(0, int(amount)),
            "field_81": True,
            "combat_text_type": "HealingSelf",
            "attacker_actor_id": actor_id,
            "source_actor_id": actor_id,
        }
    return {
        "hit_tags": (0,),
        "damage": 0,
        "field_81": False,
        "combat_text_type": "",
        "attacker_actor_id": 0,
        "source_actor_id": 0,
    }


# Two publications of the same pair closer together than this belong to one
# burst (init, then the late rest, then the equipment refresh). Anything older
# is treated as a fresh announcement even when the numbers match, because the
# pool may have moved in between through a path that does not come through
# here.
_VITALS_REPEAT_WINDOW_SECONDS = 5.0


def _note_published_vitals(
        s, *, current_health: int, maximum_health: int) -> str:
    """Describe the pair against the last one this session was told about.

    A red flash on a Hit whose pair did not change cannot be caused by the
    value, which is the difference between "the client reacts to the command"
    and "the client reacts to a health decrease". Every path that tells the
    client the pair has to call this, otherwise the record drifts from what
    the client displays and a repeat looks newer than it is.
    """

    pair = (int(current_health), int(maximum_health))
    # Deliberately lock free: callers may already hold flow_lock, and the
    # record only ever needs to be approximately current.
    previous = getattr(s, "gameplay_last_published_vitals", None)
    now = time.monotonic()
    s.gameplay_last_published_vitals = (pair, now)
    if previous is None:
        return f"first {pair[0]}/{pair[1]}"
    previous_pair = (int(previous[0][0]), int(previous[0][1]))
    if previous_pair == pair:
        age = now - float(previous[1])
        if age <= _VITALS_REPEAT_WINDOW_SECONDS:
            return f"same {pair[0]}/{pair[1]} ({age * 1000:.0f}ms)"
        return f"repeat-after {age:.1f}s {pair[0]}/{pair[1]}"
    return (
        f"{previous_pair[0]}/{previous_pair[1]}->{pair[0]}/{pair[1]} "
        f"({pair[0] - previous_pair[0]:+d}hp)"
    )


def _skip_unchanged_vitals() -> bool:
    """True when a republish of an identical current/maximum pair is dropped.

    The Hit is the HUD's only source of the pair, so it is still sent whenever
    the value changes. Repeating a pair the client already displays adds
    nothing, and every Hit carries the client's hit reaction: a town entry at
    full health used to re-announce 155401/155401 and flash the character for
    no reason. ``DSO_VITALS_SKIP_UNCHANGED=0`` restores the unconditional send.
    """

    value = os.getenv("DSO_VITALS_SKIP_UNCHANGED", "1").strip().casefold()
    return value not in {"0", "false", "no", "off"}


def _trace_silent_vitals(
        label: str, mode: str, hit: "Hit | None", *, changed: str = "",
        skipped: str = "") -> None:
    if os.getenv("DSO_VITALS_TRACE", "1") == "0":
        return
    suffix = f" changed={changed}" if changed else ""
    if skipped:
        suffix += f" skipped={skipped}"
    if hit is None:
        reason = "" if skipped else " (no hit)"
        print(f"[Vitals] silent {label} mode={mode}{reason}{suffix}")
        return
    print(
        f"[Vitals] silent {label} mode={mode} "
        f"hp={hit.current_health}/{hit.maximum_health} "
        f"damage={hit.damage} tags={hit.hit_tags} "
        f"field_81={hit.field_81} text={hit.combat_text_type!r}{suffix}"
    )


def _player_feedback_damage(amount: int) -> int:
    """Damage number a non-damage player Hit carries for its floating text.

    Heals, life leech and mana restores are the only Hit commands addressed
    to the local player that still carry a positive ``damage``: the client
    uses it as the number for the green/blue popup. R225 may also treat it as
    a hit against the player, which is a candidate for the flinch seen after
    Frozen Sphere lands. ``DSO_PLAYER_FEEDBACK_DAMAGE=0`` A/Bs a version with
    no number; the default keeps retail feedback unchanged.
    """

    value = os.getenv("DSO_PLAYER_FEEDBACK_DAMAGE", "1").strip().casefold()
    if value in {"0", "false", "no", "off"}:
        return 0
    return max(0, int(amount))


def _trace_player_feedback_hit(label: str, hit: "Hit") -> None:
    """Log every Hit addressed to the local player under DSO_HIT_TRACE."""

    if os.getenv("DSO_HIT_TRACE", "").strip().casefold() not in {
        "1", "true", "yes", "on",
    }:
        return
    print(
        f"[Combat] player-feedback-hit label={label} "
        f"damage={hit.damage} attacker={hit.attacker_actor_id} "
        f"source={hit.source_actor_id} field_81={hit.field_81} "
        f"text={hit.combat_text_type!r} "
        f"hp={hit.current_health}/{hit.maximum_health}"
    )


class CombatResolutionService:
    """Combat result serialization and status-effect delivery."""

    @staticmethod
    def _player_vitals_publication_lock(s: Session):
        lock = getattr(s, "gameplay_player_vitals_publication_lock", None)
        if lock is not None:
            return lock
        with s.flow_lock:
            lock = getattr(s, "gameplay_player_vitals_publication_lock", None)
            if lock is None:
                lock = threading.RLock()
                s.gameplay_player_vitals_publication_lock = lock
        return lock

    @staticmethod
    def _latest_player_vitals(
            s: Session, actor_id: int, current_health: int,
            maximum_health: int) -> tuple[int, int]:
        """Read and repair this player's authoritative current/max pair."""

        maximum = max(1, int(maximum_health))
        current = min(maximum, max(0, int(current_health)))
        with s.flow_lock:
            combat = s.gameplay_combat_state
            inventory = s.gameplay_inventory
            death_pending = bool(s.gameplay_death_pending)
        if combat is not None:
            with combat.lock:
                health = combat.player_health.get(int(actor_id))
                if health is not None:
                    maximum = max(
                        1, int(health[1] if len(health) > 1 else health[0])
                    )
                    current = min(maximum, max(0, int(health[0])))
                    health[0] = current
                    if int(actor_id) == int(combat.player_actor_id):
                        combat.player_current_health = current
        if inventory is not None and not death_pending:
            with s.flow_lock:
                if s.gameplay_inventory is inventory:
                    inventory.health_points = float(current)
        if death_pending:
            current = 0
        return current, maximum

    @staticmethod
    def _send_player_vitals_snapshot(
            s: Session, *, current_health: int, maximum_health: int,
            label: str) -> None:
        """Send the current/max pair used by the R225 local health HUD."""

        character = getattr(s, "gameplay_character", None)
        actor_id = int(
            getattr(s, "gameplay_remote_actor_id", 0)
            or (
                CharacterService._remote_actor_id(character.character_id)
                if character is not None else 0
            )
            or LOCAL_PLAYER_ACTOR_ID
        )
        with CharacterService._player_vitals_publication_lock(s):
            current_health, maximum_health = (
                CharacterService._latest_player_vitals(
                    s, actor_id, current_health, maximum_health
                )
            )
            mode = _silent_vitals_mode()
            changed = _note_published_vitals(
                s,
                current_health=current_health,
                maximum_health=maximum_health,
            )
            if mode == "stats":
                # The caller published ActorStatsUpdate immediately before this
                # call, and it already carries the clamped current value.
                _trace_silent_vitals(label, mode, None, changed=changed)
                return
            if changed.startswith("same") and _skip_unchanged_vitals():
                _trace_silent_vitals(
                    label, mode, None, changed=changed, skipped="unchanged"
                )
                return
            server_tick = max(
                int(getattr(s, "gameplay_chase_server_tick", 0) or 0),
                int(getattr(s, "gameplay_last_heal_server_tick", 0) or 0) + 1,
            ) & 0xFFFFFFFF
            with s.flow_lock:
                s.gameplay_last_heal_server_tick = server_tick
            hit = Hit(
                server_tick=server_tick,
                field_48=False,
                field_49=False,
                current_health=current_health,
                maximum_health=maximum_health,
                absorbed_damage=0,
                shield_damage=0,
                damage_type=0,
                skill_id=0,
                impact_strength=0.0,
                field_80=False,
                # This packet exists only to carry the pool; see
                # _silent_vitals_mode for the envelope candidates. A nonzero
                # damage value OR a self-addressed attacker makes the client
                # flash the character on map entry and aura-driven maximum
                # changes, so the envelope deliberately uses source 0.
                **_silent_vitals_envelope(
                    mode, actor_id=actor_id, amount=1
                ),
            )
            _trace_player_feedback_hit(label, hit)
            _trace_silent_vitals(label, mode, hit, changed=changed)
            s.send_reliable_ordered(
                encode_combat_batch(CombatBatch((
                    HitServerCommand(hit, actor_id),
                ))),
                track=True,
                label=label,
            )

    @staticmethod
    def _cancel_respawn_protection(s: Session) -> None:
        """Remove the temporary revive protection after this player hits."""

        timers = []
        with s.flow_lock:
            instance_id = getattr(
                s, "gameplay_respawn_protection_instance_id", None
            )
            s.gameplay_respawn_protection_instance_id = None
            if instance_id is None:
                return
            runtime = s.gameplay_runtime_status_effects.pop(
                int(instance_id), None
            )
            for prefix in ("player-status-tick", "runtime-effect-expire"):
                timer = s.gameplay_projectile_timers.pop(
                    (prefix, int(instance_id)), None
                )
                if timer is not None:
                    timers.append(timer)
            server_tick = int(s.gameplay_chase_server_tick) & 0xFFFFFFFF
            s.gameplay_disabled_feature_cache = None
        for timer in timers:
            timer.cancel()
        if runtime is None:
            return
        entry = runtime[0]
        removal = CharacterService._consumable_cleanup_entry(
            entry, server_tick=server_tick
        )
        value = StatusEffect(False, (removal,))
        s.send_reliable_ordered(
            encode_status_effect_batch(
                value, actor_id=_player_world_actor_id(s)
            ),
            track=True,
            label="respawn-protection-cancelled-on-hit",
        )
        if s.gameplay_presence_callback is not None:
            s.gameplay_presence_callback(s, ("status_effects", (value,)))
        CharacterService._refresh_player_combat_vitals(
            s, inventory_changed=False
        )

    @staticmethod
    def _send_player_heal_transition(
            s: Session, *, current_health: int, maximum_health: int,
            recovered: int, server_tick: int, label: str,
            show_combat_text: bool = True,
            publish_when_unchanged: bool = False) -> None:
        """Publish a health increase, optionally with healing combat text.

        ``publish_when_unchanged`` keeps the packet for callers that use it as
        the HUD's only source of the current/maximum pair (town rest after a
        map transfer). Those callers pass the amount they actually restored,
        which can be zero, instead of inflating it to one to slip past the
        guard below.
        """

        if int(recovered) <= 0 and not publish_when_unchanged:
            return
        character = getattr(s, "gameplay_character", None)
        actor_id = int(
            getattr(s, "gameplay_remote_actor_id", 0)
            or (
                CharacterService._remote_actor_id(character.character_id)
                if character is not None else 0
            )
            or LOCAL_PLAYER_ACTOR_ID
        )
        with CharacterService._player_vitals_publication_lock(s):
            current_health, maximum_health = (
                CharacterService._latest_player_vitals(
                    s, actor_id, current_health, maximum_health
                )
            )
            current_health = max(1, current_health)
            # A silent transition only republishes the pool (town rest,
            # respawn, set-bonus reapply); the caller has already published the
            # current value through ActorStatsUpdate, so ``stats`` mode can drop
            # the Hit entirely instead of relying on a zero-damage envelope.
            silent_mode = (
                _silent_vitals_mode() if not show_combat_text else "visible"
            )
            changed = _note_published_vitals(
                s,
                current_health=current_health,
                maximum_health=maximum_health,
            )
            hit = None
            skipped = ""
            if (
                not show_combat_text
                and changed.startswith("same")
                and _skip_unchanged_vitals()
            ):
                skipped = "unchanged"
            elif silent_mode != "stats":
                if show_combat_text:
                    # A visible heal must not stamp actor_id as the attacker:
                    # R225 skips AddCombatText whenever target == attacker for
                    # the local player, and HealingSelf selects the green
                    # template.
                    envelope = {
                        "hit_tags": (0,),
                        "damage": _player_feedback_damage(
                            max(1, _wire_uint32(recovered))
                        ),
                        "field_81": False,
                        "combat_text_type": "HealingSelf",
                        "attacker_actor_id": 0,
                        "source_actor_id": 0,
                    }
                else:
                    # A silent transition only republishes the pool (town rest,
                    # respawn, set-bonus reapply, aura maximum changes). Neither
                    # the recovered amount nor a self-addressed attacker may
                    # reach the client: both put HandleHitCommand on the local
                    # player's hit-reaction branch.
                    envelope = _silent_vitals_envelope(
                        silent_mode,
                        actor_id=actor_id,
                        amount=_wire_uint32(recovered),
                    )
                hit = Hit(
                    server_tick=int(server_tick) & 0xFFFFFFFF,
                    field_48=False,
                    field_49=False,
                    current_health=current_health,
                    maximum_health=maximum_health,
                    absorbed_damage=0,
                    shield_damage=0,
                    damage_type=0,
                    skill_id=0,
                    impact_strength=0.0,
                    field_80=False,
                    **envelope,
                )
                _trace_player_feedback_hit(label, hit)
                packet = encode_combat_batch(CombatBatch((
                    HitServerCommand(hit, actor_id),
                )))
                s.send_reliable_ordered(
                    packet,
                    track=True,
                    label=label,
                )
            if not show_combat_text:
                _trace_silent_vitals(
                    label, silent_mode, hit, changed=changed, skipped=skipped
                )
        CharacterService._update_low_health_socket_state(
            s,
            current_health=int(current_health),
            maximum_health=int(maximum_health),
            server_tick=int(server_tick),
            event_seed=int(recovered),
        )
        presence_callback = getattr(s, "gameplay_presence_callback", None)
        if (callable(presence_callback)
                and getattr(s, "gameplay_presence_ready", False)
                and not getattr(s, "gameplay_presence_departed", False)):
            combat = getattr(s, "gameplay_combat_state", None)
            with s.flow_lock:
                inventory = s.gameplay_inventory
            resource = None
            if combat is not None:
                with combat.lock:
                    pool = combat.player_resource.get(int(actor_id))
                    if pool is not None:
                        resource = max(0.0, float(pool[0]))
            if resource is None:
                resource = max(
                    0.0,
                    float(getattr(inventory, "secondary_resource", 0.0)),
                )
            presence_callback(
                s,
                (
                    "player_vitals",
                    int(actor_id),
                    int(current_health),
                    int(maximum_health),
                    resource,
                ),
            )

    @staticmethod
    def _apply_player_damage_healing(
            s: Session, resolutions, *, label: str) -> int:
        """Apply database-authored LifeLeech for authoritative damage."""

        resolutions = tuple(resolutions)
        combat = s.gameplay_combat_state
        character = s.gameplay_character
        inventory = s.gameplay_inventory
        if combat is None or character is None or inventory is None:
            return 0
        if any(
            int(getattr(resolution, "damage", 0)) > 0
            for resolution in resolutions
        ):
            CharacterService._cancel_respawn_protection(s)
        stats = calculate_player_combat_stats(
            combat.encounter.static_database_path,
            cache_owner=s,
            class_name=CLASS_NAMES.get(int(character.class_id), "mage"),
            level=max(1, int(character.level)),
            inventory=inventory,
            modifier_sources=(
                CharacterService._active_skill_modifier_sources(s)
            ),
        )
        recovered_request = 0
        for resolution in resolutions:
            if int(getattr(resolution, "damage", 0)) <= 0:
                continue
            geometry = combat._load_player_skill_geometry(
                int(getattr(resolution, "skill_index", -1))
            )
            if geometry is None:
                continue
            # Autonomous summon resolutions carry both the minion AI's
            # attack skill and, when available, the player's summon skill.
            # Prefer the captured source index so an already-fired attack
            # still receives its owner talent after the summon expires.
            attacker_actor_id = int(
                getattr(resolution, "attacker_actor_id", 0) or 0
            )
            source_actor_id = int(
                getattr(resolution, "source_actor_id", 0)
                or getattr(resolution, "attacker_actor_id", 0)
                or 0
            )
            life_leech_skill_index = getattr(
                resolution, "life_leech_skill_index", None
            )
            if life_leech_skill_index is not None:
                summon_geometry = combat._load_player_skill_geometry(
                    int(life_leech_skill_index)
                )
                if summon_geometry is not None:
                    geometry = summon_geometry
            elif attacker_actor_id and attacker_actor_id != source_actor_id:
                with combat.lock:
                    summon = combat.player_summons.get(attacker_actor_id)
                    summon_belongs_to_owner = (
                        summon is not None
                        and int(summon.owner_actor_id) == source_actor_id
                    )
                if summon_belongs_to_owner:
                    summon_geometry = combat._load_player_skill_geometry(
                        int(summon.definition.skill_index)
                    )
                    if summon_geometry is not None:
                        geometry = summon_geometry
            fraction = stats.life_leech_fraction(
                geometry.resource_id, geometry.groups
            )
            if fraction <= 0.0:
                continue
            recovered_request += max(
                0, int(round(int(resolution.damage) * fraction))
            )
        if recovered_request <= 0:
            return 0
        actor_id = (
            (
                s.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(character.character_id)
            )
            if s.gameplay_presence_callback is not None
            else combat.player_actor_id
        )
        with combat.lock:
            current, maximum, recovered = combat.heal_player_amount(
                actor_id, recovered_request
            )
        if recovered <= 0:
            return 0
        with s.flow_lock:
            inventory.health_points = float(current)
            server_tick = max(
                int(s.gameplay_chase_server_tick),
                int(s.gameplay_last_heal_server_tick) + 1,
            ) & 0xFFFFFFFF
            s.gameplay_last_heal_server_tick = server_tick
        CharacterService._send_player_heal_transition(
            s,
            current_health=current,
            maximum_health=maximum,
            recovered=recovered,
            server_tick=server_tick,
            label=label,
        )
        return recovered

    @staticmethod
    def _apply_player_kill_healing(
            s: Session, resolutions, *, label: str) -> int:
        """Restore the health that ``On:Kill`` talents grant per final blow."""

        kills = sum(
            1 for resolution in tuple(resolutions)
            if bool(getattr(resolution, "killed", False))
        )
        combat = getattr(s, "gameplay_combat_state", None)
        character = getattr(s, "gameplay_character", None)
        inventory = getattr(s, "gameplay_inventory", None)
        if kills <= 0 or combat is None or character is None or inventory is None:
            return 0
        path = combat.encounter.static_database_path
        programs = _kill_heal_programs(str(path))
        if not programs:
            return 0
        sources = CharacterService._active_skill_modifier_sources(s)
        hosted = [
            rule
            for source in sources
            for rule in programs.get(int(getattr(source, "effect_id", -1)), ())
        ]
        if not hosted:
            return 0
        from dso_server.gameplay.minion_auras import owner_actor_variable

        catalog = load_status_modifier_catalog(path)
        per_kill = 0.0
        for chance, amounts, bindings in hosted:
            if chance < 1.0:
                continue        # every authored kill heal is C:1.0
            values = [0.0] * (max((index for index, _ in bindings), default=-1) + 1)
            for index, binding in bindings:
                literal = resolve_modifier_value(binding)
                values[index] = (
                    literal if literal is not None
                    else owner_actor_variable(combat, sources, binding)
                )
            for amount in amounts:
                resolved = resolve_modifier_value(
                    amount, values=values, actor_variables=catalog.actor_variables,
                )
                per_kill += max(0.0, float(resolved or 0.0))
        recovered_request = int(round(per_kill * kills))
        if recovered_request <= 0:
            return 0
        actor_id = (
            (
                s.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(character.character_id)
            )
            if s.gameplay_presence_callback is not None
            else combat.player_actor_id
        )
        with combat.lock:
            current, maximum, recovered = combat.heal_player_amount(
                actor_id, recovered_request
            )
        if recovered <= 0:
            return 0
        with s.flow_lock:
            inventory.health_points = float(current)
            server_tick = max(
                int(s.gameplay_chase_server_tick),
                int(s.gameplay_last_heal_server_tick) + 1,
            ) & 0xFFFFFFFF
            s.gameplay_last_heal_server_tick = server_tick
        CharacterService._send_player_heal_transition(
            s,
            current_health=current,
            maximum_health=maximum,
            recovered=recovered,
            server_tick=server_tick,
            label=label,
        )
        return recovered

    @staticmethod
    def _apply_player_instant_status_healing(s: Session, definitions) -> int:
        """Apply zero-duration self-heals from skill-triggered effects."""

        combat = getattr(s, "gameplay_combat_state", None)
        character = getattr(s, "gameplay_character", None)
        inventory = getattr(s, "gameplay_inventory", None)
        if combat is None or character is None or inventory is None:
            return 0
        candidates = tuple(
            definition for definition in definitions
            if int(getattr(definition, "duration_ticks", 0)) <= 0
            and "currhealthpoints" in getattr(
                definition, "modifier_kinds", ()
            )
        )
        if not candidates:
            return 0
        actor_id = int(
            (
                getattr(s, "gameplay_remote_actor_id", 0)
                or CharacterService._remote_actor_id(character.character_id)
            )
            if s.gameplay_presence_callback is not None
            else combat.player_actor_id
        )
        with combat.lock:
            health = combat.player_health.get(actor_id)
            if health is None or health[0] <= 0:
                return 0
            previous, maximum = int(health[0]), int(health[1])
            for definition in candidates:
                _interval, tick_program, start_program = (
                    combat._status_effect_runtime_program(
                        int(definition.effect_id)
                    )
                )
                program = start_program
                if definition.duration_ticks <= 0 and not any(
                    instruction.partition(":")[0].strip().casefold()
                    == "currhealthpoints"
                    for instruction in str(start_program).split(";")
                ):
                    program = tick_program
                for raw_instruction in str(program).split(";"):
                    kind, separator, raw_arguments = raw_instruction.partition(":")
                    if not separator or kind.strip().casefold() != "currhealthpoints":
                        continue
                    arguments = tuple(
                        value.strip() for value in raw_arguments.split(",")
                    )
                    if not arguments:
                        continue
                    amount = combat._modifier_amount(
                        None, arguments[0], tuple(definition.values)
                    )
                    if amount is None or amount <= 0:
                        continue
                    relative = any(
                        value.casefold() == "relative"
                        for value in arguments[1:]
                    )
                    recovery = (
                        round(maximum * float(amount))
                        if relative else round(float(amount))
                    )
                    if recovery > 0:
                        combat.heal_player_amount(actor_id, recovery)
            current = int(combat.player_health[actor_id][0])
            recovered = current - previous
        if recovered <= 0:
            return 0
        server_tick = max(
            int(s.gameplay_chase_server_tick),
            int(s.gameplay_last_heal_server_tick) + 1,
        ) & 0xFFFFFFFF
        with s.flow_lock:
            if s.gameplay_inventory is not inventory:
                return 0
            inventory.health_points = float(current)
            s.gameplay_last_heal_server_tick = server_tick
        CharacterService._send_player_heal_transition(
            s,
            current_health=current,
            maximum_health=maximum,
            recovered=recovered,
            server_tick=server_tick,
            label="player-skill-instant-heal",
        )
        return recovered

    @staticmethod
    def _combat_commands_for_resolution(resolution):
        commands = []
        # Status-only skills (for example mage ``frostwind``) deliberately
        # resolve a target transaction with zero authored damage so their
        # victim effects can still be applied. A zero-valued Hit command is
        # not a harmless envelope: the client renders it as floating ``0``
        # combat text. Keep genuine zero-damage blocks, where the Hit flags
        # carry player-visible feedback, but let pure effect applications be
        # represented only by their StatusEffect commands below.
        if (
            int(getattr(resolution, "damage", 0)) > 0
            or bool(getattr(resolution, "blocked", False))
            or bool(getattr(resolution, "damage_immune", False))
            or bool(getattr(resolution, "killed", False))
            or bool(getattr(resolution, "health_changed", False))
        ):
            health_changed = bool(
                getattr(resolution, "health_changed", False)
            )
            resolution_damage = int(getattr(resolution, "damage", 0))
            summon_hit = getattr(
                resolution, "life_leech_skill_index", None
            ) is not None
            hit_source_actor_id = (
                0
                if health_changed
                else (
                    resolution.source_actor_id
                    if resolution.source_actor_id is not None
                    else resolution.attacker_actor_id
                )
            )
            hit_attacker_actor_id = (
                0 if health_changed else int(resolution.attacker_actor_id)
            )
            if resolution_damage > 0 and summon_hit:
                # R225 classifies outgoing damage text from Hit +0x5c. A
                # summon's actor is not the local player, so attribute this
                # Hit to its owner for the client's damage-text path. Keep the
                # source as the owner too, but leave impact_strength at zero:
                # a positive value creates a separate AddCombatValue at +0x60
                # (which looked like a heal on the dwarf in-game).
                hit_attacker_actor_id = int(hit_source_actor_id)
            hit_tags = () if health_changed else getattr(
                resolution, "hit_tags", ()
            )
            hit_damage_type = _wire_hit_damage_type(hit_tags)
            if os.getenv("DSO_HIT_TRACE", "").strip().casefold() in {
                "1", "true", "yes", "on",
            }:
                # Every hit that reaches a player goes through here. Set
                # DSO_HIT_TRACE=1 to see which packet could flash the local
                # character, including hits the pool republish does not own.
                print(
                    f"[Combat] player-hit target={resolution.target_actor_id} "
                    f"attacker={resolution.attacker_actor_id} "
                    f"damage={int(getattr(resolution, 'damage', 0))} "
                    f"tags={getattr(resolution, 'hit_tags', ())} "
                    f"wire_attacker={hit_attacker_actor_id} "
                    f"wire_source={hit_source_actor_id} wire_impact=0.0 "
                    f"wire_damage_type={hit_damage_type} "
                    f"skill_index={int(getattr(resolution, 'skill_index', 0))} "
                    f"cast_id={int(getattr(resolution, 'cast_id', 0))} "
                    f"location_aura_hit={bool(getattr(resolution, 'location_aura_hit', False))} "
                    f"periodic={bool(getattr(resolution, 'periodic_damage', False))} "
                    f"hp={resolution.current_health}/{resolution.maximum_health} "
                    f"killed={bool(getattr(resolution, 'killed', False))} "
                    f"tick={resolution.server_tick}"
                )
            commands.append(HitServerCommand(
                Hit(
                    server_tick=resolution.server_tick,
                    hit_tags=hit_tags,
                    field_48=bool(getattr(resolution, "blocked", False)),
                    # +0x49 is CriticalHit in the client handler, not a
                    # killed flag. Death is represented by KillCommand.
                    field_49=bool(resolution.critical_hit),
                    current_health=resolution.current_health,
                    maximum_health=resolution.maximum_health,
                    absorbed_damage=0,
                    shield_damage=0,
                    damage=(
                        0 if health_changed
                        else _wire_uint32(resolution.damage)
                    ),
                    damage_type=hit_damage_type,
                    attacker_actor_id=hit_attacker_actor_id,
                    source_actor_id=hit_source_actor_id,
                    skill_id=0,
                    impact_strength=0.0,
                    # In the release225 Hit handler, +0x6c is damage immunity
                    # (DamageImmunitySelf / DamageImmunityOther -> "Bağışık").
                    # Only set it when the target actually has damage immunity.
                    field_80=bool(getattr(resolution, "damage_immune", False)),
                    field_81=False,
                    combat_text_type=(
                        "" if health_changed else (
                            _combat_text_type(
                                resolution.hit_tags,
                                periodic_damage=bool(
                                    resolution.periodic_damage
                                ),
                            ) if not bool(
                                getattr(resolution, "damage_immune", False)
                            ) else "DamageImmunityOther"
                        )
                    ),
                ),
                resolution.target_actor_id,
            ))
        if resolution.killed:
            commands.append(
                KillServerCommand(
                    Kill(
                        server_tick=resolution.server_tick,
                        hit_tags=resolution.hit_tags,
                        animation_time=getattr(resolution, "corpse_lifetime_ticks", 300),
                        field_4c=0,
                        killer_actor_id=resolution.attacker_actor_id,
                        position=resolution.position,
                        # Retail's lethal BulletSkill response uses zero here;
                        # the cast itself already identifies the skill index.
                        skill_id=0,
                        projectile_id=0xFFFFFFFF,
                        field_78=False,
                    ),
                    resolution.target_actor_id,
                )
            )
        return tuple(commands)

    @staticmethod
    def _combat_batch_for_resolution(resolution):
        """Compatibility wrapper for callers constructing one result."""

        return CombatBatch(
            CharacterService._combat_commands_for_resolution(resolution)
        )

    @staticmethod
    def _combat_batches_for_resolutions(
            resolutions, status_command_groups=None):
        """Pack retail Hit -> StatusEffect -> Kill transactions.

        A target transaction is indivisible even when it exceeds the ordinary
        command budget. RakNet may fragment that application message, but no
        unrelated reliable packet can be ordered between its hit result,
        effect reconciliation, and death transition.
        """

        resolutions = tuple(resolutions)
        if status_command_groups is None:
            status_command_groups = ((),) * len(resolutions)
        else:
            status_command_groups = tuple(status_command_groups)
        if len(status_command_groups) != len(resolutions):
            raise ValueError(
                "status command groups must align with combat resolutions"
            )
        batches = []
        buffered_commands = []
        for resolution, status_commands in zip(
                resolutions, status_command_groups):
            combat_commands = CharacterService._combat_commands_for_resolution(
                resolution
            )
            commands = (
                combat_commands[:1]
                + tuple(status_commands)
                + combat_commands[1:]
            )
            if (
                buffered_commands
                and len(buffered_commands) + len(commands)
                > COMBAT_BATCH_COMMAND_BUDGET
            ):
                batches.append(CombatBatch(tuple(buffered_commands)))
                buffered_commands = []
            buffered_commands.extend(commands)
        if buffered_commands:
            batches.append(CombatBatch(tuple(buffered_commands)))
        return tuple(batches)

    @staticmethod
    def _socketed_item_set_evaluation(s: Session):
        """The set evaluation with the zero-chance rules jewels enable.

        ``item_set_procs.with_socket_overrides`` keeps set-program bookkeeping
        aligned with the modified skill column.
        """

        return with_set_socket_overrides(
            getattr(s, "gameplay_item_set_evaluation", None),
            getattr(
                getattr(s, "gameplay_socket_effect_evaluation", None),
                "cast_rules", (),
            ),
        )

    @staticmethod
    def _item_set_procs_for_skill(s: Session, skill_index: int) -> dict:
        """Resolve this session's set procs for one cast skill, by target."""

        evaluation = CharacterService._socketed_item_set_evaluation(s)
        combat_state = getattr(s, "gameplay_combat_state", None)
        if evaluation is None or combat_state is None:
            return {}
        if not collect_set_proc_rules(evaluation):
            return {}
        database_path = getattr(
            getattr(combat_state, "encounter", None),
            "static_database_path",
            None,
        )
        if database_path is None:
            return {}
        geometry = combat_state._load_player_skill_geometry(int(skill_index))
        if geometry is None:
            return {}
        try:
            return resolve_set_procs_for_cast(
                evaluation,
                database_path,
                skill_id=geometry.resource_id,
                skill_groups=tuple(geometry.groups),
                loader=LocalCombatState._load_victim_status_effects,
                user_loader=_load_caster_status_effects,
                owner_loader=_load_caster_aura_owner_effects,
                column_effects=tuple(geometry.user_status_effects),
            )
        except Exception as exc:          # data-driven; never break combat
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] item-set proc resolution failed "
                f"for skill {skill_index}: {type(exc).__name__}: {exc}"
            )
            return {}

    @staticmethod
    def _item_set_trigger_effects(s: Session, trigger: str) -> tuple:
        """Resolve equipped and Wisdom talent effects for an event.

        Socket triggers have their own indexed dispatcher below.  Item-set
        programs share the combat event vocabulary and are resolved here from
        the active set evaluation instead of being limited to hit/kill.
        """

        evaluation = getattr(s, "gameplay_item_set_evaluation", None)
        combat_state = getattr(s, "gameplay_combat_state", None)
        if combat_state is None:
            return ()
        database_path = getattr(
            getattr(combat_state, "encounter", None),
            "static_database_path",
            None,
        )
        if database_path is None:
            return ()
        try:
            from dso_server.services.item_set_events import (
                active_item_set_evaluation,
                active_wisdom_talent_evaluation,
            )
            result = []
            if evaluation is not None:
                evaluation = active_item_set_evaluation(
                    s, evaluation, database_path,
                )
                result.extend(resolve_set_trigger_effects(
                    evaluation,
                    database_path,
                    trigger=trigger,
                    loader=LocalCombatState._load_victim_status_effects,
                ))
            wisdom_evaluation = active_wisdom_talent_evaluation(
                s, database_path,
            )
            if wisdom_evaluation is not None:
                wisdom_definitions = resolve_set_trigger_effects(
                    wisdom_evaluation,
                    database_path,
                    trigger=trigger,
                    loader=LocalCombatState._load_victim_status_effects,
                )
                if str(trigger).casefold() == "nohealth":
                    # Lethal hits still dispatch nohealth during the 300 s
                    # server cooldown. The client evaluates this authored
                    # child on its own, so filter just Second Chance's
                    # animation/effect while preserving other nohealth procs.
                    try:
                        _trigger_effect_id, cooldown_effect_id = (
                            _second_chance_effect_ids(str(database_path))
                        )
                        cooldown_active = (
                            int(cooldown_effect_id)
                            in CharacterService._active_status_effect_ids(s)
                        )
                    except (
                        AttributeError, OSError, sqlite3.Error, TypeError,
                        ValueError,
                    ):
                        cooldown_active = False
                    if cooldown_active:
                        wisdom_definitions = tuple(
                            definition
                            for definition in wisdom_definitions
                            if str(
                                getattr(definition, "resource_id", "")
                            ).casefold()
                            != SECOND_CHANCE_EVENT_EFFECT_RESOURCE_ID.casefold()
                        )
                result.extend(wisdom_definitions)
            return tuple(result)
        except Exception as exc:          # data-driven; never break combat
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] item-set {trigger} trigger "
                f"resolution failed: {type(exc).__name__}: {exc}"
            )
            return ()

    @staticmethod
    def _item_set_user_proc_effects(
            s: Session, skill_index: int, *, triggers=("hit",)) -> tuple:
        """Caster-targeted (`addUE`/`modUE`) set procs for one cast.

        Rules split by authored trigger the same way the skill's own user
        column does: ``skillstart`` lands when the cast goes out, ``hit`` and
        the event triggers wait for a resolution. The impact path passes every
        trigger its batch satisfied at once so the rules are resolved once per
        skill rather than once per trigger.
        """

        wanted = {str(trigger).strip().casefold() for trigger in triggers}
        return tuple(
            definition
            for definition in CharacterService._item_set_procs_for_skill(
                s, skill_index
            ).get("user", ())
            if str(definition.trigger or "").casefold() in wanted
        )

    @staticmethod
    def _item_set_proc_effects(s: Session, resolutions) -> dict:
        """Item-set ``SkillStatusEffect`` procs for the skills being resolved.

        ``ItemSetEvaluation.skill_effect_rules`` was parsed but never read, so
        every "when you hit with X, apply Y" set bonus did nothing. Rolling the
        proc once per skill index -- rather than once per resolution -- keeps a
        multi-target cast from rolling the same bonus separately for every
        enemy it clips, which is what the authored chances assume.

        Returns ``{skill_index: (definition, ...)}`` for victim-targeted procs.
        """

        by_skill: dict[int, tuple] = {}
        for skill_index in {int(r.skill_index) for r in resolutions}:
            victim = CharacterService._item_set_procs_for_skill(
                s, skill_index
            ).get("victim", ())
            if victim:
                by_skill[skill_index] = victim
        return by_skill

    @staticmethod
    def _advance_status_effect_instance(
            s: Session, cache: dict, key: tuple[int, int], definition, *,
            actor_id: int, source_actor_id: int, server_tick: int,
            applied_at: float, position=None, yaw: float = 0.0):
        """Create one retail effect replacement and its prior-id cleanup.

        ``has_details`` selects construction in the reversed client handler.
        Consequently, sending another detailed record with the same instance
        id is a duplicate ADD, not a refresh. Retail allocates a fresh id for
        every application, then removes the superseded detailed instance with
        a no-details record. ``field_18`` is a monotonically increasing,
        zero-based occurrence for a running resource. It advances on every
        replacement, including resources whose authored ``MaxStackSize`` is
        one. Retail relies on that occurrence to distinguish the new detailed
        ADD from the old cleanup; resetting it to zero makes the client reject
        the replacement and the cleanup then removes the only visible effect.
        """

        duration = max(0, int(definition.duration_ticks))
        running = cache.get(key)
        previous = None
        if running is not None:
            previous, expires_at = running
            if float(expires_at) <= float(applied_at):
                cache.pop(key, None)
                previous = None

        stack_index = (
            int(previous.field_18) + 1
            if previous is not None else 0
        )
        causer_stack = str(getattr(definition, "effect_hosts", "")).casefold() == "causer"
        if causer_stack:
            # The combat state owns minion hit stacks; every viewer receives
            # the same occurrence, even after joining an already-hot minion.
            # ClientActorStatusEffectModule::AddEffect rejects explicit stack
            # indices >= MaxStackSize. Hit occurrences may keep increasing;
            # the authored minion stack index must remain bounded.
            stack_index = min(
                max(1, int(definition.max_stack_size)),
                max(1, int(getattr(definition, "stack_count", 1))),
            ) - 1
        instance_id = int(s.gameplay_next_status_effect_instance_id)
        s.gameplay_next_status_effect_instance_id += 1
        start_tick = int(server_tick) & 0xFFFFFFFF
        if causer_stack and previous is not None and stack_index == previous.field_18:
            # At the authored cap there is no new stack. Native no-details
            # field_25 refreshes the existing instance; another ADD followed
            # by cleanup can delete the capped effect when ADD is rejected.
            refreshed = replace(
                previous,
                field_08=start_tick,
                field_0c=(start_tick + duration) & 0xFFFFFFFF,
                field_10=duration,
                field_25=True,
                has_details=False,
                values=(),
            )
            cache[key] = (
                replace(refreshed, field_25=False, has_details=True, values=tuple(definition.values)),
                float(applied_at) + duration / float(SERVER_TICKS_PER_SECOND),
            )
            return refreshed, None, False
        has_aura_shape = bool(
            definition.aura_radius > 0.0
            and definition.aura_height > 0.0
            and position is not None
        )
        created = StatusEffectEntry(
            effect_id=int(definition.effect_id),
            field_04=instance_id,
            field_0c=(start_tick + duration) & 0xFFFFFFFF,
            field_14=SERVER_TICKS_PER_SECOND if duration else 0,
            field_08=start_tick,
            field_18=stack_index,
            field_10=duration,
            field_1c=PLAYER_LEVEL_CAP,
            field_20=int(source_actor_id),
            # A detailed record is the create branch. Retail leaves field_25
            # false in every captured detailed combat entry.
            field_25=False,
            # Retail marks every positive running-resource occurrence as a
            # counted replacement, including effects authored with
            # MaxStackSize=1.  Omitting this bit makes the client reject the
            # detailed replacement as already present; the following stale-id
            # cleanup then removes the only visible effect.
            field_26=bool(stack_index > 0),
            field_39=False,
            has_details=True,
            values=tuple(definition.values),
            field_38=False,
            field_3c=2 if has_aura_shape else 0xFF,
            shape_values=(
                (
                    float(definition.aura_radius),
                    float(definition.aura_height),
                    float(yaw),
                    *(float(value) for value in position),
                )
                if has_aura_shape else ()
            ),
        )
        removed = (
            replace(
                previous,
                field_0c=(start_tick + duration) & 0xFFFFFFFF,
                field_14=SERVER_TICKS_PER_SECOND if duration else 0,
                field_08=start_tick,
                field_10=duration,
                field_20=int(source_actor_id),
                field_25=False,
                # Cleanup retires this instance without changing the
                # occurrence count owned by the replacement.
                field_26=False,
                field_39=False,
                has_details=False,
                values=(),
                field_38=False,
                field_3c=0xFF,
                shape_values=(),
            )
            if previous is not None else None
        )

        threshold = max(0, int(definition.max_stack_size) - 1)
        crossed_consuming_threshold = bool(
            getattr(definition, "consume_on_max_stack", False)
            and stack_index == threshold
        )
        if crossed_consuming_threshold:
            # The client's authored max-stack child stops this parent. The
            # newly-created edge instance is consumed client-side; retaining
            # it here would make the next server application continue a dead
            # generation rather than start again at zero.
            cache.pop(key, None)
        else:
            cache[key] = (
                created,
                float(applied_at)
                + duration / float(SERVER_TICKS_PER_SECOND),
            )
        return created, removed, crossed_consuming_threshold

    @staticmethod
    def _victim_effect_command_transactions(
            s: Session, resolutions, *, include_item_set_procs=True,
            schedule_player_expiries: bool = False):
        """Build one status-command group for each damage resolution.

        Detailed creates are deliberately one-entry commands. Superseded ids
        are collected into a separate no-details removal command, matching all
        captured retail combat batches and preventing duplicate actor effects.
        """

        resolutions = tuple(resolutions)
        if VICTIM_STATUS_EFFECTS_DISABLED or STATUS_EFFECTS_DISABLED:
            # Bisection: Hit/Kill still resolve, only the effect commands that
            # drive client-side crowd control are withheld.
            return ((),) * len(resolutions)
        now = time.perf_counter()
        transactions = []
        combat = getattr(s, "gameplay_combat_state", None)
        path = getattr(getattr(combat, "encounter", None), "static_database_path", DEFAULT_STATIC_DB_PATH)
        cooldown_catalog = (
            load_status_modifier_catalog(path)
            if any(
                int(resolution.target_actor_id) == LOCAL_PLAYER_ACTOR_ID
                and any(
                    definition.modifier_kinds & {"activecooldown", "actorcooldownreset"}
                    for definition in resolution.victim_status_effects
                )
                for resolution in resolutions
            ) else None
        )
        retired_expiry_timers = []
        scheduled_player_expiries = []
        with s.flow_lock:
            cache = s.gameplay_victim_status_effect_instances
            expiry_timers = s.gameplay_projectile_timers
            own_actor_ids = {
                LOCAL_PLAYER_ACTOR_ID, _player_world_actor_id(s),
            }
            consumed_this_batch = set()
            # One cast advances a victim's stack once per effect, however many
            # of its impacts clip the same actor. The occurrence this sends is
            # what the client counts towards `MaxStackSize`, and it derives the
            # authored max-stack child from it locally -- for `debuff_cc_frost`
            # that child is the freeze, `ActorFeature:off,Movement,
            # RegularSkills`. Advancing per impact let a single 12-impact cast
            # push a monster twelve stacks closer to being disabled, which is
            # how ordinary spam reached a threshold meant for dedicated
            # stacking. This is the same "once per cast, not once per
            # resolution" rule the item-set procs already use.
            advanced_this_batch = set()
            cast_applications = getattr(s, 'gameplay_effect_cast_applications', None)
            if cast_applications is None:
                cast_applications = s.gameplay_effect_cast_applications = {}
            if len(cast_applications) > 16384:
                s.gameplay_effect_cast_applications = cast_applications = {
                    key: stamp for key, stamp in list(cast_applications.items())[-16384:]
                    if now - stamp < 120.0}
            for key, (_entry, expires_at) in list(cache.items()):
                if float(expires_at) <= now:
                    expired_entry, _ = cache.pop(key, None)
                    if schedule_player_expiries and expired_entry is not None:
                        for prefix in (
                            "victim-status-expire",
                            "victim-status-damage",
                        ):
                            timer_key = (
                                prefix, int(key[0]), int(key[1]),
                                int(expired_entry.field_04),
                            )
                            timer = expiry_timers.pop(timer_key, None)
                            if timer is not None:
                                retired_expiry_timers.append(timer)
            # A hit carries exactly the effects its caster resolved: the
            # caster's set rules are already in the skill's victim column
            # (item_set_procs.build_definitions).  Deriving procs here from
            # ``s`` re-rolled them and, for every other viewer of the hit,
            # added that viewer's own equipment.  ``include_item_set_procs``
            # is kept for callers and no longer adds anything.
            proc_effects = {}
            for resolution in resolutions:
                target_actor_id = int(resolution.target_actor_id)
                source_actor_id = int(
                    resolution.source_actor_id
                    if resolution.source_actor_id is not None
                    else resolution.attacker_actor_id
                )
                effect_source_actor_id = source_actor_id
                combat_state = getattr(s, "gameplay_combat_state", None)
                if (
                    combat_state is not None
                    and int(resolution.attacker_actor_id)
                    in getattr(combat_state, "player_summons", {})
                ):
                    # A mercenary's hit effects must name the mercenary as
                    # their causer so authored AuraTargets:Minion effects
                    # resolve to that actor. Keep the player as the damage,
                    # loot, and life-leech owner above.
                    effect_source_actor_id = int(
                        resolution.attacker_actor_id
                    )
                definitions = (
                    ()
                    if bool(getattr(resolution, "damage_immune", False))
                    else tuple(resolution.victim_status_effects) + tuple(
                        proc_effects.get(int(resolution.skill_index), ())
                    )
                )
                # ``EffectHosts:Causer`` is hosted by whoever caused the hit,
                # never by its victim (the minion path already keeps them on
                # the minion); the caster's own session applies them, see
                # _apply_caster_hosted_hit_effects.
                definitions = tuple(
                    definition for definition in definitions
                    if str(getattr(definition, "effect_hosts", "")).casefold()
                    not in {"causer", "causercheckimmunity"}
                )
                commands = []
                removals = []
                # Copies authored inside one application stack: Jewel of
                # Glory's explosion lists debuff_dot_burn three times ("3
                # stacks of Burning"). Only later impacts of the cast wait.
                advanced_here, stamped_here = set(), []
                for definition in definitions:
                    instant = int(definition.duration_ticks) <= 0
                    cooldown_phase = (
                        cooldown_modifier_phase(
                            definition.effect_id, cooldown_catalog, instant=True,
                        )
                        if instant and cooldown_catalog is not None else None
                    )
                    instant_cooldown = instant and cooldown_phase is not None
                    if instant and not instant_cooldown:
                        continue
                    key = (target_actor_id, int(definition.effect_id))
                    cast_id = int(getattr(resolution, 'cast_id', 0))
                    cast_key = (source_actor_id, cast_id, *key)
                    if cast_id and now - cast_applications.get(cast_key, float('-inf')) < 120.0:
                        continue
                    if key in consumed_this_batch:
                        continue
                    if key in advanced_this_batch:
                        # An earlier impact of this same cast already applied
                        # it to this actor. Re-sending would be a duplicate
                        # detailed ADD carrying an instance id the client
                        # already holds, which it rejects outright -- the
                        # "Effect already present!" storm in the client log.
                        continue
                    created, removed, consumed = (
                        CharacterService._advance_status_effect_instance(
                            s,
                            cache,
                            key,
                            definition,
                            actor_id=target_actor_id,
                            source_actor_id=effect_source_actor_id,
                            server_tick=int(resolution.server_tick),
                            applied_at=now,
                        )
                    )
                    if target_actor_id == LOCAL_PLAYER_ACTOR_ID and cooldown_catalog is not None:
                        apply_skill_cooldown_effect_locked(
                            s, created, path, now=now, phase=cooldown_phase,
                            catalog=cooldown_catalog,
                        )
                    if instant_cooldown:
                        cache.pop(key, None)
                    advanced_here.add(key)
                    if cast_id:
                        stamped_here.append(cast_key)
                    commands.append(
                        StatusEffectServerCommand(
                            StatusEffect(False, (created,)),
                            target_actor_id,
                        )
                    )
                    if removed is not None:
                        removals.append(removed)
                        if schedule_player_expiries:
                            for prefix in (
                                "victim-status-expire",
                                "victim-status-damage",
                            ):
                                previous_timer_key = (
                                    prefix, target_actor_id,
                                    int(definition.effect_id),
                                    int(removed.field_04),
                                )
                                previous_timer = expiry_timers.pop(
                                    previous_timer_key, None
                                )
                                if previous_timer is not None:
                                    retired_expiry_timers.append(previous_timer)
                    if (
                        schedule_player_expiries
                        and target_actor_id in own_actor_ids
                        and int(definition.duration_ticks) > 0
                        and not consumed
                    ):
                        running = cache.get(key)
                        if (
                            running is not None
                            and int(running[0].field_04) == int(created.field_04)
                            and running[1] is not None
                        ):
                            scheduled_player_expiries.append((
                                target_actor_id, int(definition.effect_id),
                                running[0], float(running[1]),
                            ))
                    if consumed:
                        consumed_this_batch.add(key)
                advanced_this_batch.update(advanced_here)
                for cast_key in stamped_here:
                    cast_applications[cast_key] = now
                if removals:
                    commands.append(
                        StatusEffectServerCommand(
                            StatusEffect(False, tuple(removals)),
                            target_actor_id,
                        )
                    )
                transactions.append(tuple(commands))
                if resolution.killed:
                    for key in tuple(cache):
                        if int(key[0]) == target_actor_id:
                            removed_entry, _ = cache.pop(key, None)
                            if schedule_player_expiries and removed_entry is not None:
                                for prefix in (
                                    "victim-status-expire",
                                    "victim-status-damage",
                                ):
                                    timer_key = (
                                        prefix, int(key[0]), int(key[1]),
                                        int(removed_entry.field_04),
                                    )
                                    timer = expiry_timers.pop(timer_key, None)
                                    if timer is not None:
                                        retired_expiry_timers.append(timer)
        for timer in retired_expiry_timers:
            timer.cancel()
        for actor_id, effect_id, entry, expires_at in scheduled_player_expiries:
            CharacterService._schedule_victim_status_expiry(
                s, actor_id, effect_id, entry, expires_at,
            )
        return tuple(transactions)

    @staticmethod
    def _send_combat_resolutions(
            s: Session, resolutions, *, label: str,
            packet_cache: dict | None = None,
            include_item_set_procs: bool = True) -> tuple:
        """Advance viewer state and send one ordered combat transaction.

        The packet cache is deliberately caller-owned and short lived.  A
        multiplayer presence event can map the same immutable resolutions to
        the same actor ids for many viewers.  Reusing those raw command
        payloads avoids repeating the bit-level encoder for every peer while
        each session still allocates its own RakNet sequence/order indexes and
        retains its own reliable backlog entry.
        """

        player_actor_id = _player_world_actor_id(s)
        local_player_actor_ids = {
            LOCAL_PLAYER_ACTOR_ID,
            player_actor_id,
        }
        # Location/status AoEs can commit the player's pool at zero while an
        # upstream effect path leaves DamageResolution.killed unset. Promote
        # that terminal local-player state before evaluating death passives
        # and before building the Hit -> Kill transaction.
        normalized = []
        for resolution in tuple(resolutions):
            if (
                int(resolution.target_actor_id) in local_player_actor_ids
                and int(resolution.current_health) <= 0
                and not bool(getattr(resolution, "killed", False))
            ):
                resolution = replace(
                    resolution, current_health=0, killed=True,
                )
            normalized.append(resolution)
        resolutions, death_save_events = (
            CharacterService._rescue_wisdom_death_trigger(s, tuple(normalized))
        )
        combat = getattr(s, "gameplay_combat_state", None)
        player_ids = getattr(combat, "player_health", {})
        # Kill's historically named animation_time is the corpse lifetime.
        # Retail keeps player bodies for 2,160,000 ticks, until Revive/map
        # teardown; the short monster lifetime fades their model away.
        resolutions = tuple(
            replace(resolution, corpse_lifetime_ticks=2_160_000)
            if resolution.killed and (
                int(resolution.target_actor_id) == LOCAL_PLAYER_ACTOR_ID
                or int(resolution.target_actor_id) in player_ids
            ) else resolution
            for resolution in resolutions
        )
        if not resolutions:
            return ()
        if os.getenv("DSO_TRACE_COMBAT_RESOLUTIONS", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            for resolution in resolutions:
                if (
                    int(getattr(resolution, "damage", 0)) <= 0
                    and not bool(getattr(resolution, "killed", False))
                ):
                    continue
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] combat resolution "
                    f"label={label} attacker="
                    f"{int(resolution.attacker_actor_id)} target="
                    f"{int(resolution.target_actor_id)} damage="
                    f"{int(resolution.damage)} hp="
                    f"{int(resolution.current_health)}/"
                    f"{int(resolution.maximum_health)} "
                    f"damage_type={_wire_hit_damage_type(resolution.hit_tags)} "
                    f"tags={tuple(resolution.hit_tags)} "
                    f"text={_combat_text_type(resolution.hit_tags, periodic_damage=bool(resolution.periodic_damage))!r}"
                )
        status_command_groups = (
            CharacterService._victim_effect_command_transactions(
                s, resolutions, include_item_set_procs=include_item_set_procs,
                schedule_player_expiries=True,
            )
        )
        status_command_groups = tuple(
            tuple(
                replace(command, actor_id=player_actor_id)
                if isinstance(command, StatusEffectServerCommand)
                and int(command.actor_id) == LOCAL_PLAYER_ACTOR_ID
                else command
                for command in group
            )
            for group in status_command_groups
        )
        # A combat transaction can sit in a worker queue while equipment or
        # a timed effect changes the player's maximum. Refresh its HUD pair at
        # send time, under the same lock used by resource and max-stat updates,
        # so an older Hit cannot overwrite the new quickbar value.
        with CharacterService._player_vitals_publication_lock(s):
            fresh_resolutions = []
            for resolution in resolutions:
                if int(resolution.target_actor_id) in local_player_actor_ids:
                    current, maximum = CharacterService._latest_player_vitals(
                        s,
                        player_actor_id,
                        resolution.current_health,
                        resolution.maximum_health,
                    )
                    is_lethal = bool(
                        getattr(resolution, "killed", False)
                        or int(current) <= 0
                    )
                    resolution = replace(
                        resolution,
                        current_health=(0 if is_lethal else current),
                        maximum_health=maximum,
                        killed=is_lethal,
                    )
                    # This Hit is what the client's HUD follows, so the record
                    # used to suppress a redundant republish has to follow it
                    # too.
                    _note_published_vitals(
                        s, current_health=current, maximum_health=maximum
                    )
                fresh_resolutions.append(resolution)
            resolutions = tuple(fresh_resolutions)
            batches = CharacterService._combat_batches_for_resolutions(
                resolutions, status_command_groups
            )
            combat_cache_key = ("combat-transactions", batches)
            encoded_batches = (
                packet_cache.get(combat_cache_key)
                if packet_cache is not None
                else None
            )
            if encoded_batches is None:
                encoded_batches = tuple(
                    encode_combat_batch(batch) for batch in batches
                )
                if packet_cache is not None:
                    packet_cache[combat_cache_key] = encoded_batches
            for index, packet in enumerate(encoded_batches):
                s.send_reliable_ordered(
                    packet,
                    track=True,
                    label=(
                        label
                        if len(encoded_batches) == 1
                        else (
                            f'{label}-{index + 1}-of-{len(encoded_batches)}'
                        )
                    ),
                )

        for server_tick, event_seed in death_save_events:
            CharacterService._dispatch_socket_event(
                s,
                "nohealth",
                server_tick=server_tick,
                event_seed=event_seed,
            )
        if any(
            resolution.killed
            and int(resolution.target_actor_id) in local_player_actor_ids
            for resolution in resolutions
        ):
            CharacterService._notify_player_death(s)
        CharacterService._apply_caster_hosted_hit_effects(s, resolutions)
        CharacterService._apply_receiver_hosted_hit_auras(s, resolutions)
        for resolution in resolutions:
            if (
                int(resolution.target_actor_id) in local_player_actor_ids
                and not bool(getattr(resolution, "killed", False))
            ):
                for definition in resolution.victim_status_effects:
                    CharacterService._schedule_victim_status_damage(
                        s, resolution, definition,
                    )
        return resolutions

    @staticmethod
    def _rescue_wisdom_death_trigger(s: Session, resolutions):
        """Apply the one-use Second Chance heal before publishing a death hit."""

        resolutions = tuple(resolutions)
        if not resolutions:
            return resolutions, ()
        combat = getattr(s, "gameplay_combat_state", None)
        if combat is None or STATUS_EFFECTS_DISABLED:
            return resolutions, ()
        try:
            database_path = str(combat.encounter.static_database_path)
            trigger_effect_id, cooldown_effect_id = (
                _second_chance_effect_ids(database_path)
            )
        except (AttributeError, OSError, sqlite3.Error, ValueError):
            return resolutions, ()

        local_player_actor_ids = {
            LOCAL_PLAYER_ACTOR_ID,
            _player_world_actor_id(s),
        }
        lethal_indices = tuple(
            index for index, resolution in enumerate(resolutions)
            if bool(getattr(resolution, "killed", False))
            and int(resolution.target_actor_id) in local_player_actor_ids
        )
        if not lethal_indices:
            return resolutions, ()

        with s.flow_lock:
            if getattr(s, "gameplay_death_pending", False):
                return resolutions, ()
            inventory = s.gameplay_inventory
        if inventory is None:
            return resolutions, ()

        sources = CharacterService._active_skill_modifier_sources(s)
        active_effect_ids = {
            int(source.effect_id)
            for source in sources
            if getattr(source, "effect_id", None) is not None
        }
        if (
            trigger_effect_id not in active_effect_ids
            or cooldown_effect_id in active_effect_ids
        ):
            return resolutions, ()

        catalog = load_status_modifier_catalog(database_path)
        actor_variables = dict(catalog.actor_variables)
        for source in sources:
            definition = catalog.definitions.get(
                int(getattr(source, "effect_id", -1))
            )
            if definition is None:
                continue
            stack_count = min(
                definition.max_stack_size,
                max(1, int(getattr(source, "field_18", 0)) + 1),
            )
            values = tuple(getattr(source, "values", ()))
            for modifier in definition.start_modifiers:
                arguments = modifier.arguments
                if (
                    modifier.kind.casefold() != "actorvariable"
                    or len(arguments) < 3
                ):
                    continue
                value = resolve_modifier_value(
                    arguments[0], values, actor_variables
                )
                if value is None or not math.isfinite(value):
                    continue
                value *= stack_count
                variable_id = arguments[2].split("#", 1)[0].strip().casefold()
                current = actor_variables.get(variable_id, 0.0)
                actor_variables[variable_id] = (
                    current * (1.0 + value)
                    if arguments[1].casefold() == "relative"
                    else current + value
                )
        heal_fraction = min(
            1.0, max(0.0, float(actor_variables.get("healondeath", 0.0)))
        )
        if heal_fraction <= 0.0:
            return resolutions, ()

        first_index = lethal_indices[0]
        fatal_resolution = resolutions[first_index]
        actor_id = int(fatal_resolution.target_actor_id)
        with combat.lock:
            health = combat.player_health.get(actor_id)
            if health is None:
                maximum = max(1, int(fatal_resolution.maximum_health))
                health = [0, maximum]
                combat.player_health[actor_id] = health
            maximum = max(1, int(health[1] or fatal_resolution.maximum_health))
            if int(health[0]) > 0:
                updated = list(resolutions)
                updated[first_index] = replace(
                    fatal_resolution,
                    current_health=int(health[0]),
                    maximum_health=maximum,
                    killed=False,
                    triggered_location_effects=(),
                    triggered_location_owner_actor_id=None,
                )
                return tuple(updated), ()
            restored = max(1, min(maximum, int(round(maximum * heal_fraction))))
            health[0] = restored
            if actor_id == combat.player_actor_id:
                combat.player_current_health = restored
        with s.flow_lock:
            current_inventory = s.gameplay_inventory
            if current_inventory is not None:
                current_inventory.health_points = float(restored)

        updated = list(resolutions)
        updated[first_index] = replace(
            fatal_resolution,
            current_health=restored,
            maximum_health=maximum,
            killed=False,
            triggered_location_effects=(),
            triggered_location_owner_actor_id=None,
        )
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] Second Chance saved player "
            f"actor={actor_id} hp={restored}/{maximum}"
        )
        event_seed = (
            int(fatal_resolution.attacker_actor_id)
            ^ int(fatal_resolution.skill_index)
        )
        return tuple(updated), ((int(fatal_resolution.server_tick), event_seed),)

    @staticmethod
    def _apply_receiver_hosted_hit_auras(s: Session, resolutions) -> None:
        """Explode a hit's victim-hosted aura that has no duration.

        A ``D:0`` aura in a skill's victim column is never installed as a
        status effect (``_victim_effect_command_transactions`` skips zero
        durations): the client hosts it on the victim for one application
        after its ``DE`` delay and applies its ``AuraEffectId`` children to
        the actors around it. This handles receiver-hosted effects, skill
        location blasts, and aura-delivered debuffs. Only the
        caster's own session resolves them, once.
        ``KeepOnDeath`` auras still go off when the hit was lethal.
        """

        # Periodic status ticks and damage produced by a location aura are
        # already downstream of a skill impact. Treating them as new impacts
        # re-arms the same Explosive Arrow blast on every aura transaction.
        resolutions = tuple(
            resolution for resolution in resolutions
            if not bool(getattr(resolution, "periodic_damage", False))
            and not bool(getattr(resolution, "location_aura_hit", False))
        )
        if not resolutions:
            return

        character = s.gameplay_character
        combat = s.gameplay_combat_state
        if character is None or combat is None or STATUS_EFFECTS_DISABLED:
            return
        owner_actor_id = int(
            getattr(s, "gameplay_remote_actor_id", 0)
            or CharacterService._remote_actor_id(character.character_id)
        )
        own_ids = {LOCAL_PLAYER_ACTOR_ID, owner_actor_id}
        summons = getattr(combat, "player_summons", {})
        explosions = []
        scheduled_explosion_keys = set()
        for resolution in resolutions:
            source = (
                resolution.source_actor_id
                if resolution.source_actor_id is not None
                else resolution.attacker_actor_id
            )
            target = int(resolution.target_actor_id)
            if (
                int(source) not in own_ids
                or int(resolution.attacker_actor_id) in summons
                or target in own_ids
                or target not in getattr(combat, "monsters", {})
            ):
                continue
            receiver_effects = list(resolution.victim_status_effects)
            geometry = None
            skill_index = int(getattr(resolution, "skill_index", -1))
            if skill_index >= 0:
                geometry = combat._load_player_skill_geometry(skill_index)
                if (
                    geometry is not None
                    and str(geometry.skill_type).casefold().startswith(
                        "ranged"
                    )
                ):
                    active_sources = CharacterService._active_skill_modifier_sources(s)
                    if active_sources:
                        geometry = combat._modified_player_skill_geometry(
                            geometry, active_sources
                        )
                if (
                    geometry is not None
                    and str(geometry.skill_type).casefold().startswith(
                        "ranged"
                    )
                    and bool(getattr(resolution, "killed", False))
                ):
                    # Kill-triggered zero-duration receiver auras are not
                    # installed on the victim. Recover a guaranteed authored
                    # kill payload from the cast geometry if an impact path
                    # omitted it from the resolution, as can happen when the
                    # victim dies before its status transaction is assembled.
                    known_effects = {
                        str(effect.resource_id).casefold()
                        for effect in receiver_effects
                    }
                    for effect in geometry.victim_status_effects:
                        if (
                            str(effect.resource_id).casefold()
                            in known_effects
                            or str(effect.trigger).casefold() != "kill"
                            or float(effect.chance) < 1.0 - 1e-9
                            or int(effect.duration_ticks) > 0
                            or float(getattr(effect, "aura_radius", 0.0))
                            <= 0.0
                            or not combat._effect_applies(
                                effect,
                                cast_id=int(
                                    getattr(resolution, "cast_id", 0)
                                ),
                                killed=True,
                                critical_hit=bool(
                                    getattr(resolution, "critical_hit", False)
                                ),
                            )
                        ):
                            continue
                        receiver_effects.append(effect)
                        known_effects.add(
                            str(effect.resource_id).casefold()
                        )
            for definition in receiver_effects:
                if (
                    bool(getattr(resolution, "damage_immune", False))
                    or str(getattr(definition, "effect_hosts", "")).casefold()
                    == "causer"
                    or int(definition.duration_ticks) > 0
                    or float(getattr(definition, "aura_radius", 0.0)) <= 0.0
                    or float(definition.chance) <= 0.0
                    # Relative to the hosting monster: itself and its allies,
                    # the caster's enemies. An Enemies aura on a monster
                    # would strike players and is not a hit payoff.
                    or not {
                        value.strip().casefold()
                        for value in str(getattr(definition, "aura_targets", "")).split(";")
                    } & {"allies", "creator"}
                ):
                    continue
                # Ice Age is an on-hit explosion centered on the frozen
                # victim. The hit may kill that host, but the explosion must
                # still resolve at its last position and damage nearby living
                # enemies. Other receiver-hosted auras keep their authored
                # KeepOnDeath behavior.
                if (
                    resolution.killed
                    and definition.resource_id.casefold()
                    != "mage_frostnova_explosion_aura"
                    and not _keeps_on_death(
                        combat.encounter.static_database_path,
                        definition.resource_id,
                    )
                ):
                    continue
                explosions.append((
                    # The host can be killed and leave the active simulation
                    # before DE elapses. Detonate at the impact snapshot, not
                    # at a later position read from the monster table.
                    definition, target, resolution,
                    tuple(resolution.position), "host"
                ))
            if (
                geometry is not None
                and str(geometry.skill_type).casefold().startswith("ranged")
            ):
                for definition in geometry.location_visual_effects:
                    target_tokens = {
                        value.strip().casefold()
                        for value in str(definition.aura_targets)
                        .replace(",", ";").split(";")
                        if value.strip()
                    }
                    if (
                        int(definition.duration_ticks) > 0
                        or float(definition.aura_radius) <= 0.0
                        or float(definition.chance) <= 0.0
                        or not target_tokens.intersection(
                            {"enemies", "allies", "creator"}
                        )
                        or not combat._effect_applies(
                            definition,
                            cast_id=int(getattr(resolution, "cast_id", 0)),
                            killed=bool(resolution.killed),
                            critical_hit=bool(resolution.critical_hit),
                        )
                    ):
                        continue
                    explosion_key = (
                        int(getattr(resolution, "cast_id", 0)),
                        str(definition.resource_id).casefold(),
                    )
                    if explosion_key in scheduled_explosion_keys:
                        continue
                    scheduled_explosion_keys.add(explosion_key)
                    explosions.append((
                        definition,
                        target,
                        resolution,
                        getattr(resolution, "impact_center", None),
                        "caster",
                    ))
        for definition, target, resolution, center_position, target_context in explosions:
            # Known projectile impact-damage auras retain one server tick of
            # DE at geometry load time. This gives the direct-hit event room
            # to dispatch before the blast while cutting the two-tick wait.
            delay_ticks = max(0, int(definition.delay_ticks))
            delay = delay_ticks / float(SERVER_TICKS_PER_SECOND)
            arguments = (s, s.gameplay_chase_generation, combat, definition, target,
                         int(resolution.server_tick) + delay_ticks,
                         int(resolution.skill_index), tuple(resolution.position),
                         center_position)
            critical_seed = int(getattr(resolution, "cast_id", 0))
            if delay <= 1e-6:
                CharacterService._explode_receiver_hosted_aura(
                    *arguments, None, None, target_context, critical_seed
                )
                continue
            expected_due_at = time.perf_counter() + delay
            with s.flow_lock:
                key = ("receiver-hosted-aura", object())
                timer = s.gameplay_deadline_timer(
                    delay, CharacterService._explode_receiver_hosted_aura,
                    args=(
                        *arguments, None, key, target_context, critical_seed,
                        expected_due_at,
                    ))
                timer.daemon = True
                s.gameplay_projectile_timers[key] = timer
            timer.start()

    @staticmethod
    def _schedule_player_projectile_death_auras(
            s: Session, pending, resolution, *, center, remaining_delay: float
    ) -> None:
        """Resolve authored BulletDeathLocationEffect auras at flight end."""

        CharacterService._schedule_player_projectile_death_auras_at_point(
            s,
            skill_index=int(pending.skill_index),
            cast_id=int(pending.cast_id),
            projectile_index=int(pending.projectile_index),
            source_actor_id=int(pending.source_actor_id),
            server_tick=int(resolution.server_tick),
            center=tuple(center),
            remaining_delay=float(remaining_delay),
            target_actor_id=int(resolution.target_actor_id),
            killed=bool(resolution.killed),
            critical_hit=bool(resolution.critical_hit),
        )

    @staticmethod
    def _schedule_player_projectile_death_auras_at_point(
            s: Session,
            *,
            skill_index: int,
            cast_id: int,
            projectile_index: int,
            source_actor_id: int,
            server_tick: int,
            center,
            remaining_delay: float,
            target_actor_id: int = 0,
            killed: bool = False,
            critical_hit: bool = False,
    ) -> None:
        """Resolve authored BulletDeathLocationEffect auras at a world point."""

        combat = s.gameplay_combat_state
        if combat is None or STATUS_EFFECTS_DISABLED:
            return
        geometry = combat._load_player_skill_geometry(int(skill_index))
        if geometry is None:
            return
        active_sources = CharacterService._active_skill_modifier_sources(s)
        if active_sources:
            geometry = combat._modified_player_skill_geometry(
                geometry, active_sources
            )
        if not geometry.bullet_death_visual_effects:
            return

        from dso_server.persistence import readonly_db
        database = readonly_db.connect(combat.encounter.static_database_path)
        for definition in geometry.bullet_death_visual_effects:
            target_tokens = {
                value.strip().casefold()
                for value in str(definition.aura_targets or "")
                .replace(",", ";").split(";")
                if value.strip()
            }
            if (
                float(definition.aura_radius) <= 0.0
                or float(definition.chance) <= 0.0
                or not target_tokens.intersection(
                    {"enemies", "allies", "creator"}
                )
                or not combat._effect_applies(
                    definition,
                    cast_id=int(cast_id) + int(projectile_index) * 257,
                    killed=bool(killed),
                    critical_hit=bool(critical_hit),
                )
            ):
                continue
            row = database.execute(
                "SELECT COALESCE(AuraEffectId, '') "
                "FROM _Template_StatusEffect WHERE Id=? COLLATE NOCASE LIMIT 1",
                (definition.resource_id,),
            ).fetchone()
            receiver_ids = {
                value.strip().casefold()
                for value in str(row[0] if row else "").split(";")
                if value.strip()
            }
            receivers = tuple(
                effect for effect in geometry.bullet_death_effects
                if effect.resource_id.casefold() in receiver_ids
            )
            if not receivers:
                continue
            delay = max(0.0, float(remaining_delay)) + (
                int(definition.delay_ticks)
                / float(SERVER_TICKS_PER_SECOND)
            )
            scheduled_tick = (
                int(server_tick)
                + round(delay * SERVER_TICKS_PER_SECOND)
            ) & 0xFFFFFFFF
            arguments = (
                s,
                s.gameplay_chase_generation,
                combat,
                definition,
                int(target_actor_id),
                scheduled_tick,
                int(skill_index),
                tuple(center),
                tuple(center),
                receivers,
            )
            critical_seed = (
                int(cast_id) + int(projectile_index) * 257
            )
            if delay <= 1e-6:
                CharacterService._explode_receiver_hosted_aura(
                    *arguments, None, "caster", critical_seed
                )
                continue
            key = (
                "projectile-death-aura",
                int(source_actor_id),
                int(cast_id),
                int(projectile_index),
                int(definition.effect_id),
            )
            expected_due_at = time.perf_counter() + delay
            with s.flow_lock:
                old_timer = s.gameplay_projectile_timers.pop(key, None)
                timer = s.gameplay_deadline_timer(
                    delay,
                    CharacterService._explode_receiver_hosted_aura,
                    args=(
                        *arguments, key, "caster", critical_seed,
                        expected_due_at,
                    ),
                )
                timer.daemon = True
                s.gameplay_projectile_timers[key] = timer
            if old_timer is not None:
                old_timer.cancel()
            timer.start()

    @staticmethod
    def _explode_receiver_hosted_aura(s: Session, generation, combat, definition,
                                      host_actor_id, server_tick, skill_index,
                                      fallback_position, center_position=None,
                                      receivers_override=None,
                                      timer_key=None,
                                      target_context="host",
                                       critical_seed=0,
                                       expected_due_at=None) -> None:
        callback_started_at = time.perf_counter()
        with s.flow_lock:
            if timer_key is not None and s.gameplay_projectile_timers.pop(timer_key, None) is None:
                return
            if (not s.connected or generation != s.gameplay_chase_generation
                    or s.gameplay_combat_state is not combat):
                return
            character = s.gameplay_character
            inventory = s.gameplay_inventory
        if expected_due_at is not None:
            latency_stats.record(
                "impact aura callback lateness",
                max(0.0, callback_started_at - float(expected_due_at)),
            )
        if character is None:
            return
        owner_actor_id = int(
            getattr(s, "gameplay_remote_actor_id", 0)
            or CharacterService._remote_actor_id(character.character_id)
        )
        from dso_server.persistence import readonly_db
        database = readonly_db.connect(combat.encounter.static_database_path)
        receivers = (
            tuple(receivers_override)
            if receivers_override is not None
            else LocalCombatState._load_location_aura_effects(
                database, ",".join((
                    definition.resource_id, "C:1.0",
                    *(
                        f"${index}:{value}"
                        for index, value in enumerate(definition.values)
                    ),
                ))
            )
        )
        if not receivers:
            return
        from dso_server.services.player_damage import player_damage_range
        active_sources = CharacterService._active_skill_modifier_sources(s)
        ammunition_types = combat._active_ammunition_types(active_sources)
        damage_range = player_damage_range(
            combat.encounter.static_database_path, s,
            active_sources,
        )
        if inventory is None:
            critical_hit_chance = 0.0
            critical_damage_multiplier = 2.0
        else:
            owner_stats = calculate_player_combat_stats(
                combat.encounter.static_database_path,
                cache_owner=s,
                class_name=CLASS_NAMES.get(
                    int(character.class_id), "mage"
                ),
                level=max(1, int(character.level)),
                inventory=inventory,
                modifier_sources=active_sources,
            )
            critical_hit_chance = float(owner_stats.critical_hit_chance)
            critical_damage_multiplier = float(
                owner_stats.critical_damage_multiplier
            )
        target_tokens = {
            token.strip().casefold()
            for token in str(definition.aura_targets or "")
            .replace(",", ";").split(";")
            if token.strip()
        }
        monster_target_tokens = (
            {"enemies"}
            if target_context == "caster"
            else {"allies", "creator"}
        )
        with combat.lock:
            # Hosted on the victim, it goes off where the victim now stands.
            centre = tuple(
                center_position
                if center_position is not None
                else combat.monster_positions.get(
                    int(host_actor_id), fallback_position
                )
            )
            resolutions = (
                combat.resolve_receiver_hosted_aura(
                    owner_actor_id, centre, definition, receivers,
                    player_damage_range=damage_range,
                    ammunition_types=ammunition_types,
                    critical_hit_chance=critical_hit_chance,
                    critical_damage_multiplier=critical_damage_multiplier,
                    critical_seed=int(critical_seed),
                    server_tick=int(server_tick),
                    skill_index=int(skill_index),
                )
                if target_tokens.intersection(monster_target_tokens)
                else ()
            )
        if expected_due_at is not None and resolutions:
            latency_stats.record(
                "impact aura damage-resolution lateness",
                max(0.0, time.perf_counter() - float(expected_due_at)),
            )
        if target_tokens.intersection(monster_target_tokens) and s.gameplay_pvp_enabled:
            callback = s.gameplay_presence_callback
            target_rows = (
                callback(s, ("combat_targets",)) or ()
                if callback is not None else ()
            )
            pvp_range = (
                owner_stats.pvp_damage_range
                if inventory is not None else damage_range
            )
            average_pvp_damage = max(
                0.0, (float(pvp_range[0]) + float(pvp_range[1])) * 0.5
            )
            for peer_actor_id, _position, peer_session in target_rows:
                if (
                    peer_session is s
                    or peer_session.gameplay_combat_state is not combat
                    or not CharacterService._pvp_target_is_hostile(s, peer_session)
                ):
                    continue
                with peer_session.flow_lock:
                    move = peer_session.gameplay_last_move
                    peer_char = peer_session.gameplay_character
                    peer_inv = peer_session.gameplay_inventory
                if move is None:
                    continue
                world_pos = combat.encounter.coordinate_frame.wire_to_world(
                    move.relative_position
                )
                if combat._distance(centre, world_pos) > float(definition.aura_radius):
                    continue
                peer_stats = calculate_player_combat_stats(
                    combat.encounter.static_database_path,
                    cache_owner=peer_session,
                    class_name=CLASS_NAMES.get(
                        int(getattr(peer_char, "class_id", 0)), "mage"
                    ),
                    level=max(1, int(getattr(peer_char, "level", 1))),
                    inventory=peer_inv,
                    modifier_sources=CharacterService._active_skill_modifier_sources(
                        peer_session
                    ),
                )
                total_pvp_dmg = 0.0
                pvp_hit_tags = []
                for eff in receivers:
                    for coeff, dmg_type, rel in combat._status_damage_programs(eff, ticks=False):
                        raw = average_pvp_damage * coeff if rel else coeff
                        mult = (
                            peer_stats.incoming_damage_multiplier(dmg_type)
                            * max(
                                0.0,
                                float(getattr(
                                    peer_stats,
                                    "pvp_damage_taken_multiplier",
                                    1.0,
                                )),
                            )
                        )
                        total_pvp_dmg += raw * mult
                        for tid in damage_type_ids(dmg_type):
                            if tid not in pvp_hit_tags:
                                pvp_hit_tags.append(tid)
                pvp_crit = False
                if total_pvp_dmg > 0.0 and critical_hit_chance > 0.0:
                    roll_bits = (
                        int(critical_seed) * 1_103_515_245
                        + int(owner_actor_id) * 12_345
                        + int(skill_index) * 2_654_435_761
                        + int(peer_actor_id) * 97_531
                    ) & 0xFFFFFFFF
                    crit_bits = (
                        roll_bits * 1_664_525
                        + 1_013_904_223
                        + int(definition.effect_id) * 257
                    ) & 0xFFFFFFFF
                    pvp_crit = crit_bits / 0x1_0000_0000 < critical_hit_chance
                    if pvp_crit:
                        total_pvp_dmg *= max(1.0, float(critical_damage_multiplier))
                req_dmg = max(0, int(math.ceil(total_pvp_dmg)))
                lethal_allowed = CharacterService._pvp_lethal_damage_allowed(s, peer_session)
                with combat.lock:
                    health = combat.player_health.get(int(peer_actor_id))
                    if health is None or health[0] <= 0:
                        continue
                    prev_hp, max_hp = int(health[0]), int(health[1])
                    floor = 0 if lethal_allowed else 1
                    cur_hp = max(floor, prev_hp - req_dmg)
                    dealt = prev_hp - cur_hp
                    health[0] = cur_hp
                    pvp_killed = lethal_allowed and cur_hp <= 0
                    combat.note_player_attacked(int(peer_actor_id), now=time.perf_counter())
                pvp_effects = tuple(
                    replace(
                        eff,
                        duration_ticks=(
                            int(eff.pvp_duration_ticks)
                            if eff.pvp_duration_ticks is not None
                            else int(eff.duration_ticks)
                        ),
                    )
                    for eff in receivers
                )
                filtered_pvp_effects = CharacterService._filter_pvp_actor_effects(
                    peer_session, int(peer_actor_id), pvp_effects
                )
                pvp_res = DamageResolution(
                    target_actor_id=int(peer_actor_id),
                    attacker_actor_id=int(owner_actor_id),
                    current_health=cur_hp,
                    maximum_health=max_hp,
                    damage=dealt,
                    killed=pvp_killed,
                    position=tuple(world_pos),
                    server_tick=int(server_tick) & 0xFFFFFFFF,
                    hit_tags=tuple(pvp_hit_tags or (5,)),
                    skill_index=int(skill_index),
                    victim_status_effects=filtered_pvp_effects,
                    source_actor_id=int(owner_actor_id),
                    critical_hit=pvp_crit,
                    cast_id=int(critical_seed),
                )
                if callback is not None:
                    callback(s, ("pvp_combat_resolution", pvp_res))
                CharacterService._apply_caster_hosted_hit_effects(
                    s, (replace(pvp_res, victim_status_effects=pvp_effects),)
                )
        if target_tokens.intersection({"allies", "creator"}):
            callback = s.gameplay_presence_callback
            target_rows = (
                callback(s, ("combat_targets",)) or ()
                if callback is not None else ()
            )
            peers = tuple(
                peer for _actor_id, _position, peer in target_rows
                if peer is not s and peer.gameplay_combat_state is combat
            )
            ally_peers = (
                callback(s, ("group_peers_in_instance", peers)) or ()
                if callback is not None and "allies" in target_tokens
                else ()
            )
            recipients = []
            if "creator" in target_tokens:
                recipients.append(s)
            if "allies" in target_tokens:
                recipients.extend(ally_peers)
            for recipient in {
                id(value): value for value in recipients
            }.values():
                with recipient.flow_lock:
                    move = recipient.gameplay_last_move
                if move is None:
                    continue
                world_position = combat.encounter.coordinate_frame.wire_to_world(
                    move.relative_position
                )
                if combat._distance(centre, world_position) > float(
                    definition.aura_radius
                ):
                    continue
                CharacterService._send_player_skill_status_effects(
                    recipient, receivers,
                    server_tick=int(server_tick) & 0xFFFFFFFF,
                    label="receiver-hosted-group-aura",
                    force_fresh_effect_ids={
                        int(effect.effect_id) for effect in receivers
                    },
                )
                if any(
                    effect.modifier_kinds & {
                        "healthpoints", "healthpointsregeneration",
                        "maxhealthpoints", "maxskillresource",
                    }
                    for effect in receivers
                ):
                    CharacterService._refresh_player_combat_vitals(
                        recipient, inventory_changed=False,
                    )
        # Show the host aura for one tick so the client plays its Done
        # sequence; one tick is not zero, so the effect does not repeat.
        if target_context == "host":
            shown = replace(definition, duration_ticks=1, delay_ticks=0)
            resolutions = tuple(
                replace(value, victim_status_effects=(shown, *value.victim_status_effects))
                if int(value.target_actor_id) == int(host_actor_id) else value
                for value in resolutions
            )
        if resolutions:
            CharacterService._dispatch_player_owned_resolutions(
                combat, {owner_actor_id: s}, resolutions)

    @staticmethod
    def _apply_caster_hosted_hit_effects(s: Session, resolutions) -> None:
        """Host a hit's ``EffectHosts:Causer`` effects on the casting player.

        131 status rows are Causer-hosted; in skill victim columns they are
        the hitter's own on-hit buffs (``skill_mightystab_buff_attackspeed``,
        ``skill_frostwind_buff_iceball_damage``). Minion hits already keep
        them on the minion (LocalCombatState._apply_summon_causer_effects).
        Only the caster's own session applies them -- every viewer runs this
        transaction, but only one maps the source to itself. Stackable
        causer buffs are applied once for each qualifying hit; ordinary
        effects remain deduplicated per transaction. The skill column is
        their single roll; a set-named one (Quick Shot's
        Overload) runs as the set's program, see
        _send_player_skill_status_effects.
        """

        character = s.gameplay_character
        combat = s.gameplay_combat_state
        if character is None or STATUS_EFFECTS_DISABLED:
            return
        path = getattr(
            getattr(combat, "encounter", None),
            "static_database_path",
            DEFAULT_STATIC_DB_PATH,
        )
        catalog = load_status_modifier_catalog(path)
        own_ids = {
            LOCAL_PLAYER_ACTOR_ID,
            int(getattr(s, "gameplay_remote_actor_id", 0)
                or CharacterService._remote_actor_id(character.character_id)),
        }
        summons = getattr(combat, "player_summons", {}) if combat is not None else {}
        hosted = {}
        hosted_stacks = []
        server_tick = 0
        for resolution in resolutions:
            source = (
                resolution.source_actor_id
                if resolution.source_actor_id is not None
                else resolution.attacker_actor_id
            )
            if (
                int(source) not in own_ids
                or int(resolution.attacker_actor_id) in summons
                or int(resolution.target_actor_id) in own_ids
                or bool(getattr(resolution, "damage_immune", False))
            ):
                continue
            has_accepted_receiver = any(
                str(getattr(candidate, "effect_hosts", "Receiver")).casefold()
                not in {"causer", "causercheckimmunity"}
                for candidate in resolution.victim_status_effects
            )
            for definition in resolution.victim_status_effects:
                instant = int(definition.duration_ticks) <= 0
                cooldown_phase = (
                    cooldown_modifier_phase(
                        definition.effect_id, catalog, instant=True,
                    )
                    if instant else None
                )
                instant_cooldown = instant and cooldown_phase is not None
                instant_resource_or_heal = instant and bool(
                    definition.modifier_kinds
                    & {"currskillresource", "currhealthpoints"}
                )
                host_kind = str(getattr(definition, "effect_hosts", "")).casefold()
                if (
                    host_kind not in {"causer", "causercheckimmunity"}
                    or (host_kind == "causercheckimmunity" and not has_accepted_receiver)
                    or (
                        instant
                        and not instant_cooldown
                        and not instant_resource_or_heal
                    )
                    or float(definition.chance) <= 0.0
                ):
                    continue
                if int(definition.max_stack_size) > 1:
                    # Causer-hosted effects such as Battle Cry's attack-speed
                    # buff are awarded once for each affected foe. Do not
                    # collapse those separate stack events into one per batch.
                    hosted_stacks.append(definition)
                else:
                    hosted.setdefault(int(definition.effect_id), definition)
                server_tick = max(server_tick, int(resolution.server_tick))
        definitions = (*hosted.values(), *hosted_stacks)
        if definitions:
            CharacterService._send_player_skill_status_effects(
                s, definitions, server_tick=server_tick,
                label="player-hit-causer-status-effects",
            )

    @staticmethod
    def _send_combat_resolution(
            s: Session, resolution, *, label: str,
            include_item_set_procs: bool = True):
        return CharacterService._send_combat_resolutions(
            s, (resolution,), label=label,
            include_item_set_procs=include_item_set_procs,
        )

    @staticmethod
    def _status_refresh_is_due(
            s: Session, effect_id: int, *, now: float) -> bool:
        """True when a capped stack refresh is worth re-announcing.

        The refresh itself runs on every application -- a ResetRunTime buff
        never drains while the player keeps killing, so skipping it would
        shorten the buff. The announcement is a different question: the client
        counts down from the duration it was last given, so it only needs to
        hear about a refresh it can no longer infer. Once per interval keeps
        its display within one interval of the truth while taking a kill burst
        from one split body per kill down to one per interval.
        """

        announced_at = getattr(
            s, "gameplay_status_refresh_announced_at", None,
        )
        if announced_at is None:
            announced_at = {}
            s.gameplay_status_refresh_announced_at = announced_at
        key = int(effect_id)
        previous = announced_at.get(key)
        if (
            previous is not None
            and float(now) - float(previous)
            < STATUS_REFRESH_ANNOUNCE_INTERVAL_SECONDS
        ):
            return False
        announced_at[key] = float(now)
        return True

    @staticmethod
    def _running_player_status_effect(
            s: Session, effect_id: int, *, now: float):
        """Return ``(instance_id, entry)`` of a still-running player effect.

        Expired instances are dropped on the way, mirroring the sweep in
        ``_active_skill_modifier_sources``. Both live stores are searched:
        a timed persistent buff lives in ``gameplay_persistent_status_effects``
        and never in the runtime dict, so a lookup that only read the runtime
        dict never recognised it as already running. The replace path below
        then added another instance on every application and left the previous
        one alive -- a MaxStackSize-1 set bonus (`item_lortac_set_01_bonus`)
        reached 100 live copies that way, and every kill re-announced all of
        them.
        """

        effect_id = int(effect_id)
        owners = _player_status_owner_ids(s)
        running = None
        for instance_id, (entry, expires_at) in list(
            s.gameplay_runtime_status_effects.items()
        ):
            if expires_at is not None and expires_at <= now:
                s.gameplay_runtime_status_effects.pop(instance_id, None)
                continue
            if (
                running is None
                and int(entry.effect_id) == effect_id
                and int(entry.field_20) in owners
            ):
                running = (instance_id, entry)
        if running is not None:
            return running
        persistent = getattr(s, "gameplay_persistent_status_effects", {})
        expiries = getattr(s, "gameplay_timed_status_effect_expiries", {})
        # Persistent expiries are epoch seconds while ``now`` is a perf
        # counter. Tests replace this module's ``time`` with a perf-counter
        # stub, so the epoch is optional exactly as it is in the apply path.
        epoch = time.time() if hasattr(time, "time") else None
        for instance_id, entry in persistent.items():
            if int(entry.effect_id) != effect_id:
                continue
            if int(entry.field_20) not in owners:
                continue
            expires_at = expiries.get(int(instance_id))
            if (
                epoch is not None
                and expires_at is not None
                and float(expires_at) <= float(epoch)
            ):
                continue
            return (int(instance_id), entry)
        return None

    @staticmethod
    def _running_player_status_effect_stacks(
            s: Session, effect_id: int, *, now: float,
            include_persistent: bool = False,
            now_epoch: float | None = None):
        """Return every live counted stack for this player effect.

        Stackable effects are separate client instances, each with its own
        expiry. Replacing the previous instance on every application made a
        multi-stack buff look like a single refreshed stack and discarded its
        original countdown.
        """

        effect_id = int(effect_id)
        owners = _player_status_owner_ids(s)
        if include_persistent:
            persistent = getattr(s, "gameplay_persistent_status_effects", {})
            expiries = getattr(s, "gameplay_timed_status_effect_expiries", {})
            epoch = time.time() if now_epoch is None else float(now_epoch)
            items = (
                (int(instance_id), entry, expiries.get(int(instance_id)))
                for instance_id, entry in persistent.items()
                if int(entry.effect_id) == effect_id
                and int(entry.field_20) in owners
                and (
                    expiries.get(int(instance_id)) is None
                    or float(expiries[int(instance_id)]) > epoch
                )
            )
        else:
            items = (
                (int(instance_id), entry, expires_at)
                for instance_id, (entry, expires_at)
                in s.gameplay_runtime_status_effects.items()
                if int(entry.effect_id) == effect_id
                and int(entry.field_20) in owners
                and (expires_at is None or float(expires_at) > float(now))
            )
        return sorted(items, key=lambda item: (int(item[1].field_18), item[0]))

    @staticmethod
    def _send_attack_speed_bonus_stack(
            s: Session, *, attack_speed: float, server_tick: int,
            label: str) -> None:
        """Add the speed-tiered number of native damage stacks per cast."""

        speed = float(attack_speed)
        if speed + 1e-9 < 4.0:
            return
        stacks_per_cast = min(
            5,
            1 + math.floor((speed - 4.0 + 1e-9) / 0.5),
        )
        combat = s.gameplay_combat_state
        path = getattr(
            getattr(combat, "encounter", None),
            "static_database_path",
            DEFAULT_STATIC_DB_PATH,
        )
        stack, buff = _load_attack_speed_bonus_effects(str(path))
        CharacterService._send_player_skill_status_effects(
            s,
            (stack,) * stacks_per_cast,
            server_tick=server_tick,
            label=label,
            max_stack_followups={int(stack.effect_id): (buff,)},
            force_fresh_effect_ids={int(buff.effect_id)},
        )

    @staticmethod
    def _send_player_skill_status_effects(
            s: Session, definitions, *, server_tick: int,
            label: str, max_stack_followups=None,
            force_fresh_effect_ids=None, effect_position=None,
            effect_yaw: float | None = None,
            managed_aura: bool = False,
            managed_aura_refresh: bool = False) -> None:
        if not definitions or STATUS_EFFECTS_DISABLED:
            return
        banned_effect_ids = (
            CharacterService._battleground_banned_status_effect_ids(s)
        )
        if banned_effect_ids:
            definitions = tuple(
                definition for definition in definitions
                if int(definition.effect_id) not in banned_effect_ids
            )
            if not definitions:
                return
        if getattr(s, "gameplay_item_set_programs", None):
            CharacterService._expire_runtime_status_effects(s)
        definitions = _unique_status_definitions(definitions, label=label)
        # Heavy Blow's localized contract is 10% per hit for five seconds.
        # The shipped victim column still supplies 5%; skill modifiers can
        # further change that parameter before this causer-hosted buff lands.
        definitions = [
            replace(
                definition, values=(0.10, *definition.values[1:]),
                duration_ticks=round(5.0 * SERVER_TICKS_PER_SECOND),
                max_stack_size=5,
            )
            if definition.resource_id == "skill_mightystab_buff_attackspeed"
            else definition
            for definition in definitions
        ]
        set_named = {
            rule.resource_id.casefold()
            for rule in collect_set_proc_rules(
                CharacterService._socketed_item_set_evaluation(s)
            )
            if rule.target in {"user", "victim"}
        }
        if set_named:
            # A set's SkillStatusEffect rule is delivered by the skill's own
            # column (item_set_procs.build_definitions); it still runs as the
            # set's program -- stack cap, immediate children, Done/Stop and
            # unequip cleanup.  Every authored target of such a rule is C:0.0
            # in its skill column, so only the set enables it.
            definitions = [
                replace(definition, item_set_program=True)
                if not getattr(definition, "item_set_program", True)
                and str(getattr(definition, "resource_id", "")).casefold() in set_named
                else definition
                for definition in definitions
            ]
        max_stack_followups = max_stack_followups or {}
        force_fresh_effect_ids = {
            int(effect_id) for effect_id in (force_fresh_effect_ids or ())
        }
        from dso_server.gameplay.status_runtime_catalog import load_status_runtime_catalog
        combat = s.gameplay_combat_state
        path = getattr(getattr(combat, 'encounter', None), 'static_database_path', DEFAULT_STATIC_DB_PATH)
        zero_duration_ids = load_status_runtime_catalog(path).zero_duration_effect_ids
        cooldown_catalog = load_status_modifier_catalog(path)
        with s.flow_lock:
            commands = []
            removals = []
            pre_removals = []
            consumed_this_batch = set()
            retired_timers = []
            periodic_effects = []
            minion_effects = []
            set_programs = []
            instant_programs = []
            refreshed_managed_aura_effect_ids = set()
            refreshed_managed_aura_expiries = []
            refreshed_runtime_expiries = {}
            refreshed_persistent_expiries = {}
            applied_at = time.perf_counter()
            applied_epoch = time.time() if hasattr(time, "time") else None
            for definition in definitions:
                combat = s.gameplay_combat_state
                duration = int(definition.duration_ticks)
                # Item-set cooldown effects are proc gates as well as visible
                # status effects. Replacing a live gate would rerun its
                # StartModifiers (and trigger its child proc) on every cast,
                # defeating the cooldown. Keep the first instance until it
                # expires, then allow the next proc to start a new cooldown.
                if (
                    definition.item_set_program
                    and duration > 0
                    and str(definition.resource_id).casefold().endswith("_cooldown")
                    and CharacterService._running_player_status_effect(
                        s, definition.effect_id, now=applied_at,
                    ) is not None
                ):
                    continue
                cooldown_phase = (
                    cooldown_modifier_phase(
                        definition.effect_id, cooldown_catalog, instant=True,
                    )
                    if duration <= 0 else None
                )
                instant_cooldown = duration <= 0 and cooldown_phase is not None
                native_permanent = (duration <= 0 and definition.item_set_program
                                    and (definition.persistent or definition.item_set_parent_effect_id is not None))
                if duration <= 0 and not instant_cooldown and not native_permanent:
                    if definition.item_set_program:
                        # Nothing to install, but its Start program still
                        # runs.
                        instant_programs.append(definition)
                    continue
                if int(definition.effect_id) in consumed_this_batch:
                    continue
                if managed_aura_refresh and duration > 0:
                    running = CharacterService._running_player_status_effect(
                        s, definition.effect_id, now=applied_at
                    )
                    if running is not None:
                        instance_id, previous = running
                        start_tick = int(server_tick) & 0xFFFFFFFF
                        expiry = (
                            applied_at
                            + duration / float(SERVER_TICKS_PER_SECOND)
                        )
                        refreshed = replace(
                            previous,
                            field_0c=(start_tick + duration) & 0xFFFFFFFF,
                            field_14=SERVER_TICKS_PER_SECOND,
                            field_08=start_tick,
                            field_10=duration,
                            field_20=LOCAL_PLAYER_ACTOR_ID,
                            field_25=True,
                            field_39=False,
                            has_details=False,
                            values=(),
                            field_38=False,
                            field_3c=0xFF,
                            shape_values=(),
                        )
                        commands.append(
                            StatusEffectServerCommand(
                                StatusEffect(False, (refreshed,)),
                                LOCAL_PLAYER_ACTOR_ID,
                            )
                        )
                        runtime_entry = replace(
                            refreshed,
                            field_25=False,
                            field_39=False,
                            has_details=True,
                            values=tuple(definition.values),
                        )
                        s.gameplay_runtime_status_effects[instance_id] = (
                            runtime_entry, expiry
                        )
                        expiry_key = (
                            "runtime-effect-expire", int(instance_id)
                        )
                        old_expiry_timer = (
                            s.gameplay_projectile_timers.pop(
                                expiry_key, None
                            )
                        )
                        if old_expiry_timer is not None:
                            retired_timers.append(old_expiry_timer)
                        refreshed_managed_aura_expiries.append(
                            (runtime_entry, expiry)
                        )
                        refreshed_managed_aura_effect_ids.add(
                            int(definition.effect_id)
                        )
                        continue
                if (
                    combat is not None
                    and combat.player_status_minion_specs(definition)
                ):
                    minion_effects.append(definition)
                start_tick = int(server_tick) & 0xFFFFFFFF
                max_stack_size = max(1, int(definition.max_stack_size))
                multi_stack_replace = (
                    max_stack_size > 1
                    and not definition.item_set_program
                    and not definition.consume_on_max_stack
                    and str(getattr(definition, "exclusivity_type", "")).casefold() != "deny"
                )
                stacked_effect = multi_stack_replace and not definition.reset_run_time
                reset_runtime_stack = (
                    multi_stack_replace
                    and definition.reset_run_time
                    and int(definition.effect_id) not in force_fresh_effect_ids
                )
                persistent_timed_stack = (
                    reset_runtime_stack
                    and bool(getattr(definition, "persistent", False))
                    and duration > 0
                    and not instant_cooldown
                    and hasattr(s, "gameplay_persistent_status_effects")
                    and hasattr(s, "gameplay_timed_status_effect_expiries")
                )
                active_stacks = (
                    CharacterService._running_player_status_effect_stacks(
                        s, definition.effect_id, now=applied_at,
                        include_persistent=persistent_timed_stack,
                        now_epoch=applied_epoch,
                    )
                    if (stacked_effect or reset_runtime_stack) else ()
                )
                if reset_runtime_stack:
                    end_tick = (
                        0 if native_permanent
                        else (start_tick + duration) & 0xFFFFFFFF
                    )
                    base_clock = applied_epoch if persistent_timed_stack else applied_at
                    new_expiry = (
                        None if native_permanent
                        else base_clock + duration / float(SERVER_TICKS_PER_SECOND)
                    )
                    timer_prefix = (
                        "persistent-effect-expire"
                        if persistent_timed_stack
                        else "runtime-effect-expire"
                    )
                    expiry_bucket = (
                        refreshed_persistent_expiries
                        if persistent_timed_stack
                        else refreshed_runtime_expiries
                    )
                    refreshed_entries = []
                    for old_id, old_entry, _old_expiry in active_stacks:
                        old_id = int(old_id)
                        refreshed_entry = replace(
                            old_entry,
                            field_0c=end_tick,
                            field_14=25 if duration else 0,
                            field_08=start_tick,
                            field_10=duration,
                            field_20=LOCAL_PLAYER_ACTOR_ID,
                        )
                        if persistent_timed_stack:
                            s.gameplay_persistent_status_effects[old_id] = refreshed_entry
                            if new_expiry is not None:
                                s.gameplay_timed_status_effect_expiries[old_id] = new_expiry
                        else:
                            s.gameplay_runtime_status_effects[old_id] = (
                                refreshed_entry, new_expiry
                            )
                        expiry_timer = s.gameplay_projectile_timers.pop(
                            (timer_prefix, old_id), None
                        )
                        if expiry_timer is not None:
                            retired_timers.append(expiry_timer)
                        if new_expiry is not None:
                            expiry_bucket[old_id] = (
                                refreshed_entry, new_expiry
                            )
                        refreshed_entries.append(refreshed_entry)
                    if len(active_stacks) >= max_stack_size:
                        if CharacterService._status_refresh_is_due(
                            s, int(definition.effect_id), now=applied_at,
                        ):
                            commands.append(
                                StatusEffectServerCommand(
                                    StatusEffect(
                                        False,
                                        tuple(
                                            replace(
                                                refreshed,
                                                field_25=True,
                                                has_details=False,
                                                values=(),
                                            )
                                            for refreshed in refreshed_entries
                                        ),
                                    ),
                                    LOCAL_PLAYER_ACTOR_ID,
                                )
                            )
                        apply_skill_cooldown_effect_locked(
                            s,
                            refreshed_entries[-1],
                            path,
                            now=applied_at,
                            phase=cooldown_phase,
                            catalog=cooldown_catalog,
                        )
                        continue
                    previous_id, previous = None, None
                    stack_index = 0
                elif stacked_effect:
                    if len(active_stacks) < max_stack_size:
                        # Use a free authored stack slot. Its previous instance
                        # keeps its own expiry and countdown until it ends.
                        used_slots = {
                            int(item[1].field_18) for item in active_stacks
                        }
                        stack_index = next(
                            index for index in range(max_stack_size)
                            if index not in used_slots
                        )
                        previous_id, previous = None, None
                    else:
                        # At the cap, refresh the stack that expires first.
                        # Reusing its instance id keeps the client at the cap
                        # without erasing the other stacks.
                        previous_id, previous, _expiry = min(
                            active_stacks,
                            key=lambda item: (
                                item[2] is None,
                                float(item[2]) if item[2] is not None else float("inf"),
                                int(item[1].field_18),
                            ),
                        )
                        stack_index = int(previous.field_18)
                else:
                    running = CharacterService._running_player_status_effect(
                        s, definition.effect_id, now=applied_at
                    )
                    previous_id, previous = (
                        running if running is not None else (None, None)
                    )
                    if (
                        previous is not None
                        and str(getattr(
                            definition, "exclusivity_type", ""
                        )).casefold() == "deny"
                    ):
                        continue
                    stack_index = (
                        0
                        if int(definition.effect_id) in force_fresh_effect_ids
                        else (
                            int(previous.field_18) + 1
                            if previous is not None else 0
                        )
                    )
                # Each Fanaticism occurrence has its own timer and contributes
                # one speed bonus. A counted occurrence would multiply it again.
                if definition.resource_id in FANATICISM_EFFECTS:
                    stack_index = 0
                instance_id = int(
                    s.gameplay_next_status_effect_instance_id
                )
                s.gameplay_next_status_effect_instance_id += 1
                # A max-stack followup such as the attack-speed damage buff
                # must restart as a fresh effect. Reusing a counted occurrence
                # makes the client rebuild it from the static template (10s),
                # ignoring the server's refreshed 30s duration override.
                if (
                    not stacked_effect
                    and not reset_runtime_stack
                    and (definition.item_set_program or max_stack_size > 1)
                ):
                    stack_index = min(stack_index, max(0, definition.max_stack_size - 1))
                start_tick = int(server_tick) & 0xFFFFFFFF
                entry = StatusEffectEntry(
                        effect_id=int(definition.effect_id),
                        field_04=instance_id,
                        field_0c=0 if native_permanent else (start_tick + duration) & 0xFFFFFFFF,
                        field_14=25 if duration else 0,
                        field_08=start_tick,
                        field_18=stack_index,
                        field_10=duration,
                        field_1c=PLAYER_LEVEL_CAP,
                        field_20=LOCAL_PLAYER_ACTOR_ID,
                        field_25=False,
                        # This is an occurrence/replacement marker, not a
                        # "database allows stacks" marker.  Retail sets it for
                        # positive occurrences even when MaxStackSize is one.
                        # ResetRunTime stacked buffs keep each client stack
                        # alive separately with field_26=False so each applies
                        # 1x stats and BuffBar increments AddCount(1).
                        field_26=False if reset_runtime_stack else bool(stack_index > 0),
                        # The native counted-player branch rebuilds from the
                        # static template and ignores the wire D override.
                        # Zero-duration templates must use its permanent bit;
                        # our existing timer still expires this runtime buff.
                        field_39=bool(native_permanent or (stack_index > 0 and definition.effect_id in zero_duration_ids)),
                        has_details=True,
                        values=definition.values,
                )
                capped_refresh = (
                    max_stack_size > 1
                    and previous is not None
                    and stack_index == int(previous.field_18)
                    and not definition.consume_on_max_stack
                    and int(definition.effect_id) not in force_fresh_effect_ids
                )
                if capped_refresh:
                    # At the cap the client rejects another counted ADD with
                    # the same index. Removing the old occurrence afterwards
                    # then erases the visible buff. Refresh its existing id.
                    instance_id = int(previous_id)
                    entry = replace(entry, field_04=instance_id,
                                    field_18=previous.field_18)
                wire_entry = (
                    replace(entry, field_25=True, has_details=False, values=())
                    if capped_refresh else entry
                )
                commands.append(
                    StatusEffectServerCommand(
                        StatusEffect(False, (wire_entry,)),
                        LOCAL_PLAYER_ACTOR_ID,
                    )
                )
                if previous is not None:
                    previous_removal = replace(
                        previous,
                        field_0c=(start_tick + duration) & 0xFFFFFFFF,
                        field_14=SERVER_TICKS_PER_SECOND,
                        field_08=start_tick,
                        field_10=duration,
                        field_20=LOCAL_PLAYER_ACTOR_ID,
                        field_25=False,
                        # Keep this cleanup from replaying the superseded
                        # occurrence's BuffBar count.
                        field_26=False,
                        field_39=False,
                        has_details=False,
                        values=(),
                        field_38=False,
                        field_3c=0xFF,
                        shape_values=(),
                    )
                    if (
                        not capped_refresh
                        and (
                            int(definition.effect_id) in force_fresh_effect_ids
                            or definition.reset_run_time
                        )
                    ):
                        # Remove the old counted occurrence before adding its
                        # replacement for single-instance replacements.
                        pre_removals.append(previous_removal)
                    elif not capped_refresh:
                        removals.append(previous_removal)
                    s.gameplay_runtime_status_effects.pop(
                        int(previous_id), None
                    )
                    # The superseded instance may have been a timed persistent
                    # buff; leaving it in that store kept it live next to its
                    # replacement, so the same effect accumulated one copy per
                    # application.
                    if getattr(s, "gameplay_persistent_status_effects", None):
                        s.gameplay_persistent_status_effects.pop(
                            int(previous_id), None,
                        )
                    if getattr(s, "gameplay_timed_status_effect_expiries", None):
                        s.gameplay_timed_status_effect_expiries.pop(
                            int(previous_id), None,
                        )
                    old_timer = s.gameplay_projectile_timers.pop(
                        ("player-status-tick", int(previous_id)), None
                    )
                    if old_timer is not None:
                        retired_timers.append(old_timer)
                    expiry_timer = s.gameplay_projectile_timers.pop(
                        ('runtime-effect-expire', int(previous_id)), None)
                    if expiry_timer is not None:
                        retired_timers.append(expiry_timer)
                    program_timer = s.gameplay_projectile_timers.pop(
                        ('item-set-program-expire', int(previous_id)), None)
                    if program_timer is not None:
                        retired_timers.append(program_timer)
                if (
                    getattr(definition, "consume_on_max_stack", False)
                    and stack_index >= max(
                        0, int(definition.max_stack_size) - 1
                    )
                ):
                    # Clear the cap occurrence explicitly as well as resetting
                    # the server cache. The authored max-stack child may consume
                    # it locally, but clients can otherwise retain the counted
                    # occurrence and display 105, 110, ... across generations.
                    removals.append(replace(
                        entry,
                        has_details=False,
                        values=(),
                        field_25=False,
                        field_26=False,
                        field_39=False,
                        field_38=False,
                        field_3c=0xFF,
                        shape_values=(),
                    ))
                    consumed_this_batch.add(int(definition.effect_id))
                    definitions.extend(
                        max_stack_followups.get(
                            int(definition.effect_id), ()
                        )
                    )
                elif persistent_timed_stack:
                    new_epoch_expiry = (
                        applied_epoch + duration / float(SERVER_TICKS_PER_SECOND)
                    )
                    s.gameplay_persistent_status_effects[instance_id] = entry
                    s.gameplay_timed_status_effect_expiries[instance_id] = (
                        new_epoch_expiry
                    )
                    refreshed_persistent_expiries[instance_id] = (
                        entry, new_epoch_expiry
                    )
                elif not instant_cooldown:
                    s.gameplay_runtime_status_effects[instance_id] = (
                        entry,
                        None if native_permanent else applied_at
                        + duration / float(SERVER_TICKS_PER_SECOND),
                    )
                # Instant reset programs have no persistent status instance,
                # but still execute once and reach the client's cooldown UI.
                apply_skill_cooldown_effect_locked(
                    s, entry, path, now=applied_at, phase=cooldown_phase,
                    catalog=cooldown_catalog,
                )
                if not instant_cooldown and duration > 0 and not persistent_timed_stack:
                    periodic_effects.append((instance_id, definition))
                if definition.item_set_program:
                    set_programs.append((instance_id, definition))
            if removals:
                commands.append(
                    StatusEffectServerCommand(
                        StatusEffect(False, tuple(removals)),
                        LOCAL_PLAYER_ACTOR_ID,
                    )
                )
        for timer in retired_timers:
            timer.cancel()
        output_error = None

        def finish_effect_step(operation, *args, **kwargs):
            # Set roots, children, vitals, and timers were accepted together.
            # A failed send must not leave only part of that state installed.
            nonlocal output_error
            try:
                return operation(*args, **kwargs)
            except OSError as error:
                if not set_programs:
                    raise
                output_error = output_error or error

        if set_programs:
            from dso_server.services.item_set_programs import accepted_item_set_programs
            program_kwargs = {}
            if effect_position is not None:
                program_kwargs["effect_position"] = effect_position
            if effect_yaw is not None:
                program_kwargs["effect_yaw"] = effect_yaw
            finish_effect_step(accepted_item_set_programs, s, set_programs, server_tick=server_tick, **program_kwargs)
        if instant_programs:
            from dso_server.services.item_set_programs import run_instant_item_set_programs
            finish_effect_step(run_instant_item_set_programs, s, tuple(instant_programs),
                               server_tick=server_tick)
        if commands:
            if pre_removals:
                commands.insert(
                    0,
                    StatusEffectServerCommand(
                        StatusEffect(False, tuple(pre_removals)),
                        LOCAL_PLAYER_ACTOR_ID,
                    ),
                )
            player_actor_id = _player_world_actor_id(s)
            commands = [
                replace(command, actor_id=player_actor_id)
                if int(command.actor_id) == LOCAL_PLAYER_ACTOR_ID
                else command
                for command in commands
            ]
            finish_effect_step(s.send_reliable_ordered,
                encode_status_effect_command_batch(
                    StatusEffectCommandBatch(tuple(commands))
                ),
                track=True,
                label=label,
            )
            if s.gameplay_presence_callback is not None:
                finish_effect_step(s.gameplay_presence_callback,
                    s,
                    (
                        "status_effects",
                        tuple(command.value for command in commands),
                    ),
                )
            vitality_kinds = {
                "healthpoints",
                "itemhealthpoints",
                "maxhealthpoints",
                "maxskillresource",
                "healthpointsregeneration",
                "skillresourceregeneration",
            }
            if any(
                definition.item_set_program or definition.modifier_kinds & vitality_kinds
                for definition in definitions
                if int(definition.effect_id)
                not in refreshed_managed_aura_effect_ids
            ):
                finish_effect_step(CharacterService._refresh_player_combat_vitals, s, inventory_changed=False)
        for instance_id, definition in periodic_effects:
            runtime = s.gameplay_runtime_status_effects.get(instance_id)
            if runtime is not None and runtime[1] is not None and not definition.item_set_program:
                CharacterService._schedule_runtime_status_expiry(
                    s, runtime[0], runtime[1],
                )
            finish_effect_step(CharacterService._schedule_player_status_ticks,
                s,
                instance_id=instance_id,
                definition=definition,
                repeat_until_expiry=managed_aura,
            )
        for entry, expires_at in refreshed_managed_aura_expiries:
            finish_effect_step(
                CharacterService._schedule_runtime_status_expiry,
                s, entry, expires_at,
            )
        periodic_ids = {int(instance_id) for instance_id, _definition in periodic_effects}
        for instance_id, (entry, expires_at) in refreshed_runtime_expiries.items():
            if instance_id in periodic_ids:
                continue
            finish_effect_step(
                CharacterService._schedule_runtime_status_expiry,
                s, entry, expires_at,
            )
        for _instance_id, (entry, expires_at) in refreshed_persistent_expiries.items():
            finish_effect_step(
                CharacterService._schedule_persistent_timed_status_expiry,
                s, entry, expires_at,
            )
        for definition in minion_effects:
            finish_effect_step(CharacterService._spawn_socket_status_minions,
                s,
                definition,
                server_tick=server_tick,
                position_override=effect_position,
            )
        if commands:
            child_kwargs = {}
            if effect_yaw is not None:
                child_kwargs["effect_yaw"] = effect_yaw
            finish_effect_step(CharacterService._activate_player_user_effect_children,
                s, tuple((instance_id, definition) for instance_id, definition in periodic_effects),
                server_tick=server_tick, effect_position=effect_position, **child_kwargs,
            )
        resource_definitions = (
            tuple(
                definition for definition in definitions
                if int(definition.effect_id)
                not in refreshed_managed_aura_effect_ids
            )
            if commands
            else tuple(
                definition for definition in definitions
                if not definition.item_set_program
                and int(definition.effect_id)
                not in refreshed_managed_aura_effect_ids
            )
        )
        finish_effect_step(
            CharacterService._apply_player_status_resource,
            s, resource_definitions
        )
        finish_effect_step(
            CharacterService._apply_player_instant_status_healing,
            s, tuple(
                definition for definition in definitions
                if not definition.item_set_program
                and int(definition.effect_id)
                not in refreshed_managed_aura_effect_ids
            )
        )
        if output_error is not None:
            raise output_error

    @staticmethod
    def _schedule_persistent_timed_status_expiry(s, entry, expires_at):
        """Schedule an explicit REMOVE for a persistent timed buff (e.g. Zeal)."""
        key = ("persistent-effect-expire", int(entry.field_04))
        with s.flow_lock:
            old_timer = s.gameplay_projectile_timers.pop(key, None)
            generation = s.gameplay_chase_generation
            timer = s.gameplay_deadline_timer(
                max(0.0, float(expires_at) - time.time()),
                CharacterService._expire_persistent_timed_status_effect,
                args=(s, generation, entry, float(expires_at)),
            )
            timer.daemon = True
            s.gameplay_projectile_timers[key] = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    @staticmethod
    def _expire_persistent_timed_status_effect(
            s, generation, entry, expected_expiry):
        reschedule = None
        now_epoch = time.time()
        instance_id = int(entry.field_04)
        effect_id = int(entry.effect_id)
        timer_key = ("persistent-effect-expire", instance_id)
        retired_timers = []
        removals = []
        expired_costume = None
        with s.flow_lock:
            current_entry = s.gameplay_persistent_status_effects.get(instance_id)
            current_expiry = s.gameplay_timed_status_effect_expiries.get(instance_id)
            if (
                current_entry is None
                or current_expiry is None
                or abs(float(current_expiry) - float(expected_expiry)) > 1e-6
                or int(current_entry.effect_id) != effect_id
            ):
                return
            if not s.connected or generation != s.gameplay_chase_generation:
                s.gameplay_projectile_timers.pop(timer_key, None)
                return
            if float(expected_expiry) > now_epoch:
                reschedule = s.gameplay_deadline_timer(
                    float(expected_expiry) - now_epoch,
                    CharacterService._expire_persistent_timed_status_effect,
                    args=(s, generation, current_entry, float(expected_expiry)),
                )
                reschedule.daemon = True
                s.gameplay_projectile_timers[timer_key] = reschedule
            else:
                server_tick = int(s.gameplay_chase_server_tick) & 0xFFFFFFFF
                for other_id, other_entry in tuple(
                    s.gameplay_persistent_status_effects.items()
                ):
                    if int(other_entry.effect_id) != effect_id:
                        continue
                    other_expiry = s.gameplay_timed_status_effect_expiries.get(other_id)
                    if other_expiry is None or float(other_expiry) > now_epoch + 1e-6:
                        continue
                    s.gameplay_persistent_status_effects.pop(other_id, None)
                    s.gameplay_timed_status_effect_expiries.pop(other_id, None)
                    if other_id == getattr(
                        s, "gameplay_active_costume_effect_instance_id", None,
                    ):
                        s.gameplay_active_costume = ""
                        s.gameplay_active_costume_effect_instance_id = None
                        expired_costume = other_entry
                    other_timer = s.gameplay_projectile_timers.pop(
                        ("persistent-effect-expire", int(other_id)), None
                    )
                    if other_timer is not None and int(other_id) != instance_id:
                        retired_timers.append(other_timer)
                    removals.append(
                        CharacterService._consumable_cleanup_entry(
                            other_entry, server_tick=server_tick,
                        )
                    )
        for timer in retired_timers:
            timer.cancel()
        if reschedule is not None:
            reschedule.start()
            return
        if not removals:
            return
        if expired_costume is not None:
            CharacterService._sync_summon_moon_attire(s, expired_costume, None)
        value = StatusEffect(False, tuple(removals))
        s.send_reliable_ordered(
            encode_status_effect_batch(value, actor_id=_player_world_actor_id(s)),
            track=True,
            label="persistent-status-expired",
        )
        if s.gameplay_presence_callback:
            s.gameplay_presence_callback(s, ("status_effects", (value,)))
        CharacterService._refresh_player_combat_vitals(s, inventory_changed=False)
        CharacterService._request_account_save(s, "persistent status expired")

    @staticmethod
    def _schedule_runtime_status_expiry(s, entry, expires_at):
        # Some stacked player effects remain visible on the client after its
        # authored countdown. Send a matching REMOVE at the server deadline.
        key = ('runtime-effect-expire', int(entry.field_04))
        with s.flow_lock:
            old_timer = s.gameplay_projectile_timers.pop(key, None)
            generation = s.gameplay_chase_generation
            timer = s.gameplay_deadline_timer(
                max(0.0, float(expires_at) - time.perf_counter()),
                CharacterService._expire_runtime_status_effect,
                args=(s, generation, entry, float(expires_at)),
            )
            s.gameplay_projectile_timers[key] = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    @staticmethod
    def _schedule_victim_status_expiry(
            s, actor_id, effect_id, entry, expires_at):
        """Schedule an explicit REMOVE for a timed effect on this player.

        Most client effects expire from their local countdown. Crowd-control
        effects applied by monsters can occasionally outlive that countdown,
        so the player owning the affected actor also sends a reliable removal
        at the authoritative server deadline.
        """
        actor_id = int(actor_id)
        effect_id = int(effect_id)
        instance_id = int(entry.field_04)
        timer_key = (
            "victim-status-expire", actor_id, effect_id, instance_id,
        )
        with s.flow_lock:
            current = s.gameplay_victim_status_effect_instances.get(
                (actor_id, effect_id)
            )
            if (
                current is None
                or int(current[0].field_04) != instance_id
                or current[1] is None
                or abs(float(current[1]) - float(expires_at)) > 1e-6
            ):
                return
            generation = s.gameplay_chase_generation
            old_timer = s.gameplay_projectile_timers.pop(timer_key, None)
            timer = s.gameplay_deadline_timer(
                max(0.0, float(expires_at) - time.perf_counter()),
                CharacterService._expire_victim_status_effect,
                args=(
                    s, generation, timer_key, actor_id, effect_id,
                    entry, float(expires_at),
                ),
            )
            timer.daemon = True
            s.gameplay_projectile_timers[timer_key] = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    @staticmethod
    def _schedule_victim_status_damage(s, resolution, definition) -> None:
        """Run a monster's authored health-over-time effect on its player victim."""

        if STATUS_EFFECTS_DISABLED or VICTIM_STATUS_EFFECTS_DISABLED:
            return
        source_actor_id = int(
            resolution.source_actor_id
            if resolution.source_actor_id is not None
            else resolution.attacker_actor_id
        )
        actor_id = int(resolution.target_actor_id)
        effect_id = int(definition.effect_id)
        with s.flow_lock:
            combat = s.gameplay_combat_state
            character = s.gameplay_character
            if (
                not s.connected
                or combat is None
                or character is None
                or actor_id not in {LOCAL_PLAYER_ACTOR_ID, _player_world_actor_id(s)}
            ):
                return
            generation = s.gameplay_chase_generation
            running = s.gameplay_victim_status_effect_instances.get(
                (actor_id, effect_id)
            )
        if (
            running is None
            or int(running[0].field_20) != source_actor_id
            or int(running[0].field_04) <= 0
            or running[1] is None
            or int(definition.duration_ticks) <= 0
        ):
            return
        with combat.lock:
            # The source selects this timer. The victim's global PvP flag
            # also applies on PvE maps and cannot exclude monster damage.
            if source_actor_id not in combat.monsters:
                return
            interval, _ticks, _start = combat._status_effect_runtime_program(
                effect_id
            )
            programs = combat._status_health_programs(
                definition, ticks=True,
            )
        aura_interval = getattr(resolution, "victim_status_tick_interval", None)
        if aura_interval is not None:
            interval = aura_interval
        interval = max(1.0 / SERVER_TICKS_PER_SECOND, float(interval))
        if not programs or interval >= (
            int(definition.duration_ticks) / SERVER_TICKS_PER_SECOND
        ):
            return
        instance_id = int(running[0].field_04)
        timer_key = (
            "victim-status-damage", actor_id, effect_id, instance_id,
        )
        state = SimpleNamespace(
            combat=combat,
            actor_id=actor_id,
            source_actor_id=source_actor_id,
            effect_id=effect_id,
            instance_id=instance_id,
            definition=definition,
            skill_index=int(resolution.skill_index),
            position=tuple(resolution.position),
            interval=interval,
        )
        delay = interval + max(
            0.0,
            float(getattr(definition, "delay_ticks", 0))
            / SERVER_TICKS_PER_SECOND,
        )
        with s.flow_lock:
            current = s.gameplay_victim_status_effect_instances.get(
                (actor_id, effect_id)
            )
            if (
                s.gameplay_combat_state is not combat
                or current is None
                or int(current[0].field_04) != instance_id
                or int(current[0].field_20) != source_actor_id
                or current[1] is None
                or time.perf_counter() + delay > float(current[1]) + 1e-9
                or timer_key in s.gameplay_projectile_timers
            ):
                return
            timer = s.gameplay_deadline_timer(
                delay,
                CharacterService._tick_victim_status_damage,
                args=(s, generation, timer_key, state),
            )
            timer.daemon = True
            s.gameplay_projectile_timers[timer_key] = timer
        timer.start()

    @staticmethod
    def _queue_victim_status_damage_tick(
            s, generation, timer_key, state, *, delay: float) -> None:
        timer = None
        with s.flow_lock:
            if (
                not s.connected
                or s.gameplay_chase_generation != generation
                or s.gameplay_combat_state is not state.combat
            ):
                return
            current = s.gameplay_victim_status_effect_instances.get(
                (state.actor_id, state.effect_id)
            )
            now = time.perf_counter()
            if (
                current is None
                or int(current[0].field_04) != state.instance_id
                or int(current[0].field_20) != state.source_actor_id
                or current[1] is None
                or now + max(0.0, float(delay)) > float(current[1]) + 1e-9
                or timer_key in s.gameplay_projectile_timers
            ):
                return
            timer = s.gameplay_deadline_timer(
                max(0.0, float(delay)),
                CharacterService._tick_victim_status_damage,
                args=(s, generation, timer_key, state),
            )
            timer.daemon = True
            s.gameplay_projectile_timers[timer_key] = timer
        timer.start()

    @staticmethod
    def _tick_victim_status_damage(
            s, generation, timer_key, state) -> None:
        now = time.perf_counter()
        with s.flow_lock:
            current_timer = s.gameplay_projectile_timers.get(timer_key)
            if current_timer is not None and current_timer.args[-1] is not state:
                return
            s.gameplay_projectile_timers.pop(timer_key, None)
            combat = s.gameplay_combat_state
            character = s.gameplay_character
            inventory = s.gameplay_inventory
            running = s.gameplay_victim_status_effect_instances.get(
                (state.actor_id, state.effect_id)
            )
            valid = (
                s.connected
                and generation == s.gameplay_chase_generation
                and combat is state.combat
                and character is not None
                and inventory is not None
                and running is not None
                and int(running[0].field_04) == state.instance_id
                and int(running[0].field_20) == state.source_actor_id
                and running[1] is not None
                and now <= float(running[1]) + 1e-9
            )
            gm_invulnerable = bool(
                getattr(s, "gameplay_gm_invulnerable", False)
            )
        if not valid:
            return

        # A temporary Damage lock (for example the revive shield) suppresses
        # this tick but does not consume the remaining effect duration.
        if gm_invulnerable or CharacterService._player_victim_feature_locked(
            s, "damage"
        ):
            CharacterService._queue_victim_status_damage_tick(
                s, generation, timer_key, state,
                delay=state.interval,
            )
            return

        modifier_sources = CharacterService._active_skill_modifier_sources(s)
        target_stats = calculate_player_combat_stats(
            combat.encounter.static_database_path,
            cache_owner=s,
            class_name=CLASS_NAMES.get(
                int(getattr(character, "class_id", 0)), "mage"
            ),
            level=max(1, int(getattr(character, "level", 1))),
            inventory=inventory,
            modifier_sources=modifier_sources,
        )
        with combat.lock:
            source = combat.monsters.get(state.source_actor_id)
        if source is None:
            return
        difficulty = max(
            int(getattr(s, "gameplay_map_difficulty", 0) or 0),
            int(getattr(s, "gameplay_scaling_difficulty", 0) or 0),
            int(getattr(combat.encounter, "scaling_difficulty", 0) or 0),
        )
        defense = dict(incoming_damage_multipliers_for_opponent(
            prime_player_combat_database(
                combat.encounter.static_database_path
            ),
            target_stats,
            opponent_level=max(1, int(getattr(source, "level", 1) or 1)),
            difficulty=difficulty,
        ))
        with s.flow_lock:
            running = s.gameplay_victim_status_effect_instances.get(
                (state.actor_id, state.effect_id)
            )
            if (
                running is None
                or int(running[0].field_04) != state.instance_id
                or int(running[0].field_20) != state.source_actor_id
                or running[1] is None
                or time.perf_counter() > float(running[1]) + 1e-9
            ):
                return
        with combat.lock:
            health = combat.player_health.get(state.actor_id)
            if health is None or health[0] <= 0:
                return
            previous, maximum = map(int, health)
            programs = combat._status_health_programs(
                state.definition, ticks=True,
            )
            requested = combat._monster_aura_program_damage(
                state.source_actor_id,
                programs,
                maximum,
                defense,
                time.perf_counter(),
            )
            stack_count = min(
                max(1, int(state.definition.max_stack_size)),
                max(1, int(running[0].field_18) + 1),
            )
            requested *= stack_count
            current_health = max(0, previous - requested)
            damage = previous - current_health
            if damage > 0:
                health[0] = current_health
                if state.actor_id == combat.player_actor_id:
                    combat.player_current_health = current_health
                combat.note_player_attacked(state.actor_id, now=time.perf_counter())
        if damage > 0:
            CharacterService._cancel_home_teleport(
                s, "periodic status damage",
            )
            CharacterService._cancel_respawn_protection(s)
            resolution = DamageResolution(
                target_actor_id=state.actor_id,
                attacker_actor_id=state.source_actor_id,
                current_health=current_health,
                maximum_health=maximum,
                damage=damage,
                killed=current_health <= 0,
                position=state.position,
                server_tick=int(s.gameplay_chase_server_tick) & 0xFFFFFFFF,
                hit_tags=tuple(dict.fromkeys(
                    type_id
                    for _kind, _amount, damage_type in programs
                    for type_id in damage_type_ids(damage_type)
                )),
                skill_index=state.skill_index,
                source_actor_id=state.source_actor_id,
                periodic_damage=True,
            )
            published = CharacterService._send_combat_resolution(
                s, resolution, label="victim-status-damage-tick",
            )
            if published:
                resolution = published[0]
            with CharacterService._player_vitals_publication_lock(s):
                current, maximum = CharacterService._latest_player_vitals(
                    s,
                    _player_world_actor_id(s),
                    resolution.current_health,
                    resolution.maximum_health,
                )
                with s.flow_lock:
                    if s.gameplay_inventory is not None:
                        s.gameplay_inventory.health_points = float(current)
                        current_resource = float(
                            s.gameplay_inventory.secondary_resource
                        )
                    else:
                        current_resource = 0.0
                _note_published_vitals(
                    s, current_health=current, maximum_health=maximum,
                )
                packet = encode_actor_stats_update_batch(
                    ActorStatsUpdate(current, current_resource),
                    actor_id=_player_world_actor_id(s),
                )
                s.send_reliable_ordered(
                    packet,
                    track=True,
                    label="victim-status-vitals-reconciled",
                )
        CharacterService._queue_victim_status_damage_tick(
            s, generation, timer_key, state,
            delay=state.interval,
        )

    @staticmethod
    def _expire_victim_status_effect(
            s, generation, timer_key, actor_id, effect_id, entry,
            expected_expiry):
        reschedule = None
        damage_timer = None
        now = time.perf_counter()
        key = (int(actor_id), int(effect_id))
        instance_id = int(entry.field_04)
        with s.flow_lock:
            current = s.gameplay_victim_status_effect_instances.get(key)
            if (
                not s.connected
                or generation != s.gameplay_chase_generation
                or current is None
                or int(current[0].field_04) != instance_id
                or current[1] is None
                or abs(float(current[1]) - float(expected_expiry)) > 1e-6
            ):
                s.gameplay_projectile_timers.pop(timer_key, None)
                return
            if float(expected_expiry) > now:
                reschedule = s.gameplay_deadline_timer(
                    float(expected_expiry) - now,
                    CharacterService._expire_victim_status_effect,
                    args=(
                        s, generation, timer_key, int(actor_id),
                        int(effect_id), entry, float(expected_expiry),
                    ),
                )
                reschedule.daemon = True
                s.gameplay_projectile_timers[timer_key] = reschedule
            else:
                s.gameplay_projectile_timers.pop(timer_key, None)
                s.gameplay_victim_status_effect_instances.pop(key, None)
                damage_timer = s.gameplay_projectile_timers.pop(
                    (
                        "victim-status-damage", int(actor_id), int(effect_id),
                        instance_id,
                    ),
                    None,
                )
                server_tick = int(s.gameplay_chase_server_tick) & 0xFFFFFFFF
                removal = replace(
                    entry,
                    field_0c=server_tick,
                    field_08=server_tick,
                    field_10=0,
                    field_14=SERVER_TICKS_PER_SECOND,
                    field_25=False,
                    field_26=False,
                    field_39=False,
                    has_details=False,
                    values=(),
                    field_38=False,
                    field_3c=0xFF,
                    shape_values=(),
                )
        if reschedule is not None:
            reschedule.start()
            return
        if damage_timer is not None:
            damage_timer.cancel()

        value = StatusEffect(False, (removal,))
        wire_actor_id = (
            _player_world_actor_id(s)
            if int(actor_id) == LOCAL_PLAYER_ACTOR_ID
            else int(actor_id)
        )
        s.send_reliable_ordered(
            encode_status_effect_batch(value, actor_id=wire_actor_id),
            track=True,
            label="victim-status-expired",
        )
        if s.gameplay_presence_callback is not None:
            s.gameplay_presence_callback(s, ("status_effects", (value,)))

    @staticmethod
    def _expire_runtime_status_effect(s, generation, entry, expected_expiry):
        reschedule = None
        ended_naturally = False
        now = time.perf_counter()
        instance_id = int(entry.field_04)
        timer_key = ('runtime-effect-expire', instance_id)
        with s.flow_lock:
            runtime = s.gameplay_runtime_status_effects.get(instance_id)
            if runtime is not None:
                current_entry, current_expiry = runtime
                # A capped refresh reuses its instance id. An old deadline
                # must never remove the refreshed occurrence.
                if (
                    current_expiry is None
                    or abs(float(current_expiry) - float(expected_expiry)) > 1e-6
                    or int(current_entry.effect_id) != int(entry.effect_id)
                    or int(current_entry.field_18) != int(entry.field_18)
                ):
                    return
            if not s.connected or generation != s.gameplay_chase_generation:
                s.gameplay_projectile_timers.pop(timer_key, None)
                return
            if float(expected_expiry) > now:
                reschedule = s.gameplay_deadline_timer(
                    float(expected_expiry) - now,
                    CharacterService._expire_runtime_status_effect,
                    args=(s, generation, entry, float(expected_expiry)),
                )
                s.gameplay_projectile_timers[timer_key] = reschedule
            else:
                s.gameplay_projectile_timers.pop(timer_key, None)
                s.gameplay_runtime_status_effects.pop(instance_id, None)
                ended_naturally = runtime is not None
            removal = CharacterService._consumable_cleanup_entry(entry, server_tick=s.gameplay_chase_server_tick)
        if reschedule is not None:
            reschedule.start()
            return
        value = StatusEffect(False, (removal,))
        s.send_reliable_ordered(encode_status_effect_batch(value, actor_id=_player_world_actor_id(s)),
                               track=True, label='runtime-status-expired')
        if s.gameplay_presence_callback:
            s.gameplay_presence_callback(s, ('status_effects', (value,)))
        CharacterService._refresh_player_combat_vitals(s, inventory_changed=False)
        if ended_naturally:
            CharacterService._apply_player_status_resource(
                s, (entry,), phase="done",
            )
            combat = getattr(s, "gameplay_combat_state", None)
            effect_name = str(getattr(combat, "_status_effect_names", {}).get(
                int(entry.effect_id), "",
            )).casefold() if combat is not None else ""
            if effect_name == "e_chr_challenge_freeze_debuff_effect":
                actor_id = _player_world_actor_id(s)
                with s.flow_lock:
                    inventory = s.gameplay_inventory
                with combat.lock:
                    health = combat.player_health.get(int(actor_id))
                    if health is not None and int(health[0]) > 0:
                        maximum = max(1, int(health[1]))
                        health[0] = 0
                        combat.player_current_health = 0
                        killed_by_debuff = True
                    else:
                        maximum = int(health[1]) if health is not None else 1
                        killed_by_debuff = False
                if killed_by_debuff:
                    with s.flow_lock:
                        if inventory is not None:
                            inventory.health_points = 0.0
                            current_resource = float(inventory.secondary_resource)
                        else:
                            current_resource = 0.0
                    packet = encode_actor_stats_update_batch(
                        ActorStatsUpdate(0, current_resource),
                        actor_id=actor_id,
                    )
                    s.send_reliable_ordered(
                        packet, track=True,
                        label="christmas-challenge-debuff-death",
                    )
                    CharacterService._notify_player_death(s)

    @staticmethod
    def _schedule_player_status_ticks(
            s: Session, *, instance_id: int, definition,
            repeat_until_expiry: bool = False) -> None:
        """Schedule authored health, resource, or cooldown ticks."""

        with s.flow_lock:
            combat = s.gameplay_combat_state
            character = s.gameplay_character
            if combat is None or character is None:
                return
            generation = s.gameplay_chase_generation

        # Never wait for the shared simulation lock while retaining a session
        # flow lock.  The monster worker uses the opposite order for its
        # authoritative map mutation, so the old nesting could complete an
        # AB-BA deadlock with a peer's status-effect deadline.
        with combat.lock:
            program = combat.player_status_heal_program(definition)
            needs_tick_program = (
                program is None
                or "currskillresource" in getattr(
                    definition, "modifier_kinds", ()
                )
            )
            if needs_tick_program:
                cooldown_interval, tick_modifiers, _start = (
                    combat._status_effect_runtime_program(
                        definition.effect_id
                    )
                )
            else:
                cooldown_interval, tick_modifiers = 1.0, ""
        tick_kinds = {
            raw.partition(":")[0].strip().casefold()
            for raw in str(tick_modifiers).split(";")
            if raw.strip()
        }
        resource_definition = (
            definition if "currskillresource" in tick_kinds else None
        )
        lightning_wave = definition.resource_id == "item_pw_sigrismarr_ranger_bonus" and "minion" in tick_kinds
        if program is None:
            if not lightning_wave and not tick_kinds & {
                "activecooldown", "actorcooldownreset", "actorstatuseffect",
                "currskillresource",
            }:
                return
            interval = max(1.0 / SERVER_TICKS_PER_SECOND, cooldown_interval)
            duration = max(0, definition.duration_ticks) / SERVER_TICKS_PER_SECOND
            count = int(math.floor(duration / interval + 1e-6))
            if lightning_wave:
                # Its terminal Minion instruction owns the expiry boundary.
                count = max(0, math.ceil(duration / interval) - 1)
            if count <= 0:
                return
            program = (interval, 0.0, count, definition.delay_ticks / SERVER_TICKS_PER_SECOND)
        interval, fraction, count, delay = program

        with s.flow_lock:
            if (
                not s.connected
                or s.gameplay_combat_state is not combat
                or s.gameplay_character is not character
                or s.gameplay_chase_generation != generation
            ):
                return
            timer_key = ("player-status-tick", int(instance_id))
            old_timer = s.gameplay_projectile_timers.pop(timer_key, None)
            timer = s.gameplay_deadline_timer(
                max(0.0, delay + interval),
                CharacterService._tick_player_status_effect,
                args=(
                    s,
                    generation,
                    timer_key,
                    int(instance_id),
                    float(interval),
                    float(fraction),
                    int(count),
                    resource_definition,
                    bool(repeat_until_expiry),
                    definition if lightning_wave else None,
                ),
            )
            timer.daemon = True
            s.gameplay_projectile_timers[timer_key] = timer
        if old_timer is not None:
            old_timer.cancel()
        timer.start()

    @staticmethod
    def _tick_player_status_effect(
            s: Session, generation: int, timer_key,
            instance_id: int, interval: float,
            fraction: float, remaining_ticks: int,
            resource_definition=None,
            repeat_until_expiry: bool = False, lightning_wave=None) -> None:
        replacement = None
        healing_transition = None
        cooldown_catalog = None
        with s.flow_lock:
            combat = s.gameplay_combat_state
            character = s.gameplay_character
            runtime = s.gameplay_runtime_status_effects.get(instance_id)
            if (
                not s.connected
                or generation != s.gameplay_chase_generation
                or combat is None
                or character is None
                or runtime is None
                or (runtime[1] is not None and time.perf_counter() > runtime[1] + 0.05)
            ):
                s.gameplay_projectile_timers.pop(timer_key, None)
                return
            actor_id = (
                s.gameplay_remote_actor_id
                or CharacterService._remote_actor_id(character.character_id)
            )
        path = getattr(getattr(combat, "encounter", None), "static_database_path", DEFAULT_STATIC_DB_PATH)
        if getattr(runtime[0], "effect_id", None) is not None:
            cooldown_catalog = load_status_modifier_catalog(path)

        # Keep the shared combat mutation disjoint from the session flow
        # lock. The monster simulation takes those locks as one critical
        # section, and the former flow -> combat nesting here was the second
        # participant in the live AB-BA deadlock.
        previous = current = maximum = 0
        if fraction:
            with combat.lock:
                previous = combat.player_health.get(
                    actor_id,
                    [combat.player_maximum_health],
                )[0]
                current, maximum = combat.heal_player_relative(
                    actor_id, fraction
                )

        if resource_definition is not None:
            from dso_server.services.player_resources import (
                PlayerResourceService,
            )
            PlayerResourceService._apply_player_status_resource(
                s,
                (resource_definition,),
                ticks=True,
                show_combat_text=False,
            )

        with s.flow_lock:
            runtime = s.gameplay_runtime_status_effects.get(instance_id)
            if (
                not s.connected
                or generation != s.gameplay_chase_generation
                or s.gameplay_combat_state is not combat
                or s.gameplay_character is not character
                or runtime is None
                or (runtime[1] is not None and time.perf_counter() > runtime[1] + 0.05)
            ):
                s.gameplay_projectile_timers.pop(timer_key, None)
                return
            if cooldown_catalog is not None:
                apply_skill_cooldown_effect_locked(
                    s, runtime[0], path, tick=True, catalog=cooldown_catalog,
                )
            recovered = int(current) - int(previous)
            if recovered > 0:
                next_tick = max(
                    int(s.gameplay_chase_server_tick),
                    int(s.gameplay_last_heal_server_tick) + 1,
                ) & 0xFFFFFFFF
                s.gameplay_last_heal_server_tick = next_tick
                if s.gameplay_inventory is not None:
                    s.gameplay_inventory.health_points = float(current)
                healing_transition = (
                    current, maximum, recovered, next_tick
                )
            remaining_ticks -= 1
            expires_at = runtime[1]
            if (
                (repeat_until_expiry or remaining_ticks > 0)
                and (
                    expires_at is None
                    or time.perf_counter() + interval <= expires_at + 0.05
                )
            ):
                replacement = s.gameplay_deadline_timer(
                    interval,
                    CharacterService._tick_player_status_effect,
                    args=(
                        s,
                        generation,
                        timer_key,
                        instance_id,
                        interval,
                        fraction,
                        remaining_ticks,
                        resource_definition,
                        bool(repeat_until_expiry),
                        lightning_wave,
                    ),
                )
                replacement.daemon = True
                s.gameplay_projectile_timers[timer_key] = replacement
            else:
                s.gameplay_projectile_timers.pop(timer_key, None)
        if replacement is not None:
            replacement.start()
        if lightning_wave is not None:
            CharacterService._spawn_socket_status_minions(
                s, lightning_wave, server_tick=s.gameplay_chase_server_tick,
            )
        if not getattr(runtime[0], "item_set_program", False):
            children = combat.player_status_tick_effects(int(runtime[0].effect_id))
            if children:
                CharacterService._send_player_skill_status_effects(
                    s, children, server_tick=int(s.gameplay_chase_server_tick),
                    label="player-status-tick-children",
                )
        if healing_transition is not None:
            current, maximum, recovered, tick = healing_transition
            CharacterService._send_player_heal_transition(
                s,
                current_health=current,
                maximum_health=maximum,
                recovered=recovered,
                server_tick=tick,
                label="player-status-heal",
            )

    @staticmethod
    def _send_entity_status_effects(
            s: Session, definitions, *, actor_id: int,
            server_tick: int, label: str,
            position: tuple[float, float, float] | None = None,
            yaw: float = 0.0) -> None:
        if not definitions or STATUS_EFFECTS_DISABLED:
            return
        with s.flow_lock:
            commands = []
            removals = []
            consumed_this_batch: set[tuple[int, int]] = set()
            applied_at = time.perf_counter()
            cache = s.gameplay_victim_status_effect_instances
            for definition in definitions:
                duration = int(definition.duration_ticks)
                if duration <= 0:
                    continue
                effect_id = int(definition.effect_id)
                key = (int(actor_id), effect_id)
                if key in consumed_this_batch:
                    continue
                created, removed, consumed = (
                    CharacterService._advance_status_effect_instance(
                        s,
                        cache,
                        key,
                        definition,
                        actor_id=int(actor_id),
                        source_actor_id=int(actor_id),
                        server_tick=int(server_tick),
                        applied_at=applied_at,
                        position=position,
                        yaw=float(yaw),
                    )
                )
                commands.append(
                    StatusEffectServerCommand(
                        StatusEffect(False, (created,)), int(actor_id)
                    )
                )
                if removed is not None:
                    removals.append(removed)
                if consumed:
                    consumed_this_batch.add(key)
            if removals:
                commands.append(
                    StatusEffectServerCommand(
                        StatusEffect(False, tuple(removals)), int(actor_id)
                    )
                )
        if not commands:
            return
        s.send_reliable_ordered(
            encode_status_effect_command_batch(
                StatusEffectCommandBatch(tuple(commands))
            ),
            track=True,
            label=label,
        )
