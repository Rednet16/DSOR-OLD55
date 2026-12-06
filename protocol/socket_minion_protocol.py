"""Cached construction metadata for minions spawned by socket effects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sqlite3

from dso_server.runtime import resident_content
from dso_server.gameplay.player_summon_lifecycle import (
    load_player_summon_aura,
    summon_startup_seconds,
)
from dso_server.gameplay.status_modifier_runtime import parse_modifier_program


SERVER_TICKS_PER_SECOND = 25.0
SOCKET_SUMMON_OWNER_RANGE = 40.0


@dataclass(frozen=True)
class SocketMinionDefinition:
    """Duck-compatible ``PlayerSummonDefinition`` for a status modifier."""

    skill_index: int
    skill_resource_id: str
    monster_template_id: str
    client_monster_template_id: str
    amount: int
    limit: int
    category: str
    spawn_delay_seconds: float
    lifetime_seconds: float
    despawn_duration_seconds: float
    owner_despawn_range: float
    spawn_offset: tuple[float, float, float, float]
    attack_skill_database_index: int | None
    attack_skill_index: int | None
    attack_skill_type: str
    attack_interval_seconds: float
    attack_playback_interval_seconds: float
    attack_playback_enabled: bool
    attack_initial_delay_seconds: float
    attack_loop_start_frame: int
    attack_motion_unblock_frame: int
    attack_skill_unblock_frame: int
    aura: object | None
    location_visual_effects: tuple = ()
    move_speed: float = 0.0
    aggro_range: float = 0.0
    heal_fraction: float = 0.0
    heal_radius: float = 0.0
    heal_interval_seconds: float = 1.0
    taunt_radius: float = 0.0
    support_status_effects: tuple = ()
    stationary: bool = False
    startup_duration_seconds: float = 0.0
    follows_owner: bool = False
    map_companion: bool = False
    movement_locked: bool = False
    map_level_scaling: bool = False
    map_scaling_difficulty: int = 0
    attack_cooldown_seconds: float = 0.0
    patrol_points: tuple[tuple[float, float, float], ...] = ()


def _skill_ids(encoded: str) -> tuple[str, ...]:
    return tuple(
        raw.partition(":")[0].strip()
        for raw in str(encoded or "").replace(";", ",").split(",")
        if raw.partition(":")[0].strip()
    )


def _taunt_radius(
    database: sqlite3.Connection,
    monster_template_id: str,
    aggro_range: float,
) -> float:
    """Resolve taunt behavior authored on a status-minion template.

    Some minions taunt through an aura child, while Dragan's Black Knight
    carries a direct ``Taunt`` status with no authored radius. For that form,
    use the monster's own aggro range as the area in which it draws enemies.
    """

    template = database.execute(
        "SELECT COALESCE(PermanentStatusEffect, '') "
        "FROM _Template_Monster WHERE Id=? LIMIT 1",
        (monster_template_id,),
    ).fetchone()
    radius = 0.0
    if template is None:
        return radius

    def has_taunt(modifiers: str) -> bool:
        return any(
            instruction.kind.casefold() == "taunt"
            for instruction in parse_modifier_program(modifiers)
        )

    for effect_id in str(template[0] or "").split(";"):
        effect_id = effect_id.strip()
        if not effect_id:
            continue
        effect = database.execute(
            "SELECT COALESCE(StartModifiers, ''), COALESCE(AuraRadius, 0), "
            "COALESCE(AuraEffectId, '') FROM _Template_StatusEffect "
            "WHERE Id=? LIMIT 1",
            (effect_id,),
        ).fetchone()
        if effect is None:
            continue
        if has_taunt(str(effect[0] or "")):
            radius = max(radius, max(0.0, float(aggro_range)))
        aura_radius = max(0.0, float(effect[1] or 0.0))
        for child_id in str(effect[2] or "").split(";"):
            child_id = child_id.strip()
            if not child_id:
                continue
            child = database.execute(
                "SELECT COALESCE(StartModifiers, '') "
                "FROM _Template_StatusEffect WHERE Id=? LIMIT 1",
                (child_id,),
            ).fetchone()
            if child is not None and has_taunt(str(child[0] or "")):
                radius = max(radius, aura_radius)
    return radius


@lru_cache(maxsize=128)
def load_socket_minion_definition(
    database_path: str | Path,
    monster_template_id: str,
    amount: int,
    offset: tuple[float, float, float, float],
) -> SocketMinionDefinition | None:
    """Resolve one generated ``Minion`` instruction without hot-path I/O."""

    path = resident_content.resolved(database_path)
    monster_template_id = str(monster_template_id).strip()
    if not resident_content.is_file(path) or not monster_template_id:
        return None
    with sqlite3.connect(
        f"file:{path.as_posix()}?mode=ro", uri=True
    ) as database:
        row = database.execute(
            """
            SELECT COALESCE(LifeTime, 0), COALESCE(Skills, ''),
                   COALESCE(DespawnDuration, 0),
                   COALESCE(RunSpeed, 0), COALESCE(AggroRange, 0),
                   COALESCE(StartupDuration, 0), COALESCE(Graphics, ''),
                   COALESCE(StartAnimationState, ''), COALESCE(SummonSequence, '')
            FROM _Template_Monster WHERE Id=? LIMIT 1
            """,
            (monster_template_id,),
        ).fetchone()
        if row is None:
            return None
        aggro_range = max(0.0, float(row[4] or 0.0))
        attack_row = None
        for skill_id in _skill_ids(row[1]):
            attack_row = database.execute(
                """
                SELECT rowid - 1, COALESCE(SkillType, ''),
                       COALESCE(SkillUnblockFrame, 0),
                       COALESCE(HitFrame, 0),
                       COALESCE(LoopStartFrame, 0),
                       COALESCE(MotionUnblockFrame, 0),
                       COALESCE(ExecuteSequenceMapping, ''), COALESCE(CoolDown, 0)
                FROM _Template_Skill WHERE Id=? LIMIT 1
                """,
                (skill_id,),
            ).fetchone()
            if attack_row is not None:
                break
        aura = load_player_summon_aura(database, monster_template_id)
        taunt_radius = _taunt_radius(
            database, monster_template_id, aggro_range
        )
    attack_index = int(attack_row[0]) if attack_row is not None else None
    attack_type = str(attack_row[1]) if attack_row is not None else ""
    skill_unblock = max(0, int(attack_row[2])) if attack_row else 0
    hit_frame = max(0, int(attack_row[3])) if attack_row else 0
    loop_start = max(0, int(attack_row[4])) if attack_row else 0
    motion_unblock = max(0, int(attack_row[5])) if attack_row else 0
    sequence = str(attack_row[6]).strip() if attack_row else ""
    attack_interval = max(
        0.2,
        (
            hit_frame if attack_type == "Sustained" else skill_unblock
        ) / SERVER_TICKS_PER_SECOND,
    )
    lightning_avenger = monster_template_id == "itemset_lightning_avenger"
    count = max(1, int(amount))
    normalized_offset = tuple(float(value) for value in offset)
    if len(normalized_offset) != 4:
        normalized_offset = (0.0, 0.0, 0.0, 0.0)
    return SocketMinionDefinition(
        skill_index=attack_index or 0,
        skill_resource_id=f"socket_minion:{monster_template_id}",
        monster_template_id=monster_template_id,
        client_monster_template_id=monster_template_id,
        amount=count,
        limit=count,
        category=f"socket:{monster_template_id}",
        spawn_delay_seconds=0.0,
        lifetime_seconds=max(0.0, float(row[0] or 0.0)),
        despawn_duration_seconds=max(0.0, float(row[2] or 0.0)),
        owner_despawn_range=SOCKET_SUMMON_OWNER_RANGE,
        spawn_offset=normalized_offset,
        attack_skill_database_index=attack_index,
        attack_skill_index=attack_index,
        attack_skill_type=attack_type,
        attack_interval_seconds=attack_interval,
        attack_playback_interval_seconds=attack_interval,
        attack_playback_enabled=bool(
            lightning_avenger or (sequence and sequence.casefold() != "empty_sequence")
        ),
        startup_duration_seconds=summon_startup_seconds(*row[5:9]),
        attack_initial_delay_seconds=0.0,
        attack_loop_start_frame=loop_start,
        attack_motion_unblock_frame=motion_unblock,
        attack_skill_unblock_frame=skill_unblock,
        aura=aura,
        move_speed=(0.0 if monster_template_id.startswith("minion_holysoul_") else max(0.0, float(row[3] or 0.0))),
        aggro_range=aggro_range,
        taunt_radius=taunt_radius,
        movement_locked=lightning_avenger,
        attack_cooldown_seconds=float(attack_row[7]) if lightning_avenger and attack_row else 0.0,
    )


__all__ = ["SocketMinionDefinition", "load_socket_minion_definition"]
