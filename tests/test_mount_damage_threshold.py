"""R225 monster hits interrupt an active ride at 5% of the rider's maximum HP."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dso_server.gameplay.local_combat_state import DamageResolution
from dso_server.gameplay.local_mount_state import BLACK_BEAR_MOUNT, begin_mount_cast, begin_mount_ride
from dso_server.paths import DEFAULT_STATIC_DB_PATH
from dso_server.services.character_server import CharacterServer
from dso_server.tests.test_pvp_matchmaking import _session


@pytest.mark.parametrize("damage,remaining,own_hit,dismounted", [
    (5, 995, True, False),
    (6, 14, True, False),
    (49, 951, True, False),
    (50, 950, True, True),
    (70, 930, True, True),
    (6, 0, True, True),
    (70, 930, False, False),
])
def test_monster_hit_on_mounted_player(damage, remaining, own_hit, dismounted):
    session = _session(51001, 1, "Rider")
    session.gameplay_character.level = 55
    cast = begin_mount_cast(BLACK_BEAR_MOUNT, instance_id=1, start_tick=10)
    ride = begin_mount_ride(cast, instance_id=2)
    session.gameplay_mount_ride = ride
    session.gameplay_persistent_status_effects[ride.instance_id] = ride
    combat = SimpleNamespace(encounter=SimpleNamespace(static_database_path=DEFAULT_STATIC_DB_PATH))
    hit = DamageResolution(
        target_actor_id=session.gameplay_remote_actor_id + (0 if own_hit else 1),
        attacker_actor_id=65540, current_health=remaining, maximum_health=1000,
        damage=damage, killed=remaining == 0, position=(0, 0, 0), server_tick=100,
        hit_tags=(), skill_index=0,
    )
    with patch.object(CharacterServer, "_send_combat_resolution", return_value=(hit,)), \
         patch.object(CharacterServer, "_notify_player_death"), \
         patch.object(CharacterServer, "_refresh_admin_speed"):
        CharacterServer._send_monster_activity_to(session, combat, (), (), (), (hit,))
    assert (session.gameplay_mount_ride is None) == dismounted
    assert (ride.instance_id not in session.gameplay_persistent_status_effects) == dismounted
    assert any(label == "mount-ride-remove" for _, _, label in session.recorder.messages) == dismounted
