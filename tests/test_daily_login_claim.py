from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import Mock

import pytest

from dso_server.paths import DEFAULT_STATIC_DB_PATH
from dso_server.persistence.account_state import AccountStateStore
from dso_server.protocol.character_selection import BitWriter
from dso_server.protocol.commerce_protocol import (
    InventoryFullError, add_purchased_item, load_purchase_item_definition,
)
from dso_server.protocol.inventory_codec import InventoryInfo
from dso_server.protocol.player_init_protocol import (
    CurrencyChanged, ExitInfo, INVENTORY_INFO_COMMAND, decode_server_command_batch,
    encode_server_command_batch,
)
from dso_server.protocol.reward_protocol import (
    DAILY_LOGIN_NOTIFICATION_KIND, NOTIFICATION_COMMAND, daily_login_notification_guid,
)
from dso_server.runtime.transport import Session
from dso_server.services.player_init_world import PlayerInitializationWorld
from dso_server.tests.fixtures.characters import character_server


def accept_packet(guid, payload="", subtype=1, values=(0, 0, 0), timestamp="0000-00-00 00:00:00"):
    writer = BitWriter()
    writer.write_uint8(0x8B)
    writer.write_bytes(NOTIFICATION_COMMAND.to_bytes(2, "little"))
    writer.write_bytes(bytes((2, subtype, DAILY_LOGIN_NOTIFICATION_KIND)))
    writer.write_bytes(len(guid).to_bytes(2, "little"))
    writer.write_bytes(guid)
    for value in values:
        writer.write_uint32_le(value)
    writer.write_string(payload)
    writer.write_string(timestamp)
    return writer.finish()[0]


@pytest.fixture
def daily_session():
    case = unittest.TestCase()
    try:
        server = character_server(case)
        session = Session(("127.0.0.1", 40997), Mock())
        session.gameplay_character = server.character_selection.active_character
        session.gameplay_inventory = InventoryInfo(storage_size=7, extra_storage_size=0)
        session.gameplay_currency_state = CurrencyChanged(100, 1, (0, 0, 0), 0, False)
        session.gameplay_next_item_id = 40
        session.gameplay_persist_callback = lambda s, reason, flush: server._persist_gameplay_session(
            s, reason=reason, flush=flush,
        )
        session.send_reliable_ordered_split = Mock()
        yield server, session
    finally:
        case.doCleanups()


@pytest.mark.parametrize("day,premium", [(2, False), (2, True), (4, False)])
def test_daily_accept_grants_preview_once_and_saves_inventory(daily_session, day, premium):
    server, session = daily_session
    today = datetime.now(timezone.utc).date()
    character_id = session.gameplay_character.character_id
    guid = daily_login_notification_guid(character_id, today)
    session.gameplay_timed_offer_purchases[f"daily-login:{today - timedelta(days=1)}"] = day - 1
    session.gameplay_membership_active = premium
    for template in ("dailylogin_lootbox_day_01", "ammunition_damage_common"):
        definition = load_purchase_item_definition(DEFAULT_STATIC_DB_PATH, template)
        mutation = add_purchased_item(session.gameplay_inventory, definition, 1,
                                      next_item_id=session.gameplay_next_item_id)
        session.gameplay_next_item_id = mutation.next_item_id

    with pytest.raises(ValueError):
        server._handle_notification_action(session, accept_packet(bytes(16), "{}"))
    server._handle_notification_action(session, accept_packet(guid, "{}", subtype=2))
    session.send_reliable_ordered_split.assert_not_called()
    preview = {
        "dailyLoginCount": day, "rewardIndex": day - 1,
        "reward": f"login_reward_{day:02d}_mage_01",
        "premiumReward": f"premium_login_reward_{day:02d}_mage_01",
    }
    packet = accept_packet(guid, json.dumps(preview) if premium else "")
    server._handle_notification_action(session, packet)
    args, kwargs = session.send_reliable_ordered_split.call_args
    updates = decode_server_command_batch(args[0], kwargs["total_bit_length"])
    delta, final = [c.value for c in updates if c.command_id == INVENTORY_INFO_COMMAND]
    assert set(delta.storage_58) == {item.item_id for item in delta.items}
    assert 40 not in delta.storage_58 and not final.storage_58
    assert delta.changed_item_ids == [41]
    server._handle_notification_action(session, packet)
    session.send_reliable_ordered_split.assert_called_once()

    reopened = AccountStateStore(server.account_store.path)
    try:
        saved = reopened.get(character_id)
    finally:
        reopened.close()
    expected = {
        "dailylogin_lootbox_day_01": 1, f"dailylogin_lootbox_day_{day:02d}": 1,
        "ammunition_damage_common": 51 if day == 2 else 151,
    }
    if premium:
        expected["dailylogin_lootbox_premium"] = 1
    assert {i.template_id: i.amount for i in saved.inventory.items} == expected
    assert saved.currency.andermant == (125 if day == 4 else 100)
    assert saved.timed_offer_purchases[f"daily-login:{today}"] == day


def test_daily_accept_retries_after_insufficient_space(daily_session):
    server, session = daily_session
    today = datetime.now(timezone.utc).date()
    session.gameplay_timed_offer_purchases[f"daily-login:{today - timedelta(days=1)}"] = 1
    session.gameplay_membership_active = False
    session.gameplay_inventory.storage_size = 1
    packet = accept_packet(daily_login_notification_guid(session.gameplay_character.character_id, today))
    with pytest.raises(InventoryFullError):
        server._handle_notification_action(session, packet)
    assert not session.gameplay_inventory.items
    assert f"daily-login:{today}" not in session.gameplay_timed_offer_purchases
    session.gameplay_inventory.storage_size = 2
    server._handle_notification_action(session, packet)
    assert len(session.gameplay_inventory.items) == 2


def test_day_four_widget_confirm_grants_once_and_clears_notice_on_map_reload(daily_session):
    server, session = daily_session
    session.gameplay_mode = True
    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)
    session.gameplay_timed_offer_purchases[f"daily-login:{yesterday}"] = 3
    server._persist_gameplay_session(session, reason="previous login", flush=True)
    def enter_map():
        state = server._resolve_initialization_character(session)
        server._resolve_initialization_inventory(state)
        server._encode_initialization_new_player(state)
        server._resolve_initialization_talents(state)
        server._resolve_initialization_persistent_effects(session, state)
        server._resolve_initialization_vitals(state)
        server._apply_initialization_state(session, state)
        world = PlayerInitializationWorld((), ExitInfo(()), None, None, (), None, frozenset())
        return server._build_initialization_commands(session, state, world)

    commands = enter_map()
    notice = next(c for c in commands if c.command_id == NOTIFICATION_COMMAND and c.value.entries)
    decoded, = decode_server_command_batch(*encode_server_command_batch((notice,)))
    entry = next(e for e in decoded.value.entries if e.kind == DAILY_LOGIN_NOTIFICATION_KIND)
    assert json.loads(entry.payload)["dailyLoginCount"] == 4
    packet = accept_packet(entry.instance_guid, entry.payload, subtype=3,
                           values=entry.values, timestamp=entry.timestamp)
    server._dispatch_char_op_now(session, packet)
    server._dispatch_char_op_now(session, packet)
    saved = server.account_store.get(session.gameplay_character.character_id)
    amounts = {item.template_id: item.amount for item in saved.inventory.items}
    assert amounts["dailylogin_lootbox_day_04"] == 1
    assert amounts["ammunition_damage_common"] == 150
    assert saved.timed_offer_purchases[f"daily-login:{today}"] == 4
    assert all(e.kind != DAILY_LOGIN_NOTIFICATION_KIND for c in enter_map()
               if c.command_id == NOTIFICATION_COMMAND for e in c.value.entries)
