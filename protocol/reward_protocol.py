"""Typed premium-store, spender-reward, and daily-login helpers."""

from __future__ import annotations

from dso_server.runtime import resident_content
from dso_server.protocol.command_ids import command_id, UNAVAILABLE_COMMAND_ID
from dataclasses import dataclass
from contextlib import closing
import json
import uuid
from datetime import date, timedelta
from pathlib import Path
import re
import sqlite3

from dso_server.gameplay.moon_attire import (
    FULL_MOON_ATTIRE, MOON_ATTIRE_BY_PRODUCT, NEW_MOON_ATTIRE,
    WINTER_ATTIRE,
)
from dso_server.protocol.character_selection import BitReader, BitWriter, CLASS_NAMES
from dso_server.protocol.commerce_protocol import (
    PurchaseItemDefinition,
    load_purchase_item_definition,
)
from dso_server.protocol.gameplay_protocol import OCPMethod, OCPOffer
from dso_server.protocol.membership_protocol import (
    DELUXE_MEMBERSHIP,
    PREMIUM_MEMBERSHIP,
)


ACCEPTED_TIER_SPENDER_COMMAND = command_id("Commands::AcceptedTierSpenderChallengesCommand", 0x0139)
# Client-only request. Retail calls this Commands::ShuffleTierSpenderDeals;
# unlike server commands it is absent from the generated command-id dump.
SHUFFLE_TIER_SPENDER_DEALS_COMMAND = UNAVAILABLE_COMMAND_ID
NOTIFICATION_COMMAND = command_id("Commands::NotificationCommand", 0x0088)
ACTIVITY_SIGNIN_PROTOCOL_COMMAND = UNAVAILABLE_COMMAND_ID
OCP_BOOKING_COMMAND = command_id("Commands::OCPBookingCommand", 0x010F)
# dro_client64.exe NotificationType::FromString (0x140912030) maps:
# 13=maprework, 14=bookingconfirmation, 15=negativebooking, 16=ingamebookingconfirmation.
# IngameBookingConfirmation (16) renders bookingReceivedIngame + itemsAdded.
OCP_BOOKING_NOTIFICATION_KIND = 16
OCP_BOOKING_NOTIFICATION_VALUES = (0, 0x06A7EB00, 0x06A7EB00)
OCP_PENDING_PREFIX = 'ocp-pending:'
OCP_COMPLETED_PREFIX = 'ocp-completed:'
REDEEM_VOUCHER_COMMAND = command_id("Commands::RedeemVoucherCommand", 0x0110)
REDEEM_VOUCHER_RESPONSE_COMMAND = command_id("Commands::RedeemVoucherResponseCommand", 0x0111)
# ShopWidget clears the code box on 0 and shows its own localized general error
# on -1/500. Every other status only shows the message, so these are the
# server's own voucher status codes.
VOUCHER_REDEEMED = 0
VOUCHER_FAILED = -1
VOUCHER_INVALID = 1
VOUCHER_ALREADY_USED = 2
VOUCHER_NOT_ELIGIBLE = 3
VOUCHER_TOO_MANY_ATTEMPTS = 4


@dataclass(frozen=True)
class RedeemVoucherResponse:
    """Answer to a voucher code; the client shows ``message`` verbatim."""

    message: str
    status: int
    action: str = ''
    url: str = ''


@dataclass(frozen=True)
class NotificationAction:
    notification_type: int
    subtype: int
    kind: int
    instance_guid: bytes
    values: tuple[int, int, int]
    payload: dict
    timestamp: str


@dataclass(frozen=True)
class OCPBookingRequest:
    offer_id: str
    payment_method: str


@dataclass(frozen=True)
class OCPBookingReward:
    offer_id: str
    item_id: str
    amount: int
    rarity: str = 'Common'
    # Package purchases can grant several inventory items while retaining the
    # first item in the legacy fields used by single-item callers.
    items: tuple[tuple[str, int, str], ...] = ()

    @property
    def grants(self) -> tuple[tuple[str, int, str], ...]:
        return self.items or ((self.item_id, self.amount, self.rarity),)


CHARACTER_ALTERATION_PRODUCT_KEY = '7_characterStyleEdit_1.0000_0_NONE'
DTU_EVENT_ATTIRE_PRODUCT_KEY = '8_event_pass_dtu_1.0000_0_NONE'
DTU_UNLOCK_VICTORY_PRODUCT_KEY = '101_dtu216_med_1.0000_0_NONE'
DTU_ROAD_TO_TRIUMPH_PRODUCT_KEY = '101_dtu216_big_1.0000_0_NONE'
DTU_KEY_OF_DEFEAT_PRODUCT_KEY = '8_dtu_rf_key_1.0000_0_NONE'
DTU_GREATER_HONOR_RUSH_PRODUCT_KEY = '8_dtu_c_buff_03_1.0000_0_NONE'
DTU_OCP_PRODUCT_KEYS = frozenset({
    DTU_EVENT_ATTIRE_PRODUCT_KEY,
    DTU_UNLOCK_VICTORY_PRODUCT_KEY,
    DTU_ROAD_TO_TRIUMPH_PRODUCT_KEY,
    DTU_KEY_OF_DEFEAT_PRODUCT_KEY,
    DTU_GREATER_HONOR_RUSH_PRODUCT_KEY,
})
DTU_EVENT_ONLY_OCP_PRODUCT_KEYS = frozenset({
    DTU_EVENT_ATTIRE_PRODUCT_KEY,
    DTU_UNLOCK_VICTORY_PRODUCT_KEY,
    DTU_ROAD_TO_TRIUMPH_PRODUCT_KEY,
    DTU_KEY_OF_DEFEAT_PRODUCT_KEY,
    DTU_GREATER_HONOR_RUSH_PRODUCT_KEY,
})

ANNIVERSARY_OCP_BUNDLE_GROUPS = {
    "8_anniversary_bundle_small_1.0000_0_NONE": "anniversary_bundle_small",
    "8_anniversary_bundle_med_1.0000_0_NONE": "anniversary_bundle_med",
    "8_anniversary_bundle_big_1.0000_0_NONE": "anniversary_bundle_big",
    "8_anniversary_bundle_duria_1.0000_0_NONE": "anniversary_bundle_duria",
    "8_anniversary_bundle_norselands_1.0000_0_NONE": "anniversary_bundle_norselands",
    "8_anniversary_bundle_atlantis_1.0000_0_NONE": "anniversary_bundle_atlantis",
    "8_anniversary_bundle_myrdosch_1.0000_0_NONE": "anniversary_bundle_myrdosch",
    "8_anniversary_bundle_lortac_1.0000_0_NONE": "anniversary_bundle_lortac",
    "8_anniversary_bundle_qaizah_1.0000_0_NONE": "anniversary_bundle_qaizah",
    "8_anniversary_bundle_helios_1.0000_0_NONE": "anniversary_bundle_helios",
    "8_anniversary_bundle_halloween_1.0000_0_NONE": "anniversary_bundle_halloween",
    "8_anniversary_bundle_dragan_1.0000_0_NONE": "anniversary_bundle_dragan",
    "8_anniversary_bundle_xmas_1.0000_0_NONE": "anniversary_bundle_xmas",
}
ANNIVERSARY_EVENT_PASS_PRODUCT_KEY = "8_event_pass_anniversary_1.0000_0_NONE"
ANNIVERSARY_OCP_PRODUCT_KEYS = frozenset((
    *ANNIVERSARY_OCP_BUNDLE_GROUPS,
    ANNIVERSARY_EVENT_PASS_PRODUCT_KEY,
))

# Exact offer-group contents from the release-225 payment package data. The
# client notification includes every item so its receipt and inventory grant
# stay in sync.
_DTU_PACKAGE_GRANTS = {
    DTU_UNLOCK_VICTORY_PRODUCT_KEY: (
        ('elemental_dungeon_key', 10, 'Common'),
        ('e_bos_02_circus_teleport_02', 10, 'Common'),
        ('e_bos_02_chest_key', 10, 'Common'),
        ('scaling_dungeon_boss_key_01', 10, 'Common'),
        ('ammunition_damage_rare', 999, 'Rare'),
        ('potion_health_restore_rarity_02', 10, 'Uncommon'),
        ('respawn_soulguardian_1', 10, 'Common'),
    ),
    DTU_ROAD_TO_TRIUMPH_PRODUCT_KEY: (
        ('currency_stickerbook_upgrade', 25, 'Common'),
        ('unique_gem_dtu_weaponmod_buff_00', 2, 'Unique'),
        ('ammunition_damage_epic', 999, 'Epic'),
        ('potion_health_restore_rarity_03', 20, 'Magic'),
        ('respawn_soulguardian_2', 20, 'Common'),
        ('misc_resurrect_partymember_01', 20, 'Common'),
    ),
    DTU_KEY_OF_DEFEAT_PRODUCT_KEY: (
        ('e_bos_02_chest_key', 10, 'Common'),
        ('e_item_teleport_change_01', 200, 'Common'),
    ),
    DTU_GREATER_HONOR_RUSH_PRODUCT_KEY: (
        ('buff_c_progressdrop_boss_bonus_03', 1, 'Magic'),
    ),
}


# Values are (membership tier, duration in days, months displayed in the receipt).
MEMBERSHIP_PACKAGES = {
    "6_premiumgold_1.0000_1_MONTHS": (PREMIUM_MEMBERSHIP, 30, 1),
    "6_premiumgold_1.0000_3_MONTHS": (PREMIUM_MEMBERSHIP, 90, 3),
    "6_premiumgold_1.0000_6_MONTHS": (PREMIUM_MEMBERSHIP, 180, 6),
    "6_premiumgold_1.0000_12_MONTHS": (PREMIUM_MEMBERSHIP, 365, 12),
    "6_deluxe_1.0000_1_MONTHS": (DELUXE_MEMBERSHIP, 30, 1),
    "6_deluxe_1.0000_3_MONTHS": (DELUXE_MEMBERSHIP, 90, 3),
    "6_deluxe_1.0000_6_MONTHS": (DELUXE_MEMBERSHIP, 180, 6),
    "6_deluxe_1.0000_12_MONTHS": (DELUXE_MEMBERSHIP, 365, 12),
}


def membership_package_days(product_key: str) -> tuple[int, int] | None:
    """Return the membership tier and duration for an OCP product key."""

    entry = MEMBERSHIP_PACKAGES.get(str(product_key))
    return (entry[0], entry[1]) if entry is not None else None


def _client_reader(
    payload: bytes, command_id: int, bit_length: int | None = None
) -> BitReader:
    if command_id == UNAVAILABLE_COMMAND_ID:
        raise ValueError('command is unavailable for the selected client build')
    reader = BitReader(payload, len(payload) * 8 if bit_length is None else bit_length)
    if reader.read_uint8() != 0x8B:
        raise ValueError("expected a client command")
    actual = int.from_bytes(reader.read_bytes(2), "little")
    if actual != command_id:
        raise ValueError(f"expected 0x{command_id:04x}, got 0x{actual:04x}")
    return reader


def _finish_padding(reader: BitReader, label: str) -> None:
    if reader.remaining >= 8:
        raise ValueError(f"{label} has {reader.remaining} unread bits")
    if reader.remaining and reader.read_bits(reader.remaining):
        raise ValueError(f"{label} has non-zero padding")


def decode_tier_spender_accept(payload: bytes) -> tuple[str, ...]:
    reader = _client_reader(payload, ACCEPTED_TIER_SPENDER_COMMAND)
    rewards = tuple(
        reader.read_string() for _ in range(reader.read_uint32_le())
    )
    _finish_padding(reader, "AcceptedTierSpender")
    if not rewards or any(not reward for reward in rewards):
        raise ValueError("spender claim must contain reward ids")
    return rewards


def decode_tier_spender_shuffle(
    payload: bytes, bit_length: int | None = None
) -> int:
    """Decode the client's tier shuffle request (one uint32 tier index)."""

    reader = _client_reader(
        payload, SHUFFLE_TIER_SPENDER_DEALS_COMMAND, bit_length
    )
    tier_index = reader.read_uint32_le()
    _finish_padding(reader, "ShuffleTierSpenderDeals")
    if tier_index not in (0, 1, 2):
        raise ValueError(f"invalid tier spender shuffle index {tier_index}")
    return tier_index


def decode_notification_action(payload: bytes) -> NotificationAction:
    reader = _client_reader(payload, NOTIFICATION_COMMAND)
    notification_type = reader.read_uint8()
    if notification_type != 2:
        raise ValueError(
            f"notification action branch {notification_type} is not modeled"
        )
    subtype = reader.read_uint8()
    kind = reader.read_uint8()
    blob_size = int.from_bytes(reader.read_bytes(2), "little")
    instance_guid = reader.read_bytes(blob_size)
    values = tuple(reader.read_uint32_le() for _ in range(3))
    raw_payload = reader.read_string()
    timestamp = reader.read_string()
    _finish_padding(reader, "Notification action")
    try:
        document = {} if not raw_payload and kind == DAILY_LOGIN_NOTIFICATION_KIND else json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        raise ValueError("notification payload is not JSON") from exc
    if not isinstance(document, dict):
        raise ValueError("notification payload must be a JSON object")
    return NotificationAction(
        notification_type,
        subtype,
        kind,
        instance_guid,
        values,
        document,
        timestamp,
    )


def decode_ocp_booking_request(payload: bytes) -> OCPBookingRequest:
    reader = _client_reader(payload, OCP_BOOKING_COMMAND)
    request = OCPBookingRequest(reader.read_string(), reader.read_string())
    _finish_padding(reader, 'OCPBooking')
    if not request.offer_id or not request.payment_method:
        raise ValueError('OCP booking offer and payment method are required')
    return request


def decode_redeem_voucher_request(payload: bytes) -> str:
    reader = _client_reader(payload, REDEEM_VOUCHER_COMMAND)
    code = reader.read_string()
    _finish_padding(reader, 'RedeemVoucher')
    return code


def encode_redeem_voucher_response(
    value: RedeemVoucherResponse, *, actor_id: int = 0
) -> tuple[bytes, int]:
    """Serialize a standalone RedeemVoucherResponseCommand."""

    writer = BitWriter()
    writer.write_uint8(0x84)
    writer.write_bytes(REDEEM_VOUCHER_RESPONSE_COMMAND.to_bytes(2, 'little'))
    writer.write_string(value.message)
    writer.write_uint32_le(value.status & 0xFFFFFFFF)
    writer.write_string(value.action)
    writer.write_string(value.url)
    writer.write_uint32_le(actor_id)
    return writer.finish()


def decode_redeem_voucher_response(
    payload: bytes, bit_length: int
) -> RedeemVoucherResponse:
    reader = BitReader(payload, bit_length)
    if reader.read_uint8() != 0x84:
        raise ValueError('RedeemVoucherResponse is not a server application message')
    if int.from_bytes(reader.read_bytes(2), 'little') != REDEEM_VOUCHER_RESPONSE_COMMAND:
        raise ValueError('RedeemVoucherResponse has the wrong command ID')
    message = reader.read_string()
    status = int.from_bytes(reader.read_bytes(4), 'little', signed=True)
    response = RedeemVoucherResponse(
        message, status, reader.read_string(), reader.read_string()
    )
    reader.read_uint32_le()
    if reader.remaining:
        raise ValueError('RedeemVoucherResponse has unaccounted trailing bits')
    return response


def resolve_ocp_booking_reward(
    offer_id: str, payment_method: str, *, class_id: int | None = None,
    legacy_membership_receipt: bool = False,
    static_database_path: str | Path | None = None,
) -> OCPBookingReward:
    offer_id = str(offer_id)
    payment_method = str(payment_method)
    if payment_method not in {method.name for method in LOCAL_OCP_METHODS}:
        raise ValueError(f'unsupported OCP payment method {payment_method!r}')
    if offer_id not in {offer.product_key for offer in LOCAL_OCP_OFFERS}:
        raise ValueError(f'unknown OCP offer {offer_id!r}')
    if offer_id == CHARACTER_ALTERATION_PRODUCT_KEY:
        return OCPBookingReward(offer_id, 'characterStyleEdit', 1, 'None')
    membership = MEMBERSHIP_PACKAGES.get(offer_id)
    if membership is not None:
        tier, _, months = membership
        plan = 'deluxe' if tier == DELUXE_MEMBERSHIP else 'premium'
        if legacy_membership_receipt:
            if months == 12:
                return OCPBookingReward(offer_id, f'{plan}_teaser_one_year', 1)
            return OCPBookingReward(offer_id, f'{plan}_teaser_one_month', months)
        # The R225 booking widget resolves an item template for its icon.
        return OCPBookingReward(offer_id, f'{plan}_teaser_one_month_consumable_7d', months)
    attire = MOON_ATTIRE_BY_PRODUCT.get(offer_id)
    if attire is not None:
        item_id = attire.item_for_class(CLASS_NAMES.get(class_id, "").casefold())
        if item_id is None:
            raise ValueError("Moon attire requires a supported active character")
        return OCPBookingReward(offer_id, item_id, 1)
    if offer_id == DTU_EVENT_ATTIRE_PRODUCT_KEY:
        class_name = CLASS_NAMES.get(class_id, '').casefold()
        if class_name not in {'warrior', 'mage', 'ranger', 'dwarf'}:
            raise ValueError('Defeat the Undefeatable attire requires a supported active character')
        item_id = f'costume_event_pass_dtu_{class_name}'
        return OCPBookingReward(offer_id, item_id, 1)
    package_grants = _DTU_PACKAGE_GRANTS.get(offer_id)
    if package_grants is not None:
        first_item, first_amount, first_rarity = package_grants[0]
        return OCPBookingReward(
            offer_id, first_item, first_amount, first_rarity,
            package_grants,
        )
    anniversary_group = ANNIVERSARY_OCP_BUNDLE_GROUPS.get(offer_id)
    if offer_id == ANNIVERSARY_EVENT_PASS_PRODUCT_KEY:
        anniversary_group = "event_pass_anniversary"
    if anniversary_group is not None:
        if static_database_path is None:
            raise ValueError(
                "Anniversary OCP bundles require the static database"
            )
        definitions = load_offer_group_rewards(
            static_database_path, anniversary_group
        )
        grants = tuple(
            (entry.item_id, entry.amount, entry.rarity)
            for entry in definitions
        )
        if offer_id == ANNIVERSARY_EVENT_PASS_PRODUCT_KEY:
            class_name = CLASS_NAMES.get(class_id, "").casefold()
            if class_name not in {"warrior", "mage", "ranger", "dwarf"}:
                raise ValueError(
                    "Anniversary event pass requires a supported character"
                )
            grants = tuple(
                grant for grant in grants
                if grant[0].casefold().endswith("_" + class_name)
            )
            if len(grants) != 1:
                raise ValueError(
                    "Anniversary event pass has no class reward"
                )
        if not grants:
            raise ValueError(
                f"Anniversary package {anniversary_group!r} has no rewards"
            )
        first_item, first_amount, first_rarity = grants[0]
        return OCPBookingReward(
            offer_id, first_item, first_amount, first_rarity, grants,
        )
    match = re.fullmatch(
        r'1_realCurrency_(\d+)(?:\.\d+)?_0_NONE', offer_id
    )
    if match is None:
        raise ValueError(f'unsupported OCP offer reward {offer_id!r}')
    amount = int(match.group(1))
    if amount <= 0:
        raise ValueError('OCP reward amount must be positive')
    return OCPBookingReward(offer_id, 'money_rc', amount)


def ocp_booking_pending_key(
    instance_guid: bytes, offer_id: str
) -> str:
    guid = bytes(instance_guid)
    offer_id = str(offer_id)
    if len(guid) != 16:
        raise ValueError('OCP booking GUID must contain 16 bytes')
    if not offer_id or ':' in offer_id:
        raise ValueError('OCP booking offer id is invalid')
    return f'{OCP_PENDING_PREFIX}{guid.hex()}:{offer_id}'


def parse_ocp_booking_pending_key(
    key: str,
) -> tuple[bytes, str] | None:
    key = str(key)
    if not key.startswith(OCP_PENDING_PREFIX):
        return None
    encoded_guid, separator, offer_id = key[
        len(OCP_PENDING_PREFIX):
    ].partition(':')
    if not separator or len(encoded_guid) != 32 or not offer_id:
        return None
    try:
        guid = bytes.fromhex(encoded_guid)
    except ValueError:
        return None
    if len(guid) != 16:
        return None
    return guid, offer_id


def ocp_booking_completed_key(instance_guid: bytes) -> str:
    guid = bytes(instance_guid)
    if len(guid) != 16:
        raise ValueError('OCP booking GUID must contain 16 bytes')
    return f'{OCP_COMPLETED_PREFIX}{guid.hex()}'


def ocp_booking_notification_payload(
    reward: OCPBookingReward, instance_guid: bytes
) -> dict[str, object]:
    return ocp_booking_notification_payloads((reward,), instance_guid)


def ocp_booking_notification_payloads(
    rewards: tuple[OCPBookingReward, ...], instance_guid: bytes
) -> dict[str, object]:
    """Build one OCP booking notification containing multiple rewards."""
    guid = bytes(instance_guid)
    if len(guid) != 16:
        raise ValueError('OCP booking GUID must contain 16 bytes')
    values = tuple(rewards)
    if not values:
        raise ValueError('OCP booking notification must contain a reward')
    items = tuple(
        item
        for reward in values
        for item in reward.grants
    )
    transaction_id = int.from_bytes(guid[:4], 'little') & 0x7FFFFFFF
    return {
        'ingameTransactionId': transaction_id or 1,
        'templates': ';'.join(str(item_id) for item_id, _, _ in items),
        'amounts': ';'.join(str(amount) for _, amount, _ in items),
        'rarities': ';'.join(str(rarity) for _, _, rarity in items),
        'addItems': True,
        'playerCanRejectItem': False,
    }


def decode_activity_signin_request(payload: bytes) -> int:
    """Decode the one-field request used when the login calendar is opened."""

    reader = _client_reader(payload, ACTIVITY_SIGNIN_PROTOCOL_COMMAND)
    operation = reader.read_uint32_le()
    _finish_padding(reader, "ActivitySigninProtocol")
    if operation not in (1, 2):
        raise ValueError(
            f"unsupported ActivitySigninProtocol operation {operation}"
        )
    return operation


@dataclass(frozen=True)
class RewardDefinition:
    claim_id: str
    item_id: str
    amount: int
    rc_needed: int = 0
    rarity: str = "None"


def load_spender_rewards(
    database_path: str | Path, reward_ids: tuple[str, ...]
) -> tuple[RewardDefinition, ...]:
    if len(set(reward_ids)) != len(reward_ids):
        raise ValueError("spender claim contains duplicate reward ids")
    database = sqlite3.connect(str(database_path))
    database.row_factory = sqlite3.Row
    try:
        definitions = []
        for reward_id in reward_ids:
            row = database.execute(
                'SELECT "Items", "ItemAmount", "RCNeeded", "Obsolete" '
                'FROM "_Template_RCSpenderRewards" WHERE "Id" = ?',
                (reward_id,),
            ).fetchone()
            if row is None or int(row["Obsolete"] or 0):
                raise ValueError(f"unknown spender reward {reward_id!r}")
            item_id = str(row["Items"] or "")
            amount = int(row["ItemAmount"] or 0)
            rc_needed = int(row["RCNeeded"] or 0)
            if not item_id or amount <= 0 or rc_needed <= 0:
                raise ValueError(f"invalid spender reward {reward_id!r}")
            # Resolve now so malformed database links fail before mutation.
            load_purchase_item_definition(database_path, item_id)
            definitions.append(RewardDefinition(
                reward_id, item_id, amount, rc_needed
            ))
        return tuple(definitions)
    finally:
        database.close()


def load_offer_group_rewards(
    database_path: str | Path,
    reward_group_id: str,
) -> tuple[RewardDefinition, ...]:
    """Resolve every item and amount in a database offer group.

    Daily rewards are ordinary ``_Template_Offergroup`` records.  Resolving
    their referenced ``_Template_Offer`` rows is important because days two
    through five contain additional ammunition/currency rewards; deriving one
    lootbox name from the group id silently discarded those entries.
    """

    reward_group_id = str(reward_group_id or "")
    if not reward_group_id:
        raise ValueError("reward group id is empty")
    database = sqlite3.connect(str(database_path))
    database.row_factory = sqlite3.Row
    try:
        group = database.execute(
            """
            SELECT "Offers", "Obsolete"
            FROM "_Template_Offergroup"
            WHERE "Id" = ?
            """,
            (reward_group_id,),
        ).fetchone()
        if group is None or int(group["Obsolete"] or 0):
            raise ValueError(f"unknown reward group {reward_group_id!r}")
        offer_ids = tuple(
            entry
            for entry in str(group["Offers"] or "").split(";")
            if entry
        )
        if not offer_ids or len(set(offer_ids)) != len(offer_ids):
            raise ValueError(
                f"invalid reward group contents for {reward_group_id!r}"
            )
        definitions = []
        for offer_id in offer_ids:
            offer = database.execute(
                """
                SELECT "Item", "Amount", "Rarity"
                FROM "_Template_Offer"
                WHERE "Id" = ?
                """,
                (offer_id,),
            ).fetchone()
            if offer is None:
                raise ValueError(
                    f"reward group {reward_group_id!r} references "
                    f"unknown offer {offer_id!r}"
                )
            item_id = str(offer["Item"] or "")
            amount = int(offer["Amount"] or 0)
            if not item_id or amount <= 0:
                raise ValueError(f"invalid reward offer {offer_id!r}")
            load_purchase_item_definition(database_path, item_id)
            definitions.append(RewardDefinition(
                offer_id, item_id, amount, rarity=str(offer["Rarity"] or "None"),
            ))
        return tuple(definitions)
    finally:
        database.close()


def _parse_loot_award(
    raw_award: str,
    *,
    claim_id: str,
) -> RewardDefinition:
    raw_award = str(raw_award or "").strip()
    if not raw_award.startswith("Loot:"):
        raise ValueError(f"unsupported sign-in award {raw_award!r}")
    item_id, separator, raw_amount = raw_award[5:].rpartition(",")
    if not separator or not item_id:
        raise ValueError(f"invalid sign-in award {raw_award!r}")
    amount = int(raw_amount)
    if amount <= 0:
        raise ValueError(f"invalid sign-in award amount {raw_award!r}")
    return RewardDefinition(claim_id, item_id, amount)


def load_payment_signin_rewards(
    database_path: str | Path,
    day: int,
    *,
    include_paid_reward: bool = False,
) -> tuple[RewardDefinition, ...]:
    """Resolve one day of the independent 14-day sign-in calendar."""

    day = int(day)
    database = sqlite3.connect(str(database_path))
    database.row_factory = sqlite3.Row
    try:
        row = database.execute(
            """
            SELECT "Id", "PaymentSigninAwardGroup",
                   "PaymentSigninPayAwardGroup"
            FROM "_Template_PaymentSignin"
            WHERE "PaymentSigninDays" = ?
            """,
            (day,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown payment sign-in day {day}")
        definitions = [
            _parse_loot_award(
                row["PaymentSigninAwardGroup"],
                claim_id=f"payment-signin:{row['Id']}:normal",
            )
        ]
        if include_paid_reward:
            definitions.append(
                _parse_loot_award(
                    row["PaymentSigninPayAwardGroup"],
                    claim_id=f"payment-signin:{row['Id']}:paid",
                )
            )
        for definition in definitions:
            load_purchase_item_definition(
                database_path, definition.item_id
            )
        return tuple(definitions)
    finally:
        database.close()


DAILY_LOGIN_NOTIFICATION_KIND = 6


def daily_login_notification_guid(character_id: int, day: date) -> bytes:
    return uuid.uuid5(
        uuid.NAMESPACE_URL, f"dso-local-daily-login:{character_id}:{day.isoformat()}",
    ).bytes


def pending_daily_login_day(
    claims: dict[str, int],
    *,
    today: date | None = None,
) -> int | None:
    """Return today's unclaimed one-based day in the retail five-day cycle."""

    today = today or date.today()
    today_key = f"daily-login:{today.isoformat()}"
    if int(claims.get(today_key, 0)) > 0:
        return None
    yesterday_key = (
        f"daily-login:{(today - timedelta(days=1)).isoformat()}"
    )
    previous_day = int(claims.get(yesterday_key, 0))
    if not 1 <= previous_day <= 5:
        return 1
    return 1 if previous_day == 5 else previous_day + 1


def daily_login_reward_group(class_name: str, day: int) -> str:
    class_name = str(class_name).strip().lower()
    day = int(day)
    if not class_name or not 1 <= day <= 5:
        raise ValueError("daily login class/day is invalid")
    return f"login_reward_{day:02d}_{class_name}_01"


def premium_daily_login_reward_group(class_name: str, day: int) -> str:
    class_name = str(class_name).strip().lower()
    day = int(day)
    if not class_name or not 1 <= day <= 5:
        raise ValueError("premium daily login class/day is invalid")
    return f"premium_login_reward_{day:02d}_{class_name}_01"


def _load_storage_extension_offer(
        database_path: str | Path, offer_id: str):
    """Load one direct Andermant extension offer for the inventory UI."""
    from dso_server.protocol.player_init_protocol import OfferDetails
    from dso_server.protocol.shop_protocol import (
        OFFER_RARITY_IDS,
        offer_category_id,
    )

    try:
        resolved = resident_content.resolved(database_path)
        with closing(sqlite3.connect(
            resolved.as_uri() + "?mode=ro", uri=True,
        )) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT * FROM _Template_Offer WHERE Id=?",
                (offer_id,),
            ).fetchone()
            if row is None:
                return None
            return OfferDetails(
                resource_id=str(row["Id"]),
                field_58=int(row["PriceRC"] or 0),
                field_5c=int(row["PriceVC"] or 0),
                field_50=str(row["Item"] or ""),
                field_74=int(row["Amount"] or 1),
                field_78=int(row["Difficulty"] or 0),
                field_94=OFFER_RARITY_IDS.get(str(row["Rarity"] or ""), 0),
                field_98=offer_category_id(str(row["OfferCategory"] or "Misc")),
                values_168=(),
                values_190=(),
                field_c0=str(row["IconBrush"] or ""),
                field_c8=(
                    str(row["IconConfiguration"] or "")
                    if "IconConfiguration" in row.keys() else ""
                ),
                field_80=int(row["MinPlayerLevel"] or 0),
                field_84=int(row["MaxPlayerLevel"] or 0),
                field_88=bool(row["IsRecommended"]),
                field_8b=bool(row["AutoIdentify"]),
            )
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        return None


def resolve_inventory_extension_offer(
        database_path: str | Path, storage_upgrade: int):
    # Upgrade 29 is the final purchasable offer: it raises the tier counter
    # from 29 to 30 and fills the last seven inventory slots (217 -> 224).
    if int(storage_upgrade) >= 30:
        return None
    tier = max(1, min(29, int(storage_upgrade)))
    return _load_storage_extension_offer(
        database_path, f"misc_bag_extension_{tier:02d}",
    )


def resolve_bank_extension_offer(
        database_path: str | Path, bank_storage_upgrade: int):
    if int(bank_storage_upgrade) >= 27:
        return None
    tier = max(1, min(26, int(bank_storage_upgrade)))
    return _load_storage_extension_offer(
        database_path, f"misc_bank_extension_{tier:02d}",
    )


def storage_extension_offers(
        database_path: str | Path,
        storage_upgrade: int,
        bank_storage_upgrade: int):
    """Build the SpecialOffer snapshot that exposes the two ``+`` buttons."""
    from dso_server.protocol.player_init_protocol import SpecialOffer

    return SpecialOffer(
        resolve_inventory_extension_offer(database_path, storage_upgrade),
        resolve_bank_extension_offer(database_path, bank_storage_upgrade),
        None,
        False,
        "0000-00-00 00:00:00",
        (),
        (),
        (),
        (),
    )


def daily_login_offers(
        database_path: str | Path,
        class_name: str,
        *,
        storage_upgrade: int | None = None,
        bank_storage_upgrade: int | None = None):
    """Supply the offer groups the native login widget resolves by name.

    Retail sends six display columns; the last repeats day five. The claim
    cycle itself remains five days. Both regular and premium previews are
    present regardless of the player's membership.
    """
    from dso_server.protocol.player_init_protocol import (
        OfferDetails, OfferGroup, OfferGroupEntry, SpecialOffer,
    )
    from dso_server.protocol.shop_protocol import offer_category_id, OFFER_RARITY_IDS

    with closing(sqlite3.connect(resident_content.resolved(database_path).as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row

        def group(resource_id):
            row = db.execute('SELECT * FROM _Template_Offergroup WHERE Id=?',
                             (resource_id,)).fetchone()
            if row is None or row['Obsolete']:
                raise ValueError(f'unknown daily reward group {resource_id!r}')
            entries = []
            for offer_id in str(row['Offers']).split(';'):
                if not offer_id:
                    continue
                offer = db.execute('SELECT * FROM _Template_Offer WHERE Id=?',
                                   (offer_id,)).fetchone()
                if offer is None:
                    raise ValueError(f'unknown daily reward offer {offer_id!r}')
                entries.append(OfferGroupEntry(OfferDetails(
                    resource_id=offer_id,
                    field_58=int(offer['PriceRC']), field_5c=int(offer['PriceVC']),
                    field_50=str(offer['Item']), field_74=int(offer['Amount']),
                    field_78=int(offer['Difficulty']),
                    field_94=OFFER_RARITY_IDS[str(offer['Rarity'])],
                    field_98=offer_category_id(str(offer['OfferCategory'])),
                    values_168=(), values_190=(),
                    field_c0=str(offer['IconBrush'] or ''),
                    field_c8=str(offer['IconConfiguration'] or '') if 'IconConfiguration' in offer.keys() else '',
                    field_80=int(offer['MinPlayerLevel']),
                    field_84=int(offer['MaxPlayerLevel']),
                    field_88=bool(offer['IsRecommended']),
                    field_8b=bool(offer['AutoIdentify']),
                ), 1))
            return OfferGroup(resource_id, int(row['PriceRC']), tuple(entries))

        days = (1, 2, 3, 4, 5, 5)
        regular = tuple(group(daily_login_reward_group(class_name, d)) for d in days)
        premium = tuple(group(premium_daily_login_reward_group(class_name, d)) for d in days)
    extension_offers = (
        storage_extension_offers(
            database_path, storage_upgrade, bank_storage_upgrade,
        )
        if storage_upgrade is not None and bank_storage_upgrade is not None
        else SpecialOffer(
            None, None, None, False, '0000-00-00 00:00:00', (), (), (), (),
        )
    )
    return SpecialOffer(
        extension_offers.primary,
        extension_offers.secondary,
        None,
        False,
        '0000-00-00 00:00:00',
        regular,
        premium,
        (),
        (),
    )


def daily_login_item_id(action: NotificationAction) -> str:
    reward = str(action.payload.get("reward", ""))
    match = re.search(r"login_reward_(\d{2})_", reward)
    if not match:
        raise ValueError(f"unsupported daily-login reward {reward!r}")
    return f"dailylogin_lootbox_day_{match.group(1)}"


LOCAL_OCP_OFFERS = (
    OCPOffer(86_899, 1.99, True, "€", "1_realCurrency_1500.0000_0_NONE", "", ""),
    OCPOffer(86_937, 4.99, False, "€", "1_realCurrency_4000.0000_0_NONE", "", ""),
    OCPOffer(87_014, 9.99, False, "€", "1_realCurrency_8500.0000_0_NONE", "", ""),
    OCPOffer(87_052, 24.99, False, "€", "1_realCurrency_24000.0000_0_NONE", "", ""),
    OCPOffer(123_835, 49.99, False, "€", "1_realCurrency_48000.0000_0_NONE", "", ""),
    OCPOffer(123_880, 99.99, False, "€", "1_realCurrency_114000.0000_0_NONE", "", ""),
    OCPOffer(7, 1.00, False, "€", CHARACTER_ALTERATION_PRODUCT_KEY, "", ""),
    # Native Premium and Deluxe subscriptions for 1, 3, 6, and 12 months.
    # All eight use the requested local development price of one euro.
    OCPOffer(180_289, 1.00, False, "€", "6_premiumgold_1.0000_1_MONTHS", "", ""),
    OCPOffer(180_290, 1.00, False, "€", "6_premiumgold_1.0000_3_MONTHS", "", ""),
    OCPOffer(180_291, 1.00, False, "€", "6_premiumgold_1.0000_6_MONTHS", "", ""),
    OCPOffer(180_292, 1.00, False, "€", "6_premiumgold_1.0000_12_MONTHS", "", ""),
    OCPOffer(180_293, 1.00, False, "€", "6_deluxe_1.0000_1_MONTHS", "", ""),
    OCPOffer(180_294, 1.00, False, "€", "6_deluxe_1.0000_3_MONTHS", "", ""),
    OCPOffer(180_295, 1.00, False, "€", "6_deluxe_1.0000_6_MONTHS", "", ""),
    OCPOffer(180_296, 1.00, False, "€", "6_deluxe_1.0000_12_MONTHS", "", ""),
    OCPOffer(180_201, 1.00, False, "€", FULL_MOON_ATTIRE.product_key, "", ""),
    OCPOffer(180_202, 1.00, False, "€", NEW_MOON_ATTIRE.product_key, "", ""),
    OCPOffer(180_203, 1.00, False, "€", WINTER_ATTIRE.product_key, "", ""),
    OCPOffer(180_204, 1.00, False, "€", DTU_EVENT_ATTIRE_PRODUCT_KEY, "", ""),
    OCPOffer(180_205, 1.00, False, "€", DTU_UNLOCK_VICTORY_PRODUCT_KEY, "", ""),
    OCPOffer(180_206, 1.00, False, "€", DTU_ROAD_TO_TRIUMPH_PRODUCT_KEY, "", ""),
    OCPOffer(180_207, 1.00, False, "€", DTU_KEY_OF_DEFEAT_PRODUCT_KEY, "", ""),
    OCPOffer(180_208, 1.00, False, "€", DTU_GREATER_HONOR_RUSH_PRODUCT_KEY, "", ""),
    # Anniversary 2019 packages use their static payment keys and offer-group
    # contents, exposed as one-euro OCP offers while the event is active.
    OCPOffer(181_001, 1.00, False, "€", "8_anniversary_bundle_small_1.0000_0_NONE", "", ""),
    OCPOffer(181_002, 1.00, False, "€", "8_anniversary_bundle_med_1.0000_0_NONE", "", ""),
    OCPOffer(181_003, 1.00, False, "€", "8_anniversary_bundle_big_1.0000_0_NONE", "", ""),
    OCPOffer(181_004, 1.00, False, "€", "8_anniversary_bundle_duria_1.0000_0_NONE", "", ""),
    OCPOffer(181_005, 1.00, False, "€", "8_anniversary_bundle_norselands_1.0000_0_NONE", "", ""),
    OCPOffer(181_006, 1.00, False, "€", "8_anniversary_bundle_atlantis_1.0000_0_NONE", "", ""),
    OCPOffer(181_007, 1.00, False, "€", "8_anniversary_bundle_myrdosch_1.0000_0_NONE", "", ""),
    OCPOffer(181_008, 1.00, False, "€", "8_anniversary_bundle_lortac_1.0000_0_NONE", "", ""),
    OCPOffer(181_009, 1.00, False, "€", "8_anniversary_bundle_qaizah_1.0000_0_NONE", "", ""),
    OCPOffer(181_010, 1.00, False, "€", "8_anniversary_bundle_helios_1.0000_0_NONE", "", ""),
    OCPOffer(181_011, 1.00, False, "€", "8_anniversary_bundle_halloween_1.0000_0_NONE", "", ""),
    OCPOffer(181_012, 1.00, False, "€", "8_anniversary_bundle_dragan_1.0000_0_NONE", "", ""),
    OCPOffer(181_013, 1.00, False, "€", "8_anniversary_bundle_xmas_1.0000_0_NONE", "", ""),
    OCPOffer(181_014, 1.00, False, "€", ANNIVERSARY_EVENT_PASS_PRODUCT_KEY, "", ""),
)

LOCAL_OCP_METHODS = (
    OCPMethod("external", "Local development payment provider", 0.0, 0.0),
)
