"""NPC/OCP offers, rewards, and purchase transactions."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import sqlite3
import time

from dso_server.gameplay.moon_attire import MOON_ATTIRE_BY_PRODUCT
from dso_server.protocol.reward_protocol import (
    ANNIVERSARY_OCP_PRODUCT_KEYS,
    ANNIVERSARY_EVENT_PASS_PRODUCT_KEY,
    CHARACTER_ALTERATION_PRODUCT_KEY,
    DTU_EVENT_ONLY_OCP_PRODUCT_KEYS,
    DTU_OCP_PRODUCT_KEYS,
    REDEEM_VOUCHER_COMMAND, RedeemVoucherResponse, VOUCHER_FAILED,
    decode_redeem_voucher_request, encode_redeem_voucher_response,
    membership_package_days,
    storage_extension_offers,
)
from dso_server.protocol.membership_protocol import (
    MEMBERSHIP_UPDATE_COMMAND,
    membership_updates,
)
from dso_server.services.membership_items import extend_membership_session
from dso_server.protocol.gameplay_protocol import StatusEffect
from dso_server.protocol.currency_protocol import (
    CURRENCY_CONVERSION_COMMAND, decode_currency_conversion,
)

from dso_server.runtime.context import *
from dso_server.protocol.reward_protocol import DAILY_LOGIN_NOTIFICATION_KIND, daily_login_notification_guid
from dso_server.protocol.inventory_codec import retain_inventory_storage_allocations, clear_inventory_storage_allocations
from dso_server.protocol.commerce_protocol import PurchasePrice, Transaction
from dso_server.protocol.inventory_codec import (
    InventoryInfo,
    R225_MAX_BANK_STORAGE_SLOTS,
    R225_MAX_STORAGE_SLOTS,
    equipment_allocation_snapshot,
)
from dso_server.runtime.admin_commands import track_inventory_reward
from dso_server.runtime.transport import Session
from dso_server.services.events import EVENT_NOTIFICATION_KIND
from dso_server.protocol.shop_protocol import (
    OFFER_COMMAND,
    REQUEST_OFFER_COMMAND,
)
from dso_server.protocol.gameplay_protocol import (
    OCP_OFFER_REQUEST_COMMAND,
    LOCK_QUICKBAR_COMMAND,
    decode_lock_quickbar,
    SEND_QUICKBARS_COMMAND,
    decode_send_quickbars,
)


_STORAGE_EXPANSIONS = {
    "InventoryExtension": ("misc_bag_extension_", "storage", 7, R225_MAX_STORAGE_SLOTS),
    "BankExtension": ("misc_bank_extension_", "bank_storage", 5, R225_MAX_BANK_STORAGE_SLOTS),
}


def _numbered_storage_expansion(offer_id: str) -> str | None:
    suffix = offer_id[-2:]
    if len(suffix) != 2 or not (suffix.isascii() and suffix.isdecimal()):
        return None
    for category, (prefix, _, _, _) in _STORAGE_EXPANSIONS.items():
        if offer_id[:-2] == prefix:
            return category
    return None


def _extend_storage(inventory: InventoryInfo, category: str, rows: int) -> InventoryInfo:
    _, storage, slots_per_row, maximum = _STORAGE_EXPANSIONS[category]
    size_field = f"{storage}_size"
    upgrade_field = f"{storage}_upgrade"
    size = getattr(inventory, size_field) + rows * slots_per_row
    if rows <= 0 or size > maximum:
        raise ValueError("storage expansion exceeds the slot limit")
    return replace(inventory, **{
        size_field: size,
        upgrade_field: getattr(inventory, upgrade_field) + rows,
    })


def _transaction_touches_npc_gates(template_ids) -> bool:
    """Whether trading these items can change what NPCInfo shows.

    NPC offers and markers follow the quest log and map events, which a
    vendor trade never changes; the only inventory input is a gate key such
    as ``key_from_f4102_to_f4201`` (``_quest_reveal_flags``). Rebuilding
    every NPC's quest list after each buy cost end-game characters a quarter
    second per click, since it scales with the size of the quest log.
    """

    return any(
        str(template_id).casefold().startswith("key_")
        for template_id in template_ids
    )


def _andermant_glyph_conversion_factor(static_database_path) -> float:
    """Glyphs of Power bought per Andermant (``_Globals`` GC rate)."""

    from dso_server.persistence.readonly_db import connect

    with connect(static_database_path) as database:
        row = database.execute(
            'SELECT AndermantGCConversionFactor FROM _Globals LIMIT 1'
        ).fetchone()
    if row is None:
        raise ValueError('static database has no _Globals row')
    factor = float(row[0])
    if not factor > 0:
        raise ValueError('invalid Andermant to glyph conversion factor')
    return factor


def _andermant_cost_for_glyphs(glyphs: int, factor: float) -> int:
    """Andermant the client charges for ``glyphs`` at ``factor``.

    Delegates to the item-upgrade quote so the workbench panel, the bulk
    Buy Now conversion and the upgrade shortfall all round identically.
    """

    from dso_server.protocol.item_upgrade_protocol import (
        _andermant_cost_for_glyphs as quote_andermant_cost,
    )

    return quote_andermant_cost(glyphs, factor)


class CommerceService:
    """NPC/OCP offers, rewards, and purchase transactions."""

    @staticmethod
    def _commerce_actor_id(s: Session) -> int:
        actor_id = s.gameplay_remote_actor_id
        if actor_id:
            return int(actor_id)
        if s.gameplay_character is not None:
            return CharacterService._remote_actor_id(s.gameplay_character.character_id)
        return LOCAL_PLAYER_ACTOR_ID

    def _handle_send_quickbars(self, s: Session, payload: bytes) -> None:
        """Restore the authoritative shortcut contents and lock state on request."""
        try:
            decode_send_quickbars(payload)
        except ValueError as exc:
            print(f'[{GAMEPLAY_SERVICE_NAME}] rejected SendQuickbarsCommand: {exc}')
            return
        with s.flow_lock:
            slots = copy.deepcopy(s.gameplay_quick_slots)
            info = copy.deepcopy(s.gameplay_quickbar_info)
            character = s.gameplay_character
            if character is None or not isinstance(slots, QuickSlotsInfo) or info is None:
                print(f'[{GAMEPLAY_SERVICE_NAME}] rejected SendQuickbarsCommand before player initialization')
                return
            actor_id = int(getattr(s, 'gameplay_remote_actor_id', 0)
                           or CharacterService._remote_actor_id(character.character_id))
        packet, bits = encode_server_command_batch((
            ServerCommand(QUICK_SLOTS_INFO_COMMAND, slots, actor_id),
            ServerCommand(QUICKBAR_INFO_COMMAND, info, actor_id),
        ), include_terminator=True)
        CharacterService._send_world_loot_state_batch(s, packet, bits, label='send-quickbars')
        CharacterService._accept_gameplay_state_command(s, SEND_QUICKBARS_COMMAND)

    def _build_shop_offer_snapshot(self, s: Session, shop_id: str):
        """Build the same filtered offer snapshot used for a fresh shop open."""
        character = s.gameplay_character
        if character is None and hasattr(self, 'character_selection'):
            character = self.character_selection.active_character
        player_level = max(1, int(getattr(character, 'level', 1)))
        class_id = int(getattr(character, 'class_id', 0))
        offers = load_shop_offers(
            self.static_database_path,
            shop_id,
            player_level=player_level,
            class_id=class_id,
            active_event_ids=CharacterService._event_catalog(
                self
            ).active_template_ids(),
        )
        with s.flow_lock:
            owned_stickers = tuple(s.gameplay_stickerbook_entries)
            vendor_buyback = tuple(s.gameplay_vendor_buyback)
        hidden_item_ids = owned_source_item_ids(
            self.static_database_path,
            owned_stickers,
        )
        if hidden_item_ids:
            visible_offers = tuple(
                offer
                for offer in offers.offers
                if offer is None or offer.item_id not in hidden_item_ids
            )
            visible_categories = tuple(dict.fromkeys(
                offer.category for offer in visible_offers if offer is not None
            ))
            offers = replace(
                offers,
                offers=visible_offers,
                categories=visible_categories,
            )
        return replace(offers, sold_items=tuple(
            copy.deepcopy(item) for item, _ in vendor_buyback
        ))

    def _refresh_open_npc_shop(self, s: Session, shop_id: str) -> bool:
        """Publish a CMS shop change to a player who currently has it open."""
        if not self.is_session_current(s):
            return False
        with s.flow_lock:
            if s.gameplay_open_shop_id != shop_id:
                return False
            actor_id = s.gameplay_open_shop_actor_id
        offers = replace(
            self._build_shop_offer_snapshot(s, shop_id),
            field_60=True,
        )
        with s.flow_lock:
            if s.gameplay_open_shop_id != shop_id:
                return False
            s.gameplay_open_shop_offers = offers
        packet, packet_bits = encode_offer_response_batch(
            offers,
            timed_offers_actor_id=CharacterService._commerce_actor_id(s),
            offer_actor_id=int(actor_id or 0),
        )
        s.send_reliable_ordered_split(
            packet,
            total_bit_length=packet_bits,
            pace_seconds=0.002,
            track=True,
            label_prefix='admin-npc-shop-refresh',
        )
        return True

    def _handle_lock_quickbar(self, s: Session, payload: bytes) -> None:
        """Persist and acknowledge the client's quickbar lock-bit update."""

        try:
            request = decode_lock_quickbar(payload)
        except ValueError as exc:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] rejected LockQuickbarCommand: {exc}"
            )
            return

        with s.flow_lock:
            current = s.gameplay_quickbar_info
            character = s.gameplay_character
            if current is None or character is None:
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] rejected LockQuickbarCommand "
                    "before player initialization"
                )
                return
            index = int(request.quickbar_index)
            amount = int(current.quickbar_amount)
            if not 0 <= index < min(amount, 10):
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] rejected LockQuickbarCommand "
                    f"index={index}, unlocked_quickbars={amount}"
                )
                return
            mask = 1 << index
            locked = int(current.locked_quickbars)
            next_locked = locked | mask if request.locked else locked & ~mask
            updated = replace(current, locked_quickbars=next_locked)
            s.gameplay_quickbar_info = updated
            actor_id = int(
                getattr(s, "gameplay_remote_actor_id", 0)
                or CharacterService._remote_actor_id(character.character_id)
            )

        CharacterService._accept_gameplay_state_command(
            s, LOCK_QUICKBAR_COMMAND
        )
        packet, packet_bits = encode_server_command_batch((
            ServerCommand(QUICKBAR_INFO_COMMAND, updated, actor_id),
        ))
        CharacterService._send_world_loot_state_batch(
            s, packet, packet_bits, label="quickbar-lock-update"
        )
        if updated != current:
            CharacterService._request_account_save(
                s, "quickbar lock changed", flush=True
            )

    def _handle_request_offer(self, s: Session, payload: bytes) -> None:
        request = decode_request_offer(payload)
        CharacterService._accept_gameplay_state_command(
            s, REQUEST_OFFER_COMMAND
        )
        with s.flow_lock:
            s.gameplay_client_command_state[REQUEST_OFFER_COMMAND] = request

        # Resolve against the same map-local event set and actor aliases as
        # NPCRequest; global event flags alone can disagree with the NPC the
        # player just opened (including the permanent fairground vendors).
        definition = CharacterService._resolve_npc_interaction(
            self, s, request.npc_actor_id
        )
        with s.flow_lock:
            fallback_shop_id = s.gameplay_interaction_npc_shop_id
        shop_id = request.offer_id.strip() or (
            definition.shop_id if definition is not None else None
        ) or (fallback_shop_id if int(request.npc_actor_id) == 0 else None)
        if not shop_id:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] RequestOffer references NPC actor "
                f"{request.npc_actor_id}, which has no local shop"
            )
            return
        if (
            shop_id == WISDOM_TALENT_SHOP_ID
            and int(request.npc_actor_id) == 0
            and CharacterService._active_talent_rank(
                s, 1, WISDOM_TALENT_SHOP_TALENT
            ) <= 0
        ):
            # The Skills & Talents window opens this trader from anywhere,
            # but only with the Wisdom trait that unlocks it.
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] RequestOffer for "
                f"{shop_id!r} needs the {WISDOM_TALENT_SHOP_TALENT!r} "
                "Wisdom talent"
            )
            return

        offers = self._build_shop_offer_snapshot(s, shop_id)
        with s.flow_lock:
            s.gameplay_open_shop_id = shop_id
            s.gameplay_open_shop_actor_id = request.npc_actor_id
            s.gameplay_open_shop_offers = offers
        packet, packet_bits = encode_offer_response_batch(
            offers,
            timed_offers_actor_id=CharacterService._commerce_actor_id(s),
            # OfferCommand is actor-scoped. For an NPC shop, the client
            # requested this shop against that NPC actor and expects the
            # response to retain the same actor context. Global-store
            # requests use actor zero and remain actorless.
            offer_actor_id=int(request.npc_actor_id),
        )
        s.send_reliable_ordered_split(
            packet,
            total_bit_length=packet_bits,
            pace_seconds=0.002,
            track=True,
            label_prefix='npc-shop-offers-npc-shop-offers',
        )
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] handled RequestOffer for NPC actor "
            f"{request.npc_actor_id}: sent {len(offers.offers)} typed "
            f"{shop_id!r} offers from static.db4 "
            f"({len(packet)} bytes/{packet_bits} bits; "
            f"offer_actor={int(request.npc_actor_id)})"
        )

    @track_inventory_reward
    def _deliver_rewards(
            self, s: Session, definitions: tuple[RewardDefinition, ...],
            *, claim_keys: tuple[str, ...] | None, label: str,
            claim_value: int = 1,
            enchant_equipment: bool = False) -> None:
        # Keep the database dependency explicit instead of retaining any
        # capture-derived inventory objects.
        with s.flow_lock:
            inventory = copy.deepcopy(s.gameplay_inventory)
            currency = copy.deepcopy(s.gameplay_currency_state)
            next_item_id = int(s.gameplay_next_item_id)
            claims = dict(s.gameplay_timed_offer_purchases)
            character = copy.deepcopy(s.gameplay_character)
        if inventory is None:
            raise ValueError("player inventory is not initialized")
        inventory_before = copy.deepcopy(inventory)
        if (
            claim_keys is not None
            and any(claims.get(key, 0) for key in claim_keys)
        ):
            raise ValueError("one or more rewards were already claimed")
        changed_items = []
        currency_changed = False
        replaced_item_ids = []
        replacements = {}
        receipt_grants = []
        for definition in definitions:
            if definition.item_id in {'money_rc', 'money_vc', 'money_vc_gold'}:
                if currency is None:
                    raise ValueError('player currency state is not initialized')
                if definition.item_id == 'money_rc':
                    field = 'currency_type'
                    currency_name = 'Andermant'
                else:
                    field = 'amount'
                    currency_name = 'gold'
                balance = int(getattr(currency, field)) + int(definition.amount)
                if balance > (0xFFFFFFFFFFFFFFFF if field == 'amount' else 0xFFFFFFFF):
                    raise ValueError(
                        f'{currency_name} balance exceeds wire range'
                    )
                currency = replace(currency, **{field: balance}, notify=True)
                currency_changed = True
                continue
            item = load_purchase_item_definition(
                self.static_database_path, definition.item_id
            )
            receipt_grants.append(
                ItemReceiptGrant(
                    definition.item_id,
                    definition.amount,
                    materialized=True,
                    include_template_id=(
                        item.item_category
                        in ITEM_RECEIVED_TEMPLATE_CATEGORIES
                    ),
                    item_category=item.item_category,
                )
            )
            mutation = add_purchased_item(
                inventory,
                item,
                definition.amount,
                next_item_id=next_item_id,
                item_level=max(
                    1, int(getattr(character, 'level', 1))
                ),
            )
            next_item_id = mutation.next_item_id
            changed_items.extend(mutation.changed_items)
            replaced_item_ids.extend(mutation.replaced_item_ids)
            replacements.update(mutation.replacements)
        created_ids = {int(item.item_id) for item in changed_items}
        changed_items = [item for item in inventory.items if int(item.item_id) in created_ids]
        replaced_item_ids = [item_id for item_id in replaced_item_ids if item_id not in created_ids]
        final_replacements = {}
        for item in changed_items:
            root, seen = int(item.item_id), set()
            while root in replacements and root not in seen:
                seen.add(root)
                root = replacements[root]
            if root != int(item.item_id) and root not in created_ids:
                final_replacements[int(item.item_id)] = root
        replacements = final_replacements
        if enchant_equipment and changed_items:
            changed_item_ids = tuple(
                int(item.item_id) for item in changed_items
            )
            roll_new_equipment_enchantments(
                self.static_database_path,
                inventory,
                changed_item_ids,
                class_name=CLASS_NAMES[int(character.class_id)].lower(),
                map_difficulty=int(s.gameplay_map_difficulty),
            )
            refresh_inventory_economy_values(
                self.static_database_path,
                inventory,
                item_ids=changed_item_ids,
                force_melt_value=True,
            )
            items_by_id = {
                int(item.item_id): item for item in inventory.items
            }
            changed_items = [
                items_by_id[item_id] for item_id in changed_item_ids
            ]
        delta = copy.deepcopy(inventory)
        delta.items = copy.deepcopy(changed_items)
        delta.changed_item_ids = list(replaced_item_ids)
        delta.field_158 = dict(replacements)
        delta.field_1e0 = True
        final = copy.deepcopy(inventory)
        final.items = []
        final.changed_item_ids = []
        final.field_158 = {}
        final.field_1e0 = False
        retain_inventory_storage_allocations(delta, created_ids)
        clear_inventory_storage_allocations(final)
        delta.equipment_slots = {}
        final.equipment_slots = {}
        receipts, next_item_id = build_item_receipts(
            inventory_before,
            inventory,
            (item.item_id for item in changed_items),
            replacements,
            receipt_grants,
            next_item_id=next_item_id,
        )
        commands = []
        if currency_changed:
            commands.append(ServerCommand(
                CURRENCY_CHANGED_COMMAND, currency, CharacterService._commerce_actor_id(s)
            ))
        commands.append(ServerCommand(
            INVENTORY_INFO_COMMAND, delta, CharacterService._commerce_actor_id(s)
        ))
        commands.extend(
            ServerCommand(
                MESSAGE_COMMAND,
                item_received_message(receipt),
                CharacterService._commerce_actor_id(s),
            )
            for receipt in receipts
        )
        commands.append(
            ServerCommand(
                INVENTORY_INFO_COMMAND, final, CharacterService._commerce_actor_id(s)
            )
        )
        packet, packet_bits = encode_server_command_batch(
            tuple(commands),
            include_terminator=True,
        )
        with s.flow_lock:
            s.gameplay_inventory = inventory
            if currency_changed:
                s.gameplay_currency_state = currency
            s.gameplay_next_item_id = next_item_id
            for key in claim_keys or ():
                claims[key] = int(claim_value)
            s.gameplay_timed_offer_purchases = claims
        s.send_reliable_ordered_split(
            packet,
            total_bit_length=packet_bits,
            track=True,
            label_prefix=f'{label}-{label}',
        )
        CharacterService._request_account_save(
            s, f"{label} claimed", flush=True
        )
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] granted {label}: "
            f"{[(entry.item_id, entry.amount) for entry in definitions]}"
        )

    def _grant_inventory_item(
            self, s: Session, template_id: str, amount: int) -> None:
        """Grant a repeatable admin item through the normal inventory path."""

        amount = int(amount)
        if not 1 <= amount <= 1000:
            raise ValueError("item amount must be between 1 and 1000")
        self._deliver_rewards(
            s,
            (
                RewardDefinition(
                    "admin-item",
                    str(template_id),
                    amount,
                ),
            ),
            claim_keys=None,
            label="admin-item",
            enchant_equipment=True,
        )

    def _handle_ocp_offer_request(self, s: Session, payload: bytes) -> None:
        self._handle_simple_gameplay_command(
            s, payload, OCP_OFFER_REQUEST_COMMAND
        )
        with s.flow_lock:
            character = s.gameplay_character
        alteration_available = CharacterService._character_alteration_account(
            self, s, getattr(character, 'character_id', 0),
        ) is not None
        class_name = CLASS_NAMES.get(
            getattr(character, "class_id", None), "",
        ).casefold()
        active_events = CharacterService._event_catalog(self).active_template_ids()
        offers = tuple(
            offer for offer in LOCAL_OCP_OFFERS
            if (offer.product_key != CHARACTER_ALTERATION_PRODUCT_KEY or alteration_available)
            and (
                offer.product_key not in DTU_EVENT_ONLY_OCP_PRODUCT_KEYS
                or 'boss_bonus_event_02' in active_events
            )
            and (
                offer.product_key not in ANNIVERSARY_OCP_PRODUCT_KEYS
                or 'anniversary_event' in active_events
            )
            and (
                offer.product_key != ANNIVERSARY_EVENT_PASS_PRODUCT_KEY
                or class_name in {'warrior', 'mage', 'ranger', 'dwarf'}
            )
            and (
                (attire := MOON_ATTIRE_BY_PRODUCT.get(offer.product_key)) is None
                or (
                    attire.event_id in active_events
                    and attire.item_for_class(class_name) is not None
                )
            )
        )
        packet = encode_ocp_offer_batch(
            OCPOfferBatch(
                offers,
                0,
                LOCAL_OCP_METHODS,
                0,
            )
        )
        s.send_reliable_ordered_split(
            packet[0],
            total_bit_length=packet[1],
            track=True,
            label_prefix='ocp-offers-ocp-offers',
        )

    @staticmethod
    def _ocp_booking_notification(instance_guid, reward):
        return make_notification_entry(
            OCP_BOOKING_NOTIFICATION_KIND,
            instance_guid,
            OCP_BOOKING_NOTIFICATION_VALUES,
            ocp_booking_notification_payload(reward, instance_guid),
        )

    def _send_ocp_booking_notification(
            self, s: Session, instance_guid: bytes, reward) -> None:
        entry = CommerceService._ocp_booking_notification(instance_guid, reward)
        packet, packet_bits = encode_server_command_batch(
            (
                ServerCommand(
                    CLIENT_NOTIFICATION_COMMAND,
                    Notification(
                        1,
                        (entry,),
                    ),
                    0,
                ),
            ),
            include_terminator=True,
        )
        s.send_reliable_ordered_split(
            packet,
            total_bit_length=packet_bits,
            track=True,
            label_prefix=(
                'ocp-booking-notification-'
                'ocp-booking-notification'
            ),
        )

    def _handle_ocp_booking(self, s: Session, payload: bytes) -> None:
        request = decode_ocp_booking_request(payload)
        attire = MOON_ATTIRE_BY_PRODUCT.get(request.offer_id)
        dtu_offer = request.offer_id in DTU_OCP_PRODUCT_KEYS
        anniversary_offer = request.offer_id in ANNIVERSARY_OCP_PRODUCT_KEYS
        active_events = CharacterService._event_catalog(
            self
        ).active_template_ids()
        if (
            request.offer_id in DTU_EVENT_ONLY_OCP_PRODUCT_KEYS
            and 'boss_bonus_event_02' not in active_events
        ):
            raise ValueError("Defeat the Undefeatable offer is no longer active")
        if anniversary_offer and 'anniversary_event' not in active_events:
            raise ValueError("Anniversary offer is no longer active")
        if attire is not None and attire.event_id not in (
            active_events
        ):
            raise ValueError("Moon attire offer is no longer active")
        with s.flow_lock:
            character = s.gameplay_character
            if request.offer_id == CHARACTER_ALTERATION_PRODUCT_KEY and (
                CharacterService._character_alteration_account(
                    self, s, getattr(character, 'character_id', 0),
                ) is None
            ):
                raise ValueError('character alteration requires an authenticated character')
            reward = resolve_ocp_booking_reward(
                request.offer_id, request.payment_method,
                class_id=getattr(character, "class_id", None),
                static_database_path=self.static_database_path,
            )
            membership = membership_package_days(reward.offer_id) is not None
            if (membership or dtu_offer or anniversary_offer) and (
                character is None or s.gameplay_inventory is None
            ):
                raise ValueError('OCP purchase requires an initialized character')
            instance_guid = uuid.uuid4().bytes
            pending_key = ocp_booking_pending_key(instance_guid, reward.offer_id)
            claims = dict(s.gameplay_timed_offer_purchases)
            claims[pending_key] = (
                int(character.character_id)
                if attire or dtu_offer or anniversary_offer else 1
            )
            s.gameplay_timed_offer_purchases = claims
        if membership:
            # The membership is already purchased when the receipt is shown.
            # Record its completion with the updated plan before sending it.
            CommerceService._settle_ocp_booking(self, s, pending_key, reward)
        else:
            CharacterService._request_account_save(
                s, 'OCP booking created', flush=True
            )
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] created pending OCP booking '
                f'{instance_guid.hex()} for {reward.amount}x '
                f'{reward.item_id}; awaiting notification confirmation'
            )
        CommerceService._send_ocp_booking_notification(self, s, instance_guid, reward)
        CharacterService._accept_gameplay_state_command(
            s, OCP_BOOKING_COMMAND
        )

    def _handle_tier_spender_accept(
            self, s: Session, payload: bytes) -> None:
        reward_ids = decode_tier_spender_accept(payload)
        definitions = load_spender_rewards(self.static_database_path, reward_ids)
        by_id = {definition.claim_id: definition for definition in definitions}
        today = self._daily_challenge_now().date().isoformat()
        with s.flow_lock:
            state = s.gameplay_daily_challenges
            if (state is None or state.day != today
                    or len(state.spender) != 12):
                raise ValueError("tier spender board is unavailable")
            groups = tuple(
                {entry.challenge_id for entry in state.spender[index:index + 4]}
                for index in (0, 4, 8)
            )
            selected_by_group = []
            remaining = set(reward_ids)
            for group in groups:
                matches = remaining.intersection(group)
                if len(matches) != 1:
                    raise ValueError(
                        "tier spender selection must contain one reward per tier"
                    )
                selected = next(iter(matches))
                selected_by_group.append(selected)
                remaining.remove(selected)
            if remaining or len(reward_ids) != 3:
                raise ValueError(
                    "tier spender selection must contain one reward per tier"
                )
            selections = tuple(selected_by_group)
            if state.spender_selections and state.spender_selections != selections:
                raise ValueError("tier spender rewards were already selected")
            if state.spender_selections != selections:
                s.gameplay_daily_challenges = replace(
                    state, spender_selections=selections
                )
        if state.spender_selections != selections:
            CharacterService._request_account_save(
                s, "Tier spender rewards selected", flush=True
            )
        CharacterService._accept_gameplay_state_command(
            s, ACCEPTED_TIER_SPENDER_COMMAND
        )
        self._award_due_tier_spender_rewards(s, by_id=by_id)

    def _award_due_tier_spender_rewards(self, s, *, by_id=None):
        with s.flow_lock:
            state = s.gameplay_daily_challenges
            if state is None or not state.spender_selections:
                return
            progress = int(state.spender_progress)
            claims = dict(s.gameplay_timed_offer_purchases)
            selected = tuple(state.spender_selections)
        if by_id is None:
            definitions = load_spender_rewards(
                self.static_database_path, selected
            )
            by_id = {definition.claim_id: definition for definition in definitions}
        due = tuple(
            by_id[reward_id] for reward_id in selected
            if reward_id in by_id
            and progress >= int(by_id[reward_id].rc_needed)
            and not claims.get(f"spender:{reward_id}", 0)
        )
        if due:
            self._deliver_rewards(
                s, due,
                claim_keys=tuple(f"spender:{item.claim_id}" for item in due),
                label="tier-spender-reward",
            )

    def _credit_tier_spender_progress(self, s, amount):
        amount = int(amount)
        if amount <= 0:
            return
        today = self._daily_challenge_now().date().isoformat()
        with s.flow_lock:
            state = s.gameplay_daily_challenges
            if state is None or state.day != today or len(state.spender) != 12:
                return
            progress = min(0xffffffff, int(state.spender_progress) + amount)
            if progress == state.spender_progress:
                return
            s.gameplay_daily_challenges = replace(
                state, spender_progress=progress
            )
        CharacterService._request_account_save(
            s, "Tier spender progress", flush=True
        )
        self._award_due_tier_spender_rewards(s)

    def _settle_ocp_booking(
            self, s: Session, pending_key: str, reward) -> None:
        membership_status = None
        membership_plan = None
        with s.flow_lock:
            claims = dict(s.gameplay_timed_offer_purchases)
            if not claims.get(pending_key, 0):
                return
            parsed = parse_ocp_booking_pending_key(pending_key)
            if parsed is None:
                raise ValueError('invalid pending OCP booking key')
            if reward.offer_id in MOON_ATTIRE_BY_PRODUCT and (
                s.gameplay_character is None
                or claims[pending_key] != int(s.gameplay_character.character_id)
            ):
                raise ValueError("Moon attire booking belongs to another character")
            if reward.offer_id in DTU_OCP_PRODUCT_KEYS and (
                s.gameplay_character is None
                or claims[pending_key] != int(s.gameplay_character.character_id)
            ):
                raise ValueError("Defeat the Undefeatable booking belongs to another character")
            if reward.offer_id in ANNIVERSARY_OCP_PRODUCT_KEYS and (
                s.gameplay_character is None
                or claims[pending_key] != int(s.gameplay_character.character_id)
            ):
                raise ValueError("Anniversary booking belongs to another character")
            inventory = copy.deepcopy(s.gameplay_inventory)
            currency = s.gameplay_currency_state
            next_item_id = int(s.gameplay_next_item_id)
            character = copy.deepcopy(s.gameplay_character)
            target_actor_id = CommerceService._commerce_actor_id(s)
            commands = []
            membership = membership_package_days(reward.offer_id)
            if membership is not None:
                tier, days = membership
                membership_plan, effect_entries = extend_membership_session(
                    s, self.static_database_path, tier, days, actor_id=target_actor_id,
                )
                commands.extend(
                    ServerCommand(
                        MEMBERSHIP_UPDATE_COMMAND, update,
                        target_actor_id,
                    )
                    for update in membership_updates(*membership_plan)
                )
                if effect_entries:
                    membership_status = StatusEffect(False, effect_entries)
                    commands.append(ServerCommand(
                        STATUS_EFFECT_COMMAND, membership_status,
                        target_actor_id,
                    ))
            elif reward.item_id == 'money_rc':
                if currency is None:
                    raise ValueError('player currency state is not initialized')
                balance = int(currency.currency_type) + reward.amount
                if balance > 0xFFFFFFFF:
                    raise ValueError('Andermant balance exceeds wire range')
                currency = CurrencyChanged(
                    balance, currency.amount, currency.values,
                    currency.delta, True, currency.wallet_base,
                )
                commands.append(ServerCommand(
                    CURRENCY_CHANGED_COMMAND, currency,
                    target_actor_id,
                ))
            elif reward.item_id in {'money_vc', 'money_vc_gold'}:
                if currency is None:
                    raise ValueError('player currency state is not initialized')
                balance = int(currency.amount) + reward.amount
                if balance > 0xFFFFFFFFFFFFFFFF:
                    raise ValueError('gold balance exceeds wire range')
                currency = CurrencyChanged(
                    currency.currency_type, balance, currency.values,
                    currency.delta, True, currency.wallet_base,
                )
                commands.append(ServerCommand(
                    CURRENCY_CHANGED_COMMAND, currency,
                    target_actor_id,
                ))
            elif reward.offer_id == CHARACTER_ALTERATION_PRODUCT_KEY:
                account = CharacterService._character_alteration_account(
                    self, s, character.character_id,
                )
                if account is None:
                    raise ValueError('character alteration requires an authenticated character')
                self.account_store.grant_character_alteration_booking(account, parsed[0])
            else:
                if inventory is None:
                    raise ValueError('player inventory is not initialized')
                for item_id, amount, _rarity in reward.grants:
                    item = load_purchase_item_definition(
                        self.static_database_path, item_id
                    )
                    if item.item_category == 'Currency':
                        raise ValueError(
                            f'unsupported wallet currency {item_id!r}'
                        )
                    mutation = add_purchased_item(
                        inventory, item, amount,
                        next_item_id=next_item_id,
                        item_level=max(
                            1, int(getattr(character, 'level', 1))
                        ),
                    )
                    next_item_id = mutation.next_item_id
                    commands.extend((
                        ServerCommand(
                            INVENTORY_INFO_COMMAND, mutation.delta,
                            target_actor_id,
                        ),
                        ServerCommand(
                            INVENTORY_INFO_COMMAND, mutation.final,
                            target_actor_id,
                        ),
                    ))
            claims.pop(pending_key, None)
            claims[ocp_booking_completed_key(parsed[0])] = 1
            packet, packet_bits = (
                encode_server_command_batch(tuple(commands), include_terminator=True)
                if commands else (b'', 0)
            )
            s.gameplay_currency_state = currency
            s.gameplay_inventory = inventory
            s.gameplay_next_item_id = next_item_id
            s.gameplay_timed_offer_purchases = claims
        CharacterService._request_account_save(
            s, 'OCP booking settled', flush=True
        )
        if packet:
            s.send_reliable_ordered_split(
                packet,
                total_bit_length=packet_bits,
                track=True,
                label_prefix=(
                    'ocp-booking-settlement-'
                    'ocp-booking-settlement'
                ),
            )
        if membership_status is not None and s.gameplay_presence_callback is not None:
            s.gameplay_presence_callback(s, ("status_effects", (membership_status,)))
        if membership_plan is not None:
            CharacterService._refresh_premium_bags(s)
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] settled OCP membership package '
                f'{reward.offer_id}: tier {membership_plan[0]} until '
                f'{membership_plan[1]}'
            )
        else:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] settled OCP booking: '
                f'{reward.amount}x {reward.item_id}'
            )

    @staticmethod
    def _send_redeem_voucher_response(
            s: Session, response: RedeemVoucherResponse) -> None:
        packet, packet_bits = encode_redeem_voucher_response(response)
        s.send_reliable_ordered_split(
            packet,
            total_bit_length=packet_bits,
            track=True,
            label_prefix='redeem-voucher-response',
        )

    def _handle_redeem_voucher(self, s: Session, payload: bytes) -> None:
        """Redeem a code from the shop's voucher tab.

        The client keeps its Redeem button disabled until it hears back, so
        every path answers. Redemption leaves this handler because delivery
        commits through the CMS queue, which waits for the gameplay gate held
        here.
        """
        CharacterService._accept_gameplay_state_command(
            s, REDEEM_VOUCHER_COMMAND
        )
        bonus_codes = getattr(self, 'admin_bonus_codes', None)
        character = s.gameplay_character
        reply = partial(CommerceService._send_redeem_voucher_response, s)
        try:
            code = decode_redeem_voucher_request(payload)
        except ValueError as exc:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected malformed '
                f'RedeemVoucherCommand: {exc}'
            )
            code = None
        if (code is None or bonus_codes is None or character is None
                or not bonus_codes.submit(character.character_id, code, reply)):
            reply(RedeemVoucherResponse('', VOUCHER_FAILED))

    def _handle_currency_conversion(
            self, s: Session, payload: bytes) -> None:
        """Buy Glyphs of Power with Andermant (command ``0x0056``).

        Standalone conversion uses ``_Globals``. A conversion opened from a
        rejected item-upgrade quote uses that target level's PriceFactor.
        Nothing changes unless the wallet can pay.
        """

        try:
            request = decode_currency_conversion(payload)
        except ValueError as exc:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: {exc}'
            )
            return
        glyphs = int(request.amount)
        if glyphs <= 0:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: '
                f'non-positive glyph amount {glyphs}'
            )
            return
        try:
            factor = _andermant_glyph_conversion_factor(
                self.static_database_path
            )
        except (OSError, sqlite3.Error, ValueError) as exc:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: {exc}'
            )
            return
        factor_source = "_Globals.AndermantGCConversionFactor"
        with s.flow_lock:
            currency = copy.deepcopy(s.gameplay_currency_state)
            character = s.gameplay_character
            actor_id = CharacterService._commerce_actor_id(s)
            pending_upgrade = s.gameplay_pending_item_upgrade_conversion
            recent_item_action = s.gameplay_client_command_state.get(0x0055)
            inventory = s.gameplay_inventory
            s.gameplay_pending_item_upgrade_glyph_quote = None
            shop_id = str(
                getattr(s, "gameplay_interaction_npc_shop_id", "") or ""
            ).casefold()
        if currency is None or character is None:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion '
                'before player initialization'
            )
            return
        if pending_upgrade is None and (
            recent_item_action is not None
            and int(getattr(recent_item_action, "operation", -1)) == 0x14
            and int(getattr(recent_item_action, "argument_count", 0)) == 1
            and inventory is not None
        ):
            selected_item = next(
                (
                    item for item in inventory.items
                    if int(item.item_id)
                    == int(recent_item_action.item_id)
                ),
                None,
            )
            if selected_item is not None:
                base_level = int(
                    getattr(selected_item, "upgrade_base_level", 0)
                ) or int(selected_item.item_level)
                target_level = (
                    base_level + int(recent_item_action.arguments[0])
                )
                if target_level > int(selected_item.item_level):
                    pending_upgrade = (
                        target_level,
                        "Enchanter" if "enchant" in shop_id else "Smith",
                    )
                    with s.flow_lock:
                        if s.gameplay_pending_item_upgrade_conversion is None:
                            s.gameplay_pending_item_upgrade_conversion = (
                                pending_upgrade
                            )
        upgrade_glyph_quote_total = None
        if pending_upgrade is not None:
            from dso_server.protocol.item_upgrade_protocol import (
                item_upgrade_andermant_price_factor,
            )

            target_level, price_kind = pending_upgrade
            factor_source = f"{price_kind} PriceFactor at level {target_level}"
            try:
                factor = item_upgrade_andermant_price_factor(
                    self.static_database_path,
                    target_level=target_level,
                    price_kind=price_kind,
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                print(
                    f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: '
                    f'{exc}'
                )
                return
            upgrade_glyph_quote_total = (
                int(currency.glyph_of_power) + glyphs
            )
        elif "smith" in shop_id or "enchant" in shop_id:
            from dso_server.protocol.item_upgrade_protocol import (
                maximum_item_upgrade_andermant_price_factor,
            )

            price_kind = "Enchanter" if "enchant" in shop_id else "Smith"
            factor_source = f"{price_kind} maximum PriceFactor (workbench context)"
            try:
                factor = maximum_item_upgrade_andermant_price_factor(
                    self.static_database_path,
                    price_kind=price_kind,
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                print(
                    f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: '
                    f'{exc}'
                )
                return
            upgrade_glyph_quote_total = (
                int(currency.glyph_of_power) + glyphs
            )
        elif (
            inventory is not None
            and glyphs >= 1_000_000
            and glyphs > int(currency.glyph_of_power)
        ):
            # R225's Buy Now command carries only a glyph amount, even when
            # launched from a bulk item-upgrade panel. Large shortfalls are
            # therefore recognized here and charged with the maximum authored
            # upgrade PriceFactor (10 at the panel's high target levels).
            from dso_server.protocol.item_upgrade_protocol import (
                maximum_item_upgrade_andermant_price_factor,
            )

            price_kind = "Smith"
            factor_source = (
                "Smith maximum PriceFactor (large bulk-upgrade shortfall)"
            )
            try:
                factor = maximum_item_upgrade_andermant_price_factor(
                    self.static_database_path,
                    price_kind=price_kind,
                )
            except (OSError, sqlite3.Error, ValueError) as exc:
                print(
                    f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: '
                    f'{exc}'
                )
                return
            upgrade_glyph_quote_total = (
                int(currency.glyph_of_power) + glyphs
            )
        cost = _andermant_cost_for_glyphs(glyphs, factor)
        andermant = int(currency.andermant)
        if cost > andermant:
            print(
                f'[{GAMEPLAY_SERVICE_NAME}] rejected CurrencyConversion: '
                f'{glyphs} glyphs cost {cost} Andermant; balance is '
                f'{andermant} (rate {factor:g}; {factor_source})'
            )
            return
        updated = replace(
            currency,
            currency_type=andermant - cost,
            delta=int(currency.glyph_of_power) + glyphs,
            notify=True,
        )
        packet, packet_bits = encode_server_command_batch((
            ServerCommand(CURRENCY_CHANGED_COMMAND, updated, actor_id),
        ), include_terminator=True)
        with s.flow_lock:
            s.gameplay_currency_state = updated
            if s.gameplay_pending_item_upgrade_conversion == pending_upgrade:
                s.gameplay_pending_item_upgrade_conversion = None
            if upgrade_glyph_quote_total is not None:
                s.gameplay_pending_item_upgrade_glyph_quote = (
                    upgrade_glyph_quote_total,
                    time.monotonic(),
                )
        CharacterService._send_world_loot_state_batch(
            s, packet, packet_bits, label='currency-conversion'
        )
        CharacterService._accept_gameplay_state_command(
            s, CURRENCY_CONVERSION_COMMAND
        )
        CharacterService._persist_gameplay_session(
            self, s, reason='currency conversion', flush=True
        )
        print(
            f'[{GAMEPLAY_SERVICE_NAME}] converted {cost} Andermant into '
            f'{glyphs} glyphs of power (rate {factor:g}; {factor_source}); '
            f'{andermant - cost} Andermant, '
            f'{int(currency.glyph_of_power) + glyphs} glyphs remain'
        )

    def _handle_notification_action(
            self, s: Session, payload: bytes) -> None:
        action = decode_notification_action(payload)
        if action.kind == OCP_BOOKING_NOTIFICATION_KIND:
            # CMS grants are already applied. Their receipt-only acknowledgement
            # must never enter the premium-store reward settlement path.
            from dso_server.services.admin_live import BOOKING_GUID_PREFIX, BOOKING_BATCH_GUID_PREFIX, booking_notification_guid
            if len(action.instance_guid) == 16 and action.instance_guid.startswith((BOOKING_GUID_PREFIX, BOOKING_BATCH_GUID_PREFIX)):
                booking_id = int.from_bytes(action.instance_guid[8:], "big")
                if 'cmsBookingId' in action.payload or 'cmsGrantIndex' in action.payload:
                    booking_id = action.payload.get('cmsBookingId')
                    index = action.payload.get('cmsGrantIndex')
                    if (type(booking_id) is not int or not 0 < booking_id <= 0xFFFFFFFFFFFFFFFF
                            or type(index) is not int or not 0 <= index < 50
                            or action.instance_guid != booking_notification_guid(booking_id, index)):
                        raise ValueError('unknown CMS booking notification receipt')
                with s.flow_lock:
                    delivered = booking_id in s.gameplay_admin_booking_ids
                if not delivered:
                    raise ValueError("unknown CMS booking notification")
                # The grant was applied server-side at delivery but withheld
                # from the client until this confirmation. Materialize it now.
                with s.flow_lock:
                    pending_grant = s.gameplay_pending_booking_grants.pop(
                        int(booking_id), None
                    )
                if pending_grant is not None:
                    grant_packet, grant_bits = pending_grant
                    s.send_reliable_ordered_split(
                        grant_packet,
                        total_bit_length=grant_bits,
                        track=True,
                        label_prefix="admin-booking-grant",
                    )
                CharacterService._accept_gameplay_state_command(s, CLIENT_NOTIFICATION_COMMAND)
                return
            completed_key = ocp_booking_completed_key(
                action.instance_guid
            )
            with s.flow_lock:
                claims = dict(s.gameplay_timed_offer_purchases)
                character = s.gameplay_character
            pending = next(
                (
                    (key, parsed[1])
                    for key in claims
                    if (
                        (parsed := parse_ocp_booking_pending_key(key))
                        is not None
                        and parsed[0] == action.instance_guid
                    )
                ),
                None,
            )
            if pending is None:
                if claims.get(completed_key, 0):
                    CharacterService._accept_gameplay_state_command(
                        s, CLIENT_NOTIFICATION_COMMAND
                    )
                    print(
                        f'[{GAMEPLAY_SERVICE_NAME}] ignored repeated OCP '
                        f'booking confirmation {action.instance_guid.hex()}'
                    )
                    return
                raise ValueError('unknown OCP booking notification')
            pending_key, offer_id = pending
            if offer_id in MOON_ATTIRE_BY_PRODUCT and (
                character is None
                or claims[pending_key] != int(character.character_id)
            ):
                raise ValueError("Moon attire booking belongs to another character")
            if offer_id in DTU_OCP_PRODUCT_KEYS and (
                character is None
                or claims[pending_key] != int(character.character_id)
            ):
                raise ValueError("Defeat the Undefeatable booking belongs to another character")
            if offer_id in ANNIVERSARY_OCP_PRODUCT_KEYS and (
                character is None
                or claims[pending_key] != int(character.character_id)
            ):
                raise ValueError("Anniversary booking belongs to another character")
            # Pending membership bookings predate settlement on purchase.
            reward = resolve_ocp_booking_reward(
                offer_id, 'external', class_id=getattr(character, "class_id", None),
                legacy_membership_receipt=True,
                static_database_path=self.static_database_path,
            )
            expected_payload = ocp_booking_notification_payload(
                reward, action.instance_guid
            )
            if action.values != OCP_BOOKING_NOTIFICATION_VALUES:
                raise ValueError('OCP booking notification values mismatch')
            for key, expected in expected_payload.items():
                if action.payload.get(key) != expected:
                    raise ValueError(
                        f'OCP booking notification field {key!r} mismatch'
                    )
            if action.subtype not in (1, 2):
                # R225 also emits informational OCP actions (observed subtype
                # 5) for a pending offer. They are not settlement or decline
                # receipts, so retain the pending claim and acknowledge the
                # notification instead of throwing on every map entry.
                CharacterService._accept_gameplay_state_command(
                    s, CLIENT_NOTIFICATION_COMMAND
                )
                print(
                    f'[{GAMEPLAY_SERVICE_NAME}] acknowledged non-settlement '
                    f'OCP action {action.subtype}; booking remains pending'
                )
                return
            if action.subtype == 1:
                CommerceService._settle_ocp_booking(self, s, pending_key, reward)
            else:
                with s.flow_lock:
                    claims = dict(s.gameplay_timed_offer_purchases)
                    claims.pop(pending_key, None)
                    claims[completed_key] = 1
                    s.gameplay_timed_offer_purchases = claims
                CharacterService._request_account_save(
                    s, 'OCP booking declined', flush=True
                )
            CharacterService._accept_gameplay_state_command(
                s, CLIENT_NOTIFICATION_COMMAND
            )
            return
        invitation_kind = str(action.payload.get("invitation", ""))
        if invitation_kind in {"group", "guild", "group-request"}:
            # The echoed payload is client-controlled; social invitations are
            # only completed through the social store's invitation ledger.
            CharacterService._handle_social_notification_action(self, s, action)
            return
        today_date = datetime.now(timezone.utc).date()
        with s.flow_lock:
            character = s.gameplay_character
            claims = dict(s.gameplay_timed_offer_purchases)
            premium_active = bool(s.gameplay_membership_active)
        is_daily_receipt = (
            character is not None and action.kind == DAILY_LOGIN_NOTIFICATION_KIND
            and action.instance_guid == daily_login_notification_guid(character.character_id, today_date)
        )
        if not is_daily_receipt:
            if (
                "eventId" in action.payload
                or action.kind == EVENT_NOTIFICATION_KIND
            ):
                # An event announcement has no server-side effect yet. The
                # one candidate, ButtonTeleport on a template with a
                # TeleportTarget, waits for a capture of what the client
                # sends; the active template has neither. Acknowledge so an
                # unknown reply never desyncs the session state machine.
                CharacterService._accept_gameplay_state_command(
                    s, CLIENT_NOTIFICATION_COMMAND
                )
                print(
                    f"[{GAMEPLAY_SERVICE_NAME}] event notification "
                    f"{action.instance_guid.hex()} answered with subtype "
                    f"{action.subtype} (event "
                    f"{action.payload.get('eventId')}, template "
                    f"{action.payload.get('templateId')!r})"
                )
                return
            raise ValueError("unsupported notification action")
        if not DAILY_LOGIN_REWARDS_ENABLED:
            CharacterService._accept_gameplay_state_command(
                s, CLIENT_NOTIFICATION_COMMAND
            )
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] ignored disabled daily-login "
                "reward action"
            )
            return
        today = today_date.isoformat()
        day = pending_daily_login_day(claims, today=today_date)
        # R225's login widget closes on Confirm and sends subtype 3 with
        # the displayed notification's GUID. Subtype 1 is also supported.
        if day is None or action.subtype not in (1, 3):
            CharacterService._accept_gameplay_state_command(s, CLIENT_NOTIFICATION_COMMAND)
            return
        class_name = CLASS_NAMES[int(character.class_id)].lower()
        reward_id = daily_login_reward_group(class_name, day)
        premium_reward_id = premium_daily_login_reward_group(class_name, day)
        definitions = list(
            load_offer_group_rewards(
                self.static_database_path, reward_id
            )
        )
        # The premium reward is a second database offer group in the same
        # notification. Retail only grants it while membership is active.
        if premium_active:
            definitions.extend(
                load_offer_group_rewards(
                    self.static_database_path, premium_reward_id
                )
            )
        self._deliver_rewards(
            s,
            tuple(definitions),
            claim_keys=(f"daily-login:{today}",),
            label="daily-login-reward",
            claim_value=day,
        )
        CharacterService._accept_gameplay_state_command(
            s, CLIENT_NOTIFICATION_COMMAND
        )

    def _handle_activity_signin(
            self, s: Session, payload: bytes) -> None:
        """Return the durable sign-in calendar requested by the reward UI."""

        operation = decode_activity_signin_request(payload)
        CharacterService._accept_gameplay_state_command(
            s, ACTIVITY_SIGNIN_PROTOCOL_COMMAND
        )
        now = datetime.now(timezone.utc)
        today = now.date().isoformat()
        current_key = f"activity-signin:{today}"
        with s.flow_lock:
            claims = dict(s.gameplay_timed_offer_purchases)
            # Operation 1 advances today's durable calendar state. Operation
            # 2 is the client's post-widget refresh and must never duplicate
            # the day's inventory rewards.
            current_sequence = int(claims.get(current_key, 0))
            changed = operation == 1 and current_sequence <= 0
            if changed:
                sequence = max(
                    (
                        int(value)
                        for key, value in claims.items()
                        if key.startswith("activity-signin:")
                    ),
                    default=0,
                ) + 1
            else:
                sequence = current_sequence

        if changed and DAILY_LOGIN_REWARDS_ENABLED:
            # This calendar is an independent 14-day bonus, not the classic
            # login-reward notification. In the fresh retail capture its
            # inventory delta precedes the updated calendar response.
            reward_day = (sequence - 1) % 14 + 1
            self._deliver_rewards(
                s,
                load_payment_signin_rewards(
                    self.static_database_path, reward_day
                ),
                claim_keys=(current_key,),
                label="activity-signin-reward",
                claim_value=sequence,
            )
            with s.flow_lock:
                claims = dict(s.gameplay_timed_offer_purchases)
        elif changed:
            with s.flow_lock:
                claims[current_key] = sequence
                s.gameplay_timed_offer_purchases = claims

        days = []
        for key, sequence in sorted(claims.items()):
            if not key.startswith("activity-signin:"):
                continue
            raw_date = key.removeprefix("activity-signin:")
            try:
                calendar_date = datetime.strptime(
                    raw_date, "%Y-%m-%d"
                ).date()
            except ValueError:
                continue
            value_time = (
                now.hour * 10000 + now.minute * 100 + now.second
                if calendar_date == now.date()
                else 0
            )
            days.append(
                ActivitySigninDay(
                    (
                        calendar_date.year * 10000
                        + calendar_date.month * 100
                        + calendar_date.day,
                        value_time,
                        0xFFFFFFFF,
                        int(sequence),
                    )
                )
            )
        calendar = ActivitySigninCalendar(tuple(days[-32:]))
        packet, packet_bits = encode_server_command_batch(
            (
                ServerCommand(
                    ACTIVITY_SIGNIN_CALENDAR_COMMAND,
                    calendar,
                    0,
                ),
            ),
            include_terminator=True,
        )
        s.send_reliable_ordered(
            (packet, packet_bits),
            track=True,
            label="activity-signin-calendar",
        )
        if changed and not DAILY_LOGIN_REWARDS_ENABLED:
            CharacterService._request_account_save(
                s, "activity sign-in recorded", flush=True
            )

    def _buy_numbered_storage_expansion(
            self, s: Session, transaction: Transaction, category: str,
    ) -> None:
        if len(transaction.entries) != 1 or transaction.field_80:
            raise ValueError("invalid storage expansion transaction")
        entry = transaction.entries[0]
        # R225's BuyOffersWithoutShop sends operation 3 and quantity 1 at
        # +0x5c for both slot buttons. A single ordinary purchase is valid too.
        if (entry.amount, entry.field_5c) not in {(3, 1), (1, 0), (1, 1)}:
            raise ValueError("a numbered storage expansion must buy one row")
        prefix, storage, _, _ = _STORAGE_EXPANSIONS[category]
        from dso_server.persistence.readonly_db import connect

        with s.flow_lock:
            inventory = s.gameplay_inventory
            currency = s.gameplay_currency_state
            if inventory is None or currency is None or s.gameplay_character is None:
                raise ValueError("player inventory is not initialized")
            tier = getattr(inventory, f"{storage}_upgrade")
            if entry.offer_id != f"{prefix}{tier:02d}":
                raise ValueError("storage expansion is not the next tier")
            updated = _extend_storage(inventory, category, 1)
            row = connect(self.static_database_path).execute(
                "SELECT offer.PriceRC FROM _Template_Offer AS offer "
                "JOIN _Template_Item AS item ON item.Id = offer.Item "
                "WHERE offer.Id = ? AND offer.Item = offer.Id "
                "AND item.ItemCategory = ? AND offer.Amount = 1",
                (entry.offer_id, category),
            ).fetchone()
            if row is None or int(row[0] or 0) <= 0:
                raise ValueError("storage expansion has no Andermant price")
            price = PurchasePrice(rc=int(row[0]))
            currency, _ = debit_currency(currency, price)
            actor_id = inventory.actor_id
            refresh = equipment_allocation_snapshot(updated)
            # Another character can spend from this account's wallet. Commit
            # the debit first so a rejected debit cannot grant the slots.
            s.gameplay_currency_state = currency
            s.gameplay_inventory = updated
            currency = s.gameplay_currency_state

        try:
            from dso_server.protocol.player_init_protocol import (
                SPECIAL_OFFER_COMMAND,
            )
            refreshed_extensions = storage_extension_offers(
                self.static_database_path,
                updated.storage_upgrade,
                updated.bank_storage_upgrade,
            )
            packet, bits = encode_server_command_batch((
                ServerCommand(INVENTORY_INFO_COMMAND, refresh, actor_id),
                ServerCommand(CURRENCY_CHANGED_COMMAND, currency, actor_id),
                ServerCommand(UPDATE_PROGRESS_TIER_SPENDER_CHALLENGES_COMMAND,
                              UpdateProgressTierSpenderChallenges(price.rc), 0),
                ServerCommand(SPECIAL_OFFER_COMMAND, refreshed_extensions, 0),
            ), include_terminator=True)
            CharacterService._send_world_loot_state_batch(
                s, packet, bits, label="storage-expansion-purchase",
            )
        finally:
            CharacterService._request_account_save(s, "storage expansion purchase", flush=True)
        self._credit_tier_spender_progress(s, price.rc)

    def _handle_transaction(self, s: Session, payload: bytes) -> None:
        transaction = decode_transaction(payload)
        CharacterService._accept_gameplay_state_command(
            s, TRANSACTION_COMMAND
        )
        CharacterService._sync_inventory_live_health(s)
        with s.flow_lock:
            s.gameplay_client_command_state[TRANSACTION_COMMAND] = transaction
            inventory = (
                None if s.gameplay_inventory is None
                else clone_inventory_info(s.gameplay_inventory)
            )
            currency = s.gameplay_currency_state
            game_currencies = dict(s.gameplay_game_currencies)
            next_item_id = s.gameplay_next_item_id
            open_shop_id = s.gameplay_open_shop_id
            open_offers = s.gameplay_open_shop_offers
            buyback = list(copy.deepcopy(s.gameplay_vendor_buyback))
            character = copy.deepcopy(s.gameplay_character)
            actor_id = int(
                getattr(s, "gameplay_remote_actor_id", 0)
                or (
                    CharacterService._remote_actor_id(character.character_id)
                    if character is not None else LOCAL_PLAYER_ACTOR_ID
                )
            )

        try:
            if not transaction.entries or any(
                entry is None for entry in transaction.entries
            ):
                raise ValueError("transaction has no concrete offer entries")
            expansion = next((
                category for entry in transaction.entries
                if (category := _numbered_storage_expansion(entry.offer_id)) is not None
            ), None)
            if expansion is not None:
                self._buy_numbered_storage_expansion(s, transaction, expansion)
                return
            if any(entry.offer_id.startswith("quickbar_") for entry in transaction.entries):
                # The bar's plus button buys a direct offer without opening
                # an NPC shop. Validate its tier and price independently.
                if len(transaction.entries) != 1 or transaction.field_80:
                    raise ValueError("invalid quickbar extension transaction")
                entry = transaction.entries[0]
                with s.flow_lock:
                    current = s.gameplay_quickbar_info
                    next_count = int(current.quickbar_amount) + 1
                    # The client encodes this single direct purchase with
                    # amount=3; it is not a request for three extensions.
                    expected_offer = f"quickbar_{next_count - 1}"
                    if (entry.amount not in {1, 3} or next_count > 10
                            or entry.offer_id not in {"quickbar_1", expected_offer}):
                        raise ValueError(
                            f"quickbar extension is not the next unlock: "
                            f"offer={entry.offer_id!r}, amount={entry.amount}, "
                            f"owned={current.quickbar_amount}, expected={expected_offer}"
                        )
                    with sqlite3.connect(
                        self.static_database_path.resolve().as_uri() + "?mode=ro", uri=True
                    ) as database:
                        offer_columns = {
                            str(column[1])
                            for column in database.execute(
                                "PRAGMA table_info(_Template_Offer)"
                            )
                        }
                        # R225 has no DirectlyBuyOffer column. This branch has
                        # already constrained the request to the next exact
                        # quickbar_N offer, so the row's matching Item id is
                        # sufficient evidence for that legacy schema.
                        direct_buy_expression = (
                            "DirectlyBuyOffer"
                            if "DirectlyBuyOffer" in offer_columns else "1"
                        )
                        row = database.execute(
                            "SELECT PriceRC, Item, "
                            f"{direct_buy_expression} FROM _Template_Offer WHERE Id=?",
                            (expected_offer,),
                        ).fetchone()
                    if (row is None or row[1] != entry.offer_id
                            or not row[2] or int(row[0]) <= 0):
                        raise ValueError("invalid direct quickbar offer")
                    if s.gameplay_currency_state is None or s.gameplay_character is None:
                        raise ValueError("player currency is not initialized")
                    price = PurchasePrice(rc=int(row[0]))
                    updated_currency, _, _ = debit_purchase_currency(
                        s.gameplay_currency_state, dict(s.gameplay_game_currencies), price,
                        shop_currency_resource=None,
                    )
                    updated_bar = replace(current, quickbar_amount=next_count)
                    packet, packet_bits = encode_server_command_batch((
                        ServerCommand(CURRENCY_CHANGED_COMMAND, updated_currency, actor_id),
                        ServerCommand(QUICKBAR_INFO_COMMAND, updated_bar, actor_id),
                        ServerCommand(UPDATE_PROGRESS_TIER_SPENDER_CHALLENGES_COMMAND,
                                      UpdateProgressTierSpenderChallenges(price.rc), 0),
                    ), include_terminator=True)
                    s.gameplay_currency_state = updated_currency
                    s.gameplay_quickbar_info = updated_bar
                CharacterService._send_world_loot_state_batch(
                    s, packet, packet_bits, label="quickbar-extension-purchase")
                CharacterService._request_account_save(s, "quickbar extension purchase", flush=True)
                return
            if transaction.shop_id != open_shop_id:
                # The chest's lockpick prompt can submit several lockpick
                # offer rows (or set the transaction mode bit) without an
                # NPC shop context. Resolve each submitted offer from static
                # data and accept this narrow transaction only when every
                # row is a priced lockpick offer.
                direct_lockpick_rows = []
                if transaction.entries:
                    with sqlite3.connect(
                        self.static_database_path.resolve().as_uri() + "?mode=ro", uri=True
                    ) as database:
                        for entry in transaction.entries:
                            if entry is None or not 1 <= entry.amount <= 1000:
                                direct_lockpick_rows = []
                                break
                            row = database.execute(
                                "SELECT PriceRC, Item, Amount FROM _Template_Offer "
                                "WHERE Id=? COLLATE NOCASE",
                                (entry.offer_id,),
                            ).fetchone()
                            if (
                                row is None
                                or str(row[1] or "").casefold() != "lockpick"
                                or int(row[0] or 0) <= 0
                            ):
                                direct_lockpick_rows = []
                                break
                            direct_lockpick_rows.append((entry, row))
                if direct_lockpick_rows:
                    if inventory is None or currency is None or character is None:
                        raise ValueError("player inventory is not initialized")
                    lockpick_count = sum(
                        max(1, int(row[2] or 1)) * entry.amount
                        for entry, row in direct_lockpick_rows
                    )
                    price = PurchasePrice(rc=sum(
                        int(row[0]) * entry.amount
                        for entry, row in direct_lockpick_rows
                    ))
                    definition = load_purchase_item_definition(
                        self.static_database_path, "lockpick",
                    )
                    currency, game_currencies, game_currency_update = debit_purchase_currency(
                        currency, game_currencies, price,
                        shop_currency_resource=None,
                    )
                    mutation = add_purchased_item(
                        inventory, definition, lockpick_count,
                        next_item_id=next_item_id,
                        item_level=max(1, int(character.level)),
                    )
                    mutation.delta.equipment_slots = {}
                    mutation.final.equipment_slots = {}
                    commands = [
                        ServerCommand(INVENTORY_INFO_COMMAND, mutation.delta, LOCAL_PLAYER_ACTOR_ID),
                        ServerCommand(CURRENCY_CHANGED_COMMAND, currency, LOCAL_PLAYER_ACTOR_ID),
                    ]
                    if game_currency_update is not None:
                        commands.append(ServerCommand(
                            GAME_CURRENCY_CHANGED_COMMAND,
                            game_currency_update, LOCAL_PLAYER_ACTOR_ID,
                        ))
                    commands.extend((
                        ServerCommand(INVENTORY_INFO_COMMAND, mutation.final, LOCAL_PLAYER_ACTOR_ID),
                        ServerCommand(CURRENCY_CHANGED_COMMAND, currency, LOCAL_PLAYER_ACTOR_ID),
                    ))
                    packet, packet_bits = encode_server_command_batch(
                        tuple(commands), include_terminator=True,
                    )
                    with s.flow_lock:
                        s.gameplay_currency_state = currency
                        s.gameplay_game_currencies = game_currencies
                        s.gameplay_inventory = inventory
                        s.gameplay_next_item_id = mutation.next_item_id
                    s.send_reliable_ordered_split(
                        packet, total_bit_length=packet_bits,
                        track=True, label_prefix="direct-lockpick-purchase",
                    )
                    self._credit_tier_spender_progress(s, price.rc)
                    CharacterService._persist_gameplay_session(
                        self, s, reason="direct lockpick transaction",
                    )
                    print(
                        f"[{GAMEPLAY_SERVICE_NAME}] handled direct lockpick "
                        f"purchase ({lockpick_count} lockpick(s) for {price.rc} Andermant)"
                    )
                    return
                # Some global offers are submitted directly from the store
                # without opening an NPC shop. Accept only a single offer
                # explicitly marked DirectlyBuyOffer in static data; this
                # covers the Andermant lockpick buttons while preserving the
                # normal open-shop validation for every other transaction.
                if len(transaction.entries) == 1 and not transaction.field_80:
                    direct_entry = transaction.entries[0]
                    if not 1 <= direct_entry.amount <= 1000:
                        raise ValueError("transaction amount is outside 1..1000")
                    with sqlite3.connect(
                        self.static_database_path.resolve().as_uri() + "?mode=ro", uri=True
                    ) as database:
                        row = database.execute(
                            "SELECT PriceRC, Item, Amount, DirectlyBuyOffer, "
                            "ScaleToPlayerLevel FROM _Template_Offer WHERE Id=?",
                            (direct_entry.offer_id,),
                        ).fetchone()
                    if (
                        row is not None
                        and (row[3] or str(row[1] or "").casefold() == "lockpick")
                        and int(row[0] or 0) > 0
                    ):
                        if inventory is None or currency is None or character is None:
                            raise ValueError("player inventory is not initialized")
                        definition = load_purchase_item_definition(
                            self.static_database_path, str(row[1]),
                        )
                        price = PurchasePrice(rc=int(row[0]) * direct_entry.amount)
                        currency, game_currencies, game_currency_update = debit_purchase_currency(
                            currency, game_currencies, price,
                            shop_currency_resource=None,
                        )
                        mutation = add_purchased_item(
                            inventory, definition,
                            max(1, int(row[2] or 1)) * direct_entry.amount,
                            next_item_id=next_item_id,
                            item_level=max(1, int(character.level)),
                        )
                        mutation.delta.equipment_slots = {}
                        mutation.final.equipment_slots = {}
                        commands = [
                            ServerCommand(INVENTORY_INFO_COMMAND, mutation.delta, LOCAL_PLAYER_ACTOR_ID),
                            ServerCommand(CURRENCY_CHANGED_COMMAND, currency, LOCAL_PLAYER_ACTOR_ID),
                        ]
                        if game_currency_update is not None:
                            commands.append(ServerCommand(
                                GAME_CURRENCY_CHANGED_COMMAND,
                                game_currency_update, LOCAL_PLAYER_ACTOR_ID,
                            ))
                        commands.extend((
                            ServerCommand(INVENTORY_INFO_COMMAND, mutation.final, LOCAL_PLAYER_ACTOR_ID),
                            ServerCommand(CURRENCY_CHANGED_COMMAND, currency, LOCAL_PLAYER_ACTOR_ID),
                        ))
                        packet, packet_bits = encode_server_command_batch(
                            tuple(commands), include_terminator=True,
                        )
                        with s.flow_lock:
                            s.gameplay_currency_state = currency
                            s.gameplay_game_currencies = game_currencies
                            s.gameplay_inventory = inventory
                            s.gameplay_next_item_id = mutation.next_item_id
                        s.send_reliable_ordered_split(
                            packet, total_bit_length=packet_bits,
                            track=True, label_prefix="direct-offer-purchase",
                        )
                        self._credit_tier_spender_progress(s, price.rc)
                        CharacterService._persist_gameplay_session(
                            self, s, reason="direct offer transaction",
                        )
                        print(
                            f"[{GAMEPLAY_SERVICE_NAME}] handled direct offer "
                            f"{direct_entry.offer_id!r}: delivered "
                            f"{[(item.template_id, item.amount) for item in mutation.changed_items]} "
                            f"for {price.rc} Andermant"
                        )
                        return
                raise ValueError(
                    "transaction does not match the currently opened shop "
                    f"(transaction_shop={transaction.shop_id!r}, "
                    f"open_shop={open_shop_id!r}, field_80={transaction.field_80}, "
                    f"entries={[(entry.offer_id, entry.amount) if entry else None for entry in transaction.entries]!r})"
                )
            if (
                inventory is None
                or currency is None
                or character is None
            ):
                raise ValueError("player inventory is not initialized")

            # ClientTradingManager writes operation 4 for sale and 5 for
            # restore in the final uint32, with an empty offer id in both.
            item_entries = tuple(e for e in transaction.entries if not e.offer_id)
            if item_entries:
                if len(item_entries) != len(transaction.entries):
                    raise ValueError("transaction mixes items and shop offers")
                if open_offers is None or not open_offers.player_can_sell:
                    raise ValueError("this shop does not allow item trading")
                builder = InventoryMutationBuilder(inventory, next_item_id)
                gold_delta = 0
                traded_templates = []
                for entry in item_entries:
                    if entry.amount == 4:
                        item = builder.item(entry.field_58)
                        if int(item.item_id) in builder.inventory.equipment_slots:
                            raise ValueError("equipped items cannot be sold")
                        if not (int(item.item_id) in builder.inventory.storage_58
                                or int(item.item_id) in builder.inventory.storage_80):
                            raise ValueError("sale item must be in the backpack")
                        value = item_sell_value(self.static_database_path, item, item.amount)
                        sold = builder.consume(item.item_id)
                        traded_templates.append(sold.template_id)
                        buyback.insert(0, (sold, value))
                        # Bound retained item data per character; newest first.
                        buyback = buyback[:20]
                        gold_delta += value
                    elif entry.amount == 5:
                        index = next((i for i, (item, _) in enumerate(buyback)
                                      if int(item.item_id) == int(entry.field_58)), None)
                        if index is None:
                            raise ValueError("item is no longer available for repurchase")
                        item, value = buyback.pop(index)
                        traded_templates.append(item.template_id)
                        definition = load_purchase_item_definition(
                            self.static_database_path, item.template_id)
                        builder.restore_item(item, ingredient_bag=definition.ingredient_bag)
                        gold_delta -= value
                    else:
                        raise ValueError("unknown item trading operation")
                if int(currency.gold) + gold_delta < 0:
                    raise ValueError("not enough gold to repurchase items")
                currency = replace(currency, amount=int(currency.gold) + gold_delta)
                mutation = builder.finish()
                refreshed = replace(open_offers, field_60=True, offers=(),
                    payment_items=(), categories=(),
                    sold_items=tuple(copy.deepcopy(item) for item, _ in buyback))
                packet, packet_bits = encode_server_command_batch((
                    ServerCommand(INVENTORY_INFO_COMMAND, mutation.delta, actor_id),
                    ServerCommand(CURRENCY_CHANGED_COMMAND, currency, actor_id),
                    ServerCommand(INVENTORY_INFO_COMMAND, mutation.final, actor_id),
                    ServerCommand(OFFER_COMMAND, refreshed, 0),
                ), include_terminator=True)
                with s.flow_lock:
                    s.gameplay_currency_state = currency
                    s.gameplay_inventory = mutation.inventory
                    s.gameplay_next_item_id = mutation.next_item_id
                    s.gameplay_vendor_buyback = tuple(buyback)
                CharacterService._send_world_loot_state_batch(
                    s, packet, packet_bits, label="vendor-item-transaction")
                CharacterService._request_account_save(
                    s, "vendor sale/repurchase", flush=True)
                if _transaction_touches_npc_gates(traded_templates):
                    CharacterService._quest_refresh_npc_infos(self, s)
                return
            if open_offers is None:
                raise ValueError(
                    "the currently opened shop has no purchase offers"
                )
            if transaction.field_80:
                raise ValueError("unsupported transaction mode")

            offers_by_id = {
                offer.resource_id: offer
                for offer in open_offers.offers
                if offer is not None
            }
            purchases = []
            total_price = None
            for entry in transaction.entries:
                if not 1 <= entry.amount <= 1000:
                    raise ValueError("transaction amount is outside 1..1000")
                offer = offers_by_id.get(entry.offer_id)
                if offer is None:
                    raise ValueError(
                        f"offer {entry.offer_id!r} is not in shop "
                        f"{transaction.shop_id!r}"
                    )
                definition = load_purchase_item_definition(
                    self.static_database_path, offer.item_id
                )
                price = price_for_offer(offer, entry.amount)
                total_price = (
                    price if total_price is None else total_price + price
                )
                purchases.append((entry, offer, definition))

            shop_currency_resource = load_shop_currency_resource(
                self.static_database_path, transaction.shop_id
            )
            (
                currency,
                game_currencies,
                game_currency_update,
            ) = debit_purchase_currency(
                currency,
                game_currencies,
                total_price,
                shop_currency_resource=shop_currency_resource,
            )
            changed_items = []
            max_roll_item_ids = set()
            replaced_item_ids = []
            replacements = {}
            timed_offers = []
            now = datetime.now(timezone.utc)
            timestamp = (
                now.year, now.month, now.day,
                now.hour, now.minute, now.second,
            )
            timed_counts = dict(s.gameplay_timed_offer_purchases)
            expanded_storage = False
            for entry, offer, definition in purchases:
                if definition.item_category in _STORAGE_EXPANSIONS:
                    inventory = _extend_storage(
                        inventory, definition.item_category, offer.amount * entry.amount,
                    )
                    expanded_storage = True
                    continue
                mutation = add_purchased_item(
                    inventory,
                    definition,
                    offer.amount * entry.amount,
                    next_item_id=next_item_id,
                    item_level=(
                        offer.item_level_override
                        or max(1, int(character.level))
                    ),
                )
                if offer.unlocked_socket_count:
                    for purchased_item in mutation.changed_items:
                        purchased_item.socket_count = (
                            offer.unlocked_socket_count
                        )
                        purchased_item.socketed_templates = [
                            "" for _ in range(offer.unlocked_socket_count)
                        ]
                if offer.base_enchantment_tier_override >= 0:
                    for purchased_item in mutation.changed_items:
                        purchased_item.field_38 = (
                            offer.base_enchantment_tier_override
                        )
                next_item_id = mutation.next_item_id
                changed_items.extend(mutation.changed_items)
                if offer.enchantment_roll_quality_override >= 0:
                    max_roll_item_ids.update(
                        int(item.item_id) for item in mutation.changed_items
                    )
                replaced_item_ids.extend(mutation.replaced_item_ids)
                replacements.update(mutation.replacements)
                if offer.timed_offer:
                    count = timed_counts.get(offer.resource_id, 0) + entry.amount
                    timed_counts[offer.resource_id] = count
                    timed_offers.append(
                        TimedOffer(
                            offer.resource_id, count, 0, timestamp
                        )
                    )

            changed_item_ids = tuple(
                int(item.item_id) for item in changed_items
            )
            roll_difficulty = max(
                (
                    offer.base_enchantment_tier_override
                    for _, offer, _ in purchases
                    if offer.base_enchantment_tier_override >= 0
                ),
                default=int(s.gameplay_map_difficulty),
            )
            enchanted_item_ids = roll_new_equipment_enchantments(
                self.static_database_path,
                inventory,
                changed_item_ids,
                class_name=CLASS_NAMES[int(character.class_id)].lower(),
                map_difficulty=roll_difficulty,
            )
            if max_roll_item_ids:
                items_by_id = {
                    int(item.item_id): item for item in inventory.items
                }
                for item_id in max_roll_item_ids:
                    item = items_by_id.get(item_id)
                    if item is None:
                        continue
                    item.field_18 = 14469
                    tier_override = int(item.field_38) if int(item.field_38) > 0 else 7
                    item.enchantments = [
                        replace(
                            enchantment,
                            value=1.0,
                            field_08=tier_override,
                            field_0c=item.item_level,
                        )
                        for enchantment in item.enchantments
                    ]
                changed_items = [
                    items_by_id[int(item.item_id)]
                    for item in changed_items
                ]
            refresh_inventory_economy_values(
                self.static_database_path,
                inventory,
                item_ids=tuple(
                    int(item.item_id) for item in changed_items
                ),
                force_melt_value=True,
            )
            items_by_id = {
                int(item.item_id): item for item in inventory.items
            }
            changed_items = [
                items_by_id[int(item.item_id)]
                for item in changed_items
            ]

            delta_inventory = clone_inventory_info(inventory, changed_items)
            delta_inventory.changed_item_ids = list(replaced_item_ids)
            delta_inventory.field_158 = dict(replacements)
            delta_inventory.field_1e0 = True
            final_inventory = clone_inventory_info(inventory, ())
            final_inventory.changed_item_ids = []
            final_inventory.field_158 = {}
            final_inventory.field_1e0 = False
            delta_inventory.equipment_slots = {}
            final_inventory.equipment_slots = {}

            commands = []
            if total_price.rc:
                commands.append(
                    ServerCommand(
                        UPDATE_PROGRESS_TIER_SPENDER_CHALLENGES_COMMAND,
                        UpdateProgressTierSpenderChallenges(total_price.rc),
                        0,
                    )
                )
            if timed_offers:
                commands.append(
                    ServerCommand(
                        TIMED_OFFERS_INFO_COMMAND,
                        TimedOffersInfo(0, tuple(timed_offers)),
                        actor_id,
                    )
                )
            commands.extend((
                ServerCommand(
                    INVENTORY_INFO_COMMAND,
                    delta_inventory,
                    actor_id,
                ),
                ServerCommand(
                    CURRENCY_CHANGED_COMMAND,
                    currency,
                    actor_id,
                ),
            ))
            if game_currency_update is not None:
                commands.append(
                    ServerCommand(
                        GAME_CURRENCY_CHANGED_COMMAND,
                        game_currency_update,
                        actor_id,
                    )
                )
            commands.extend((
                ServerCommand(
                    INVENTORY_INFO_COMMAND,
                    final_inventory,
                    actor_id,
                ),
                ServerCommand(
                    QUICKBAR_INFO_COMMAND,
                    s.gameplay_quickbar_info,
                    actor_id,
                ),
                ServerCommand(
                    CURRENCY_CHANGED_COMMAND,
                    currency,
                    actor_id,
                ),
            ))
            refresh_live_inventory = any(
                definition.item_category.strip().casefold()
                in {"pet", "key", "travelitem"}
                for _entry, _offer, definition in purchases
            )
            if refresh_live_inventory:
                # The R225 client can keep these item categories cached after
                # an ordinary delta/final pair. A complete authoritative bag
                # snapshot makes newly bought pets, map keys and TravelItems
                # visible to the open inventory and map-entry gates at once.
                live_inventory_refresh = clone_inventory_info(inventory)
                live_inventory_refresh.changed_item_ids = []
                live_inventory_refresh.field_158 = {}
                live_inventory_refresh.field_1e0 = False
                commands.append(ServerCommand(
                    INVENTORY_INFO_COMMAND,
                    live_inventory_refresh,
                    actor_id,
                ))
            packet, packet_bits = encode_server_command_batch(
                tuple(commands), include_terminator=True
            )
        except ValueError as exc:
            print(
                f"[{GAMEPLAY_SERVICE_NAME}] rejected Transaction: {exc}"
            )
            return

        with s.flow_lock:
            s.gameplay_currency_state = currency
            s.gameplay_inventory = inventory
            s.gameplay_game_currencies = game_currencies
            s.gameplay_next_item_id = next_item_id
            s.gameplay_timed_offer_purchases = timed_counts
        try:
            s.send_reliable_ordered_split(
                packet,
                total_bit_length=packet_bits,
                track=True,
                label_prefix='vendor-purchase-vendor-purchase',
            )
        finally:
            if expanded_storage:
                CharacterService._persist_gameplay_session(
                    self, s, reason="storage expansion purchase", flush=True,
                )
        if total_price.rc:
            self._credit_tier_spender_progress(s, total_price.rc)
        print(
            f"[{GAMEPLAY_SERVICE_NAME}] handled Transaction for "
            f"{transaction.shop_id!r}: delivered "
            f"{[(item.template_id, item.amount) for item in changed_items]} "
            f"with price={total_price.as_tuple()} "
            f"({len(packet)} bytes/{packet_bits} bits)"
        )
        if _transaction_touches_npc_gates(
            item.template_id for item in changed_items
        ):
            CharacterService._quest_refresh_npc_infos(self, s)
        if not expanded_storage:
            CharacterService._persist_gameplay_session(
                self, s, reason='vendor transaction'
            )
