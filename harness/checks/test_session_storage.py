"""内存与临时文件上的会话隔离、持久化和流程恢复。"""

import asyncio
from pathlib import Path
import tempfile
import unittest

from wj_ai.core.domain import Domain
from wj_ai.core.stores import create_tracker_store
from wj_ai.core.tracker import BotMessage, UserMessage


class SessionStorageChecks(unittest.IsolatedAsyncioTestCase):
    async def test_memory_sessions_keep_independent_slots_and_history(self):
        store = create_tracker_store("memory")
        domain = Domain.from_dict({"slots": {"order_id": {"type": "text"}}})
        store.set_domain(domain)
        first, second = await asyncio.gather(store.get_or_create_tracker("first"), store.get_or_create_tracker("second"))
        first.set_slot("order_id", "order-a")
        first.update_with_message(UserMessage(text="我的订单"))
        first.add_bot_message(BotMessage(text="您的订单是 order-a"))
        await store.save(first)
        await store.save(second)
        self.assertEqual((await store.retrieve("first")).get_slot("order_id"), "order-a")
        self.assertIsNone((await store.retrieve("second")).get_slot("order_id"))
        self.assertEqual((await store.retrieve("second")).get_messages_for_llm(), [])
        self.assertIsNone(domain.slots["order_id"].value)

    async def test_json_reload_restores_collect_step_and_exact_bot_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            domain = Domain.from_dict({"slots": {"order_id": {"type": "text"}}})
            store = create_tracker_store("json", path=temp, domain=domain)
            tracker = await store.get_or_create_tracker("session-a")
            tracker.start_flow("query_order_detail")
            tracker.dialogue_stack.top_flow_frame().slot_to_collect = "order_id"
            tracker.update_with_message(UserMessage(text="查订单"))
            payload = {"text": "选择订单", "buttons": [{"title": "订单A", "payload": "/SetSlots(order_id=order-a)"}]}
            tracker.add_bot_message(BotMessage(text=payload["text"], data=payload))
            await store.save(tracker)
            restored = await create_tracker_store("json", path=temp, domain=domain).retrieve("session-a")
            self.assertEqual(restored.active_flow, "query_order_detail")
            self.assertEqual(restored.dialogue_stack.top_flow_frame().slot_to_collect, "order_id")
            self.assertEqual(restored.dialogue_turns[-1].bot_messages[0].data, payload)
            self.assertEqual(len(list(Path(temp).glob("*.json"))), 1)

    async def test_deleting_one_session_preserves_the_other(self):
        store = create_tracker_store("memory")
        await store.get_or_create_tracker("first")
        await store.get_or_create_tracker("second")
        await store.delete("first")
        self.assertIsNone(await store.retrieve("first"))
        self.assertIsNotNone(await store.retrieve("second"))
        self.assertEqual(set(await store.keys()), {"second"})
