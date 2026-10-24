"""售后订单按钮、槽位收集和调试接口之间的回归测试。"""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from wj_ai.agent.graph.nodes.understand import parse_set_slots_payload
from wj_ai.api.server import WJServer
from wj_ai.core.domain import Domain
from wj_ai.core.tracker import DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.dialogue_understanding.processor.command_processor import CommandProcessor
from wj_ai.policies.flow_policy import FlowPolicy


PROJECT = Path(__file__).resolve().parents[1] / "ecs_demo"


class PostsaleOrderSelectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.domain = Domain.load(PROJECT / "domain")
        self.flows = FlowLoader().load(PROJECT / "data" / "flows")
        self.tracker = DialogueStateTracker(
            sender_id="postsale-selection-test", slots=deepcopy(self.domain.slots),
        )
        self.tracker.start_flow("apply_postsale", step_id="collect_order")
        await FlowPolicy(flows=self.flows).predict(self.tracker)
        self.processor = CommandProcessor(domain=self.domain, flows=self.flows.flows)

    def choose_order(self):
        # 实际订单按钮使用这个 payload 格式，售后 Action 同样读取 order_id。
        payload = "/SetSlots(order_id=ord_demo_1001_04)"
        self.tracker.update_with_message(UserMessage(text=payload))
        return self.processor.process(parse_set_slots_payload(payload), self.tracker)

    async def test_order_button_fills_requested_slot(self):
        result = self.choose_order()
        self.assertEqual(result.commands_executed, 1)
        self.assertEqual(self.tracker.get_slot("order_id"), "ord_demo_1001_04")

    async def test_selected_order_survives_storage_and_reaches_slots_api(self):
        self.choose_order()
        state = json.loads(json.dumps(self.tracker.to_dict(), ensure_ascii=False))
        restored = DialogueStateTracker.from_dict(state, domain_slots=self.domain.slots)
        agent = AsyncMock()
        agent.get_tracker.return_value = restored
        with TestClient(WJServer(agent=agent).app) as client:
            response = client.get("/api/tracker/postsale-selection-test/full")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["slots"]["order_id"], "ord_demo_1001_04")

    async def test_collect_still_rejects_an_unrelated_slot(self):
        result = self.processor.process(
            parse_set_slots_payload("/SetSlots(postsale_type=退款)"), self.tracker,
        )
        self.assertEqual(result.commands_executed, 0)
        self.assertIsNone(self.tracker.get_slot("postsale_type"))


if __name__ == "__main__":
    unittest.main()
