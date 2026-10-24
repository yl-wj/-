"""恢复会话时，调试接口应保留消息和业务按钮。"""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from wj_ai.api.server import WJServer
from wj_ai.core.tracker import BotMessage, DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.flow.flow import Flow


class InspectHistoryTests(unittest.TestCase):
    def test_history_includes_saved_order_buttons(self):
        tracker = DialogueStateTracker(sender_id="inspect-resume-test")
        tracker.set_slot("user_id", "1002")
        tracker.update_with_message(UserMessage(text="我要退款"))
        buttons = [{"title": "选择订单", "payload": "/SetSlots(order_id=order42)"}]
        tracker.add_bot_message(BotMessage(text="请选择订单", data={"buttons": buttons}))
        restored = DialogueStateTracker.from_dict(tracker.to_dict())
        agent = AsyncMock()
        agent.get_tracker.return_value = restored

        with TestClient(WJServer(agent=agent).app) as client:
            response = client.get("/api/tracker/inspect-resume-test/full")

        self.assertEqual(response.status_code, 200)
        state = response.json()
        self.assertEqual(state["slots"]["user_id"], "1002")
        self.assertEqual(state["events"][0]["text"], "我要退款")
        self.assertEqual(state["events"][1]["text"], "请选择订单")
        self.assertEqual(state["events"][1]["buttons"], buttons)

    def test_history_preserves_structured_order_cards(self):
        tracker = DialogueStateTracker(sender_id="inspect-card-test")
        tracker.update_with_message(UserMessage(text="查询订单"))
        custom = {"type": "order_detail", "order": {"id": "DEMO-42", "paid_amount": "0.30"}}
        tracker.add_bot_message(BotMessage(text="订单详情", data={"custom": custom}))
        agent = AsyncMock()
        agent.get_tracker.return_value = DialogueStateTracker.from_dict(tracker.to_dict())
        with TestClient(WJServer(agent=agent).app) as client:
            state = client.get("/api/tracker/inspect-card-test/full").json()
        self.assertEqual(state["events"][1]["custom"], custom)

    def test_flow_api_includes_condition_targets_for_mermaid(self):
        flow = Flow.from_dict("eligibility", {"steps": [
            {"id": "eligible", "if": "slots.postsale_eligible", "then": "collect", "else": "END"},
            {"id": "collect", "collect": "postsale_type", "next": "END"},
        ]})
        agent = AsyncMock()
        agent.flows = SimpleNamespace(flows=[flow])
        with TestClient(WJServer(agent=agent).app) as client:
            response = client.get("/api/flows")
        self.assertEqual(response.status_code, 200)
        step = response.json()[0]["steps"][0]
        self.assertEqual(step["condition"], "slots.postsale_eligible")
        self.assertEqual(step["then"], "collect")
        self.assertEqual(step["else"], "END")

    def test_websocket_preserves_order_card_payload(self):
        custom = {"type": "order_detail", "order": {"id": "DEMO-42", "paid_amount": "0.30"}}
        agent = AsyncMock()
        agent.handle_message.return_value = SimpleNamespace(messages=[{"text": "订单详情", "custom": custom}])
        with TestClient(WJServer(agent=agent).app) as client:
            with client.websocket_connect("/api/stream") as socket:
                socket.send_json({"type": "connect", "session_id": "inspect-card"})
                self.assertEqual(socket.receive_json()["type"], "connected")
                socket.send_json({"type": "message", "message": "查询订单"})
                response = socket.receive_json()
        self.assertEqual(response["type"], "bot_response")
        self.assertEqual(response["data"][0]["custom"], custom)


if __name__ == "__main__":
    unittest.main()
