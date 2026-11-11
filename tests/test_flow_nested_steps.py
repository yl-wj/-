"""分支中的多步操作、嵌套条件和模型序列化不能跳步。"""
# 测试用例：嵌套操作和收集在模型序列化后不能跳步。
from copy import deepcopy
import json
import unittest

from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.flow import Flow, FlowsList
from wj_ai.policies.flow_policy import FlowPolicy


class NestedFlowStepsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {
            "steps": [
                {"collect": "choice", "next": [
                    {"if": 'slots.choice == "edit"', "then": [
                        {"set_slots": [{"editing": True}]},
                        {"collect": "name", "ask_before_filling": True},
                        {"action": "action_save"},
                    ]},
                    {"else": [{"action": "action_skip"}]},
                ]},
                {"id": "finish", "action": "action_finish"},
            ],
        }

    async def test_nested_actions_and_collect_resume_outer_sequence_after_reload(self):
        original = deepcopy(self.config)
        flow = Flow.from_dict("edit", self.config)
        tracker = DialogueStateTracker(sender_id="nested-flow")
        tracker.set_slot("name", "旧姓名")
        tracker.start_flow("edit")
        policy = FlowPolicy(flows=FlowsList([flow]))
        self.assertEqual((await policy.predict(tracker)).metadata["slot_to_collect"], "choice")
        tracker.set_slot("choice", "edit")
        prediction = await policy.predict(tracker)
        self.assertEqual(prediction.metadata["slot_to_collect"], "name")
        self.assertTrue(tracker.get_slot("editing"))
        self.assertIsNone(tracker.get_slot("name"))

        # 模拟模型定义和会话状态都从磁盘重新加载，而非继续复用内存对象。
        reloaded_flow = Flow.from_dict("edit", json.loads(json.dumps(flow.as_dict())))
        self.assertEqual(reloaded_flow.as_dict(), flow.as_dict())
        tracker = DialogueStateTracker.from_dict(json.loads(json.dumps(tracker.to_dict())))
        policy = FlowPolicy(flows=FlowsList([reloaded_flow]))
        tracker.set_slot("name", "新姓名")
        self.assertEqual((await policy.predict(tracker)).action, "action_save")
        self.assertEqual((await policy.predict(tracker)).action, "action_finish")
        self.assertEqual((await policy.predict(tracker)).action, "action_flow_completed")
        self.assertIsNone(tracker.active_flow)
        self.assertIsNone(tracker.get_slot("name"))
        self.assertIsNone(tracker.get_slot("editing"))
        self.assertEqual(self.config, original)

    async def test_else_branch_runs_before_outer_continuation(self):
        policy = FlowPolicy(flows=FlowsList([Flow.from_dict("edit", self.config)]))
        tracker = DialogueStateTracker(sender_id="nested-else")
        tracker.start_flow("edit")
        await policy.predict(tracker)
        tracker.set_slot("choice", "skip")
        self.assertEqual((await policy.predict(tracker)).action, "action_skip")
        self.assertEqual((await policy.predict(tracker)).action, "action_finish")
        self.assertEqual((await policy.predict(tracker)).action, "action_flow_completed")

    async def test_null_slot_values_clear_stale_values_after_model_reload(self):
        flow = Flow.from_dict("reselect", {"steps": [
            {"set_slots": [{"order_id": None}, {"eligible": False}]},
            {"collect": "order_id"},
            {"action": "action_check_order"},
        ]})
        flow = Flow.from_dict("reselect", json.loads(json.dumps(flow.as_dict())))
        tracker = DialogueStateTracker(sender_id="reselect-order")
        tracker.set_slot("order_id", "old-order")
        tracker.set_slot("eligible", True)
        tracker.start_flow("reselect")

        prediction = await FlowPolicy(flows=FlowsList([flow])).predict(tracker)

        self.assertEqual(prediction.metadata["slot_to_collect"], "order_id")
        self.assertIsNone(tracker.get_slot("order_id"))
        self.assertIs(tracker.get_slot("eligible"), False)
        self.assertIn({"event": "slot_set", "name": "order_id", "value": None}, prediction.events)

    async def test_recursively_nested_condition_does_not_fall_into_other_branch(self):
        flow = Flow.from_dict("nested", {
            "steps": [{"collect": "choice", "next": [
                {"if": 'slots.choice == "edit"', "then": [
                    {"if": "slots.allow", "then": [
                        {"collect": "name"},
                        {"action": "action_save", "next": "END"},
                    ], "else": [{"action": "action_denied", "next": "END"}]},
                ]},
                {"else": "END"},
            ]}],
        })
        for allow, expected_action in ((True, "utter_ask_name"), (False, "action_denied")):
            with self.subTest(allow=allow):
                tracker = DialogueStateTracker(sender_id="recursive-branch")
                tracker.start_flow("nested")
                tracker.set_slot("allow", allow)
                policy = FlowPolicy(flows=FlowsList([flow]))
                await policy.predict(tracker)
                tracker.set_slot("choice", "edit")
                self.assertEqual((await policy.predict(tracker)).action, expected_action)
                if allow:
                    tracker.set_slot("name", "新姓名")
                    self.assertEqual((await policy.predict(tracker)).action, "action_save")
                self.assertEqual((await policy.predict(tracker)).action, "action_flow_completed")


if __name__ == "__main__":
    unittest.main()
