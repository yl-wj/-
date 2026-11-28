"""分类选项的数字回复、模型配置和会话持久化回归测试。"""

from copy import deepcopy
import json
import unittest

from wj_ai.core.domain import Domain
from wj_ai.core.slots import CategoricalSlot, TextSlot
from wj_ai.core.tracker import DialogueStateTracker
from wj_ai.dialogue_understanding.commands.slot_commands import SetSlotCommand
from wj_ai.shared.exceptions import InvalidSlotValueError


class CategoricalSlotChoiceTests(unittest.TestCase):
    def setUp(self):
        self.domain = Domain(slots={
            "delivery": CategoricalSlot("delivery", values=["普通快递", "次日达", "自提"]),
            "order_id": TextSlot("order_id"),
        })
        self.tracker = DialogueStateTracker(
            sender_id="categorical-choices", slots=deepcopy(self.domain.slots),
        )

    def test_numbers_are_resolved_to_choices_and_recorded_as_canonical_values(self):
        for value in (3, "3", " 3 ", "自提"):
            with self.subTest(value=value):
                events = SetSlotCommand("delivery", value).run(self.tracker)
                self.assertEqual(self.tracker.get_slot("delivery"), "自提")
                self.assertEqual(events[0]["value"], "自提")

    def test_invalid_choices_leave_the_slot_empty(self):
        for value in (0, -1, 99, "其他", True, 3.0):
            with self.subTest(value=value):
                with self.assertLogs(
                    "wj_ai.dialogue_understanding.commands.slot_commands", level="ERROR",
                ):
                    events = SetSlotCommand("delivery", value).run(self.tracker)
                self.assertEqual(events, [])
                self.assertIsNone(self.tracker.get_slot("delivery"))

    def test_a_literal_numeric_category_takes_priority_over_its_position(self):
        self.tracker.slots["delivery"] = CategoricalSlot("delivery", values=["2", "自提"])
        SetSlotCommand("delivery", "2").run(self.tracker)
        self.assertEqual(self.tracker.get_slot("delivery"), "2")

    def test_text_slots_keep_numeric_values_as_text(self):
        SetSlotCommand("order_id", 3).run(self.tracker)
        self.assertEqual(self.tracker.get_slot("order_id"), "3")

    def test_model_round_trip_preserves_choices_and_validation(self):
        restored = Domain.from_dict(json.loads(json.dumps(self.domain.to_dict())))
        slot = restored.slots["delivery"]
        self.assertEqual(slot.values, ["普通快递", "次日达", "自提"])
        with self.assertRaises(InvalidSlotValueError):
            slot.value = "无效选项"

    def test_tracker_round_trip_without_domain_preserves_choices(self):
        restored = DialogueStateTracker.from_dict(
            json.loads(json.dumps(self.tracker.to_dict())),
        )
        self.assertEqual(restored.slots["delivery"].values, ["普通快递", "次日达", "自提"])
        SetSlotCommand("delivery", 3).run(restored)
        self.assertEqual(restored.get_slot("delivery"), "自提")


if __name__ == "__main__":
    unittest.main()
