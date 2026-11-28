"""set slot 命令引号解析与 text 槽位类型兜底回归测试。"""

from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from wj_ai.core.domain import Domain
from wj_ai.core.slots import BoolSlot, CategoricalSlot, TextSlot
from wj_ai.core.tracker import DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.commands.slot_commands import (
    SetSlotCommand,
    clean_extracted_value,
)
from wj_ai.dialogue_understanding.generator.command_parser import CommandParser
from wj_ai.dialogue_understanding.generator.llm_generator import LLMCommandGenerator


class SetSlotParsingTests(unittest.TestCase):
    def setUp(self):
        self.parser = CommandParser()

    def test_quoted_numeric_strings_stay_strings(self):
        cases = [
            ('set slot receiver_phone "13900000088"', "receiver_phone", "13900000088"),
            ("set slot receiver_phone '13900000088'", "receiver_phone", "13900000088"),
            ('set slot order_id "001234"', "order_id", "001234"),
            ('set slot version "3.14"', "version", "3.14"),
            ('SetSlot("receiver_phone", "13900000088")', "receiver_phone", "13900000088"),
        ]
        for raw, expected_name, expected_value in cases:
            with self.subTest(raw=raw):
                cmd = self.parser.parse_single(raw)
                self.assertIsInstance(cmd, SetSlotCommand)
                self.assertEqual(cmd.name, expected_name)
                self.assertIsInstance(cmd.value, str)
                self.assertEqual(cmd.value, expected_value)

    def test_quoted_empty_string_is_preserved(self):
        cmd = self.parser.parse_single('set slot note ""')
        self.assertIsInstance(cmd, SetSlotCommand)
        self.assertIsInstance(cmd.value, str)
        self.assertEqual(cmd.value, "")

    def test_unquoted_literals_keep_typed_parsing(self):
        self.assertIs(clean_extracted_value("true"), True)
        self.assertIs(clean_extracted_value("false"), False)
        self.assertIsNone(clean_extracted_value("null"))
        self.assertEqual(clean_extracted_value("3"), 3)
        self.assertIs(type(clean_extracted_value("3")), int)
        self.assertEqual(clean_extracted_value("3.5"), 3.5)

        cmd_bool = self.parser.parse_single("set slot if_cancel_order true")
        self.assertIsInstance(cmd_bool, SetSlotCommand)
        self.assertIs(cmd_bool.value, True)

        cmd_int = self.parser.parse_single("set slot postsale_type 3")
        self.assertIsInstance(cmd_int, SetSlotCommand)
        self.assertIs(type(cmd_int.value), int)
        self.assertEqual(cmd_int.value, 3)


class TextSlotNormalizationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.domain = Domain(
            slots={
                "receiver_phone": TextSlot("receiver_phone"),
                "if_cancel_order": BoolSlot("if_cancel_order"),
                "postsale_type": CategoricalSlot(
                    "postsale_type", values=["退款", "退货", "换货"]
                ),
            }
        )

    async def _generate_with_raw_output(self, raw_output: str):
        llm = SimpleNamespace(
            complete=AsyncMock(
                return_value=SimpleNamespace(
                    content=raw_output,
                    model="test",
                    usage={},
                    latency=0.0,
                )
            )
        )
        tracker = DialogueStateTracker(
            sender_id="slot-norm-test",
            slots=self.domain.slots,
        )
        tracker.update_with_message(UserMessage(text="13900000088"))
        generator = LLMCommandGenerator(llm_client=llm)
        return await generator.generate(tracker, domain=self.domain, flows=[])

    async def test_unquoted_text_slot_value_is_coerced_to_str(self):
        result = await self._generate_with_raw_output("set slot receiver_phone 13900000088")
        self.assertEqual(len(result.commands), 1)
        cmd = result.commands[0]
        self.assertIsInstance(cmd, SetSlotCommand)
        self.assertEqual(cmd.name, "receiver_phone")
        self.assertIsInstance(cmd.value, str)
        self.assertEqual(cmd.value, "13900000088")

    async def test_non_text_slots_keep_parsed_types(self):
        bool_result = await self._generate_with_raw_output("set slot if_cancel_order true")
        self.assertIs(bool_result.commands[0].value, True)

        cat_result = await self._generate_with_raw_output("set slot postsale_type 3")
        self.assertIs(type(cat_result.commands[0].value), int)
        self.assertEqual(cat_result.commands[0].value, 3)


if __name__ == "__main__":
    unittest.main()
