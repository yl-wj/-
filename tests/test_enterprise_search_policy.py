"""回复阶段的上下文回归测试，不连接数据库或外部模型。"""

from copy import deepcopy
import json
import unittest
from unittest.mock import AsyncMock

from wj_ai.core.tracker import BotMessage, DialogueStateTracker, UserMessage
from wj_ai.dialogue_understanding.stack.stack_frame import ChitChatStackFrame, SearchStackFrame
from wj_ai.policies.enterprise_search_policy import EnterpriseSearchPolicy
from wj_ai.retrieval.base_retriever import SearchResult
from wj_ai.shared.llm.base_client import LLMResponse


class RecordingClient:
    def __init__(self, *answers):
        self.answers = list(answers) or ["我们继续了解小米手机的具体机型。"]
        self.requests = []

    async def complete(self, messages):
        self.requests.append(deepcopy(messages))
        return LLMResponse(content=self.answers.pop(0))


def make_tracker(message="对", sender_id="memory-test", subject="小米手机"):
    tracker = DialogueStateTracker(sender_id=sender_id)
    tracker.update_with_message(UserMessage(text=f"帮我查询{subject}有什么品牌", sender_id=sender_id))
    tracker.add_bot_message(BotMessage(text=f"需要帮你了解{subject}的具体机型吗？"))
    tracker.update_with_message(UserMessage(text=message, sender_id=sender_id))
    return tracker


class ReplyMemoryTests(unittest.IsolatedAsyncioTestCase):
    def assert_context(self, messages, current="对", subject="小米手机"):
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1:], [
            {"role": "user", "content": f"帮我查询{subject}有什么品牌"},
            {"role": "assistant", "content": f"需要帮你了解{subject}的具体机型吗？"},
            {"role": "user", "content": current},
        ])

    async def test_chitchat_keeps_context_for_short_confirmation(self):
        tracker = make_tracker()
        tracker.dialogue_stack.push(ChitChatStackFrame())
        client = RecordingClient()
        prediction = await EnterpriseSearchPolicy(llm_client=client).predict(tracker)
        self.assertEqual(prediction.metadata["text"], "我们继续了解小米手机的具体机型。")
        self.assert_context(client.requests[0])

    async def test_empty_search_fallback_keeps_context(self):
        tracker = make_tracker("我想了解具体机型")
        tracker.dialogue_stack.push(SearchStackFrame())
        retriever = AsyncMock()
        retriever.search.return_value = []
        client = RecordingClient()
        await EnterpriseSearchPolicy(llm_client=client, retriever=retriever).predict(tracker)
        retriever.search.assert_awaited_once()
        self.assert_context(client.requests[0], "我想了解具体机型")

    async def test_unusable_rag_answer_fallback_keeps_context(self):
        tracker = make_tracker("我想了解具体机型")
        tracker.dialogue_stack.push(SearchStackFrame())
        retriever = AsyncMock()
        retriever.search.return_value = [SearchResult(text="文档中没有对应的机型信息", score=1.0)]
        client = RecordingClient("[NO_RAG_ANSWER]", "我们继续了解小米手机的具体机型。")
        prediction = await EnterpriseSearchPolicy(llm_client=client, retriever=retriever).predict(tracker)
        self.assertEqual(len(client.requests), 2)
        self.assertEqual(prediction.metadata["text"], "我们继续了解小米手机的具体机型。")
        self.assert_context(client.requests[-1], "我想了解具体机型")

    async def test_restored_tracker_does_not_duplicate_latest_message(self):
        tracker = make_tracker()
        # MySQL 保存的是这份 JSON；序列化也会把当前轮次归入历史。
        state = json.loads(json.dumps(tracker.to_dict(), ensure_ascii=False))
        restored = DialogueStateTracker.from_dict(state)
        restored.dialogue_stack.push(ChitChatStackFrame())
        client = RecordingClient()
        await EnterpriseSearchPolicy(llm_client=client).predict(restored)
        self.assert_context(client.requests[0])

    async def test_history_is_bounded_and_keeps_current_message(self):
        tracker = DialogueStateTracker(sender_id="long-conversation")
        for index in range(8):
            tracker.update_with_message(UserMessage(text=f"第{index}轮用户消息"))
            tracker.add_bot_message(BotMessage(text=f"第{index}轮助手回复"))
        tracker.update_with_message(UserMessage(text="继续介绍"))
        tracker.dialogue_stack.push(ChitChatStackFrame())
        client = RecordingClient()
        await EnterpriseSearchPolicy(llm_client=client).predict(tracker)
        messages = client.requests[0]
        self.assertEqual(messages[1:], [
            message for index in range(3, 8) for message in [
                {"role": "user", "content": f"第{index}轮用户消息"},
                {"role": "assistant", "content": f"第{index}轮助手回复"},
            ]
        ] + [{"role": "user", "content": "继续介绍"}])

    async def test_one_policy_does_not_mix_sessions(self):
        client = RecordingClient("第一段回复", "第二段回复")
        policy = EnterpriseSearchPolicy(llm_client=client)
        for sender_id, subject in [("user-a", "小米手机"), ("user-b", "联想电脑")]:
            tracker = make_tracker(sender_id=sender_id, subject=subject)
            tracker.dialogue_stack.push(ChitChatStackFrame())
            await policy.predict(tracker)
        self.assert_context(client.requests[0], subject="小米手机")
        self.assert_context(client.requests[1], subject="联想电脑")

    async def test_without_tracker_still_answers_current_message(self):
        client = RecordingClient()
        await EnterpriseSearchPolicy(llm_client=client)._generate_chitchat_answer("你好")
        self.assertEqual(len(client.requests[0]), 2)
        self.assertEqual(client.requests[0][0]["role"], "system")
        self.assertEqual(client.requests[0][-1], {"role": "user", "content": "你好"})


if __name__ == "__main__":
    unittest.main()
