"""Conversation memory: trimming rules, protocol integrity, persistence."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentforge_x.memory import Conversation
from agentforge_x.types import Message, ToolCall


def user(text: str) -> Message:
    return Message(role="user", content=text)


def assistant(text: str) -> Message:
    return Message(role="assistant", content=text)


class ConversationTests(unittest.TestCase):
    def test_add_and_iterate(self) -> None:
        conversation = Conversation()
        conversation.add(user("hi"))
        self.assertEqual(len(conversation), 1)
        self.assertEqual(conversation.last().content, "hi")
        self.assertEqual([m.content for m in conversation], ["hi"])

    def test_clear(self) -> None:
        conversation = Conversation([user("a"), assistant("b")])
        conversation.clear()
        self.assertEqual(len(conversation), 0)
        self.assertIsNone(conversation.last())

    def test_to_messages_prepends_system_prompt(self) -> None:
        conversation = Conversation([user("hi")])
        payload = conversation.to_messages("be nice")
        self.assertEqual([m.role for m in payload], ["system", "user"])
        self.assertEqual(payload[0].content, "be nice")

    def test_no_system_prompt_means_no_system_message(self) -> None:
        payload = Conversation([user("hi")]).to_messages(None)
        self.assertEqual([m.role for m in payload], ["user"])

    def test_trimming_keeps_the_most_recent(self) -> None:
        conversation = Conversation(max_messages=3)
        for index in range(6):
            conversation.add(user(str(index)))
        self.assertEqual([m.content for m in conversation], ["3", "4", "5"])

    def test_trimming_preserves_leading_system_message(self) -> None:
        conversation = Conversation([Message(role="system", content="rules")], max_messages=3)
        for index in range(5):
            conversation.add(user(str(index)))
        self.assertEqual(conversation.messages[0].content, "rules")
        self.assertEqual(len(conversation), 3)

    def test_trimming_drops_orphaned_tool_messages(self) -> None:
        conversation = Conversation(max_messages=4)
        call = ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})
        conversation.extend(
            [
                user("add 1+2"),
                Message(role="assistant", tool_calls=[call]),
                Message(role="tool", content="3", tool_call_id="c1", name="add"),
                assistant("the answer is 3"),
                user("thanks"),
                assistant("you are welcome"),
            ]
        )
        roles = [m.role for m in conversation]
        self.assertNotIn("tool", roles)
        self.assertEqual(roles[-2:], ["user", "assistant"])

    def test_unbounded_conversation_never_trims(self) -> None:
        conversation = Conversation()
        for index in range(50):
            conversation.add(user(str(index)))
        self.assertEqual(len(conversation), 50)

    def test_invalid_max_messages(self) -> None:
        with self.assertRaises(ValueError):
            Conversation(max_messages=0)

    def test_tool_message_requires_call_id(self) -> None:
        with self.assertRaises(ValueError):
            Message(role="tool", content="x")

    def test_invalid_role(self) -> None:
        with self.assertRaises(ValueError):
            Message(role="wizard", content="x")  # type: ignore[arg-type]

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "conversation.json"
            conversation = Conversation(max_messages=10)
            conversation.extend(
                [
                    user("hi"),
                    Message(
                        role="assistant",
                        tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})],
                    ),
                    Message(role="tool", content="3", tool_call_id="c1", name="add"),
                    assistant("3"),
                ]
            )
            conversation.save(path)
            self.assertTrue(path.exists())

            loaded = Conversation.load(path)
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded.max_messages, 10)
            self.assertEqual(loaded.messages[1].tool_calls[0].arguments, {"a": 1, "b": 2})
            self.assertEqual(loaded.messages[2].tool_call_id, "c1")

    def test_saved_json_is_stable_and_versioned(self) -> None:
        conversation = Conversation([user("hi")])
        data = conversation.to_dict()
        self.assertEqual(data["version"], 1)
        self.assertEqual(json.loads(json.dumps(data))["messages"][0]["role"], "user")

    def test_transcript(self) -> None:
        conversation = Conversation([user("hi"), assistant("hello")])
        self.assertEqual(conversation.transcript(), "[user] hi\n[assistant] hello")


if __name__ == "__main__":
    unittest.main()
