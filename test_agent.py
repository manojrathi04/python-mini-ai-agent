"""Tests for the mini agent. Run: python3 -m unittest -v"""

import tempfile
import unittest
from pathlib import Path

from agent import Memory, MiniAgent, tool_calculate
from llm_agent import LLMAgent


class TestMiniAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        memory = Memory(Path(self.tmp.name) / "memory.json")
        self.agent = MiniAgent(memory)

    def tearDown(self):
        self.tmp.cleanup()

    def test_calculate(self):
        self.assertEqual(tool_calculate("15 * 8 + 20"), "15 * 8 + 20 = 140")
        self.assertIn("couldn't calculate", tool_calculate("hello"))

    def test_calculator_rejects_unsafe_maths(self):
        self.assertIn("division by zero", tool_calculate("10 / 0"))
        self.assertIn("couldn't calculate", tool_calculate("10 ** 1000"))

    def test_calculator_rejects_code(self):
        self.assertIn("couldn't calculate", tool_calculate("__import__('os')"))

    def test_calculator_rejects_bool_and_overflow(self):
        # bool is a subclass of int in Python — True must not count as 1.
        self.assertIn("couldn't calculate", tool_calculate("True + 1"))
        # Float overflow to inf is reported, not shown as a real answer.
        self.assertIn("too large", tool_calculate("1e308 * 10"))

    def test_remember_and_recall(self):
        self.agent.respond("remember I want a remote Java internship")
        self.assertIn("remote Java internship", self.agent.respond("show my notes"))

    def test_tasks(self):
        self.agent.respond("add task apply to Codeatrix")
        self.assertIn("apply to Codeatrix", self.agent.respond("show my tasks"))
        self.assertIn("Done", self.agent.respond("done 1"))
        self.assertIn("[x]", self.agent.respond("show my tasks"))

    def test_done_rejects_out_of_range_number(self):
        self.agent.respond("add task practise DSA")
        self.assertIn("task number", self.agent.respond("done 0"))
        self.assertIn("task number", self.agent.respond("done 99"))
        self.assertIn("[ ]", self.agent.respond("show my tasks"))

    def test_delete_task(self):
        self.agent.respond("add task practise DSA")
        self.agent.respond("add task update resume")
        self.assertIn("task number", self.agent.respond("delete task 0"))
        self.assertIn("task number", self.agent.respond("delete task 99"))
        self.assertIn("Deleted task: practise DSA", self.agent.respond("delete task 1"))
        tasks = self.agent.respond("show my tasks")
        self.assertNotIn("practise DSA", tasks)
        self.assertIn("1. [ ] update resume", tasks)

    def test_memory_survives_restart(self):
        self.agent.respond("remember Java is my main language")
        fresh_agent = MiniAgent(Memory(self.agent.memory.path))
        self.assertIn("Java is my main language", fresh_agent.respond("show my notes"))

    def test_count_words(self):
        self.assertEqual(
            self.agent.respond("count words in Java is my main language"),
            "5 words, 24 characters.",
        )
        self.assertIn("What text", self.agent._count_words("  "))

    def test_unknown_request(self):
        self.assertIn("Stage 1", self.agent.respond("write me a poem about cricket"))


class TestLLMAgentLoop(unittest.TestCase):
    """Stage 2 loop, tested with a fake LLM so no API key is needed."""

    def test_llm_calls_tool_then_answers(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = MiniAgent(Memory(Path(tmp.name) / "memory.json"))
        replies = iter([
            {  # 1st: the "LLM" decides to call the calculate tool
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculate",
                                 "arguments": '{"expression": "15 * 8"}'},
                }],
            },
            # 2nd: after seeing the tool result, it answers
            {"role": "assistant", "content": "15 * 8 = 120"},
        ])
        seen_tool_results = []

        def fake_chat(messages, tools):
            for message in messages:
                if message.get("role") == "tool":
                    seen_tool_results.append(message["content"])
            return next(replies)

        agent = LLMAgent(fake_chat, base_agent=base)
        self.assertEqual(agent.respond("What is 15 times 8?"), "15 * 8 = 120")
        self.assertIn("15 * 8 = 120", seen_tool_results)

    def test_llm_can_remember(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = MiniAgent(Memory(Path(tmp.name) / "memory.json"))
        replies = iter([
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "remember",
                                 "arguments": '{"note": "Manoj wants remote work"}'},
                }],
            },
            {"role": "assistant", "content": "Saved that for you."},
        ])
        agent = LLMAgent(lambda m, t: next(replies), base_agent=base)
        agent.respond("Please note that I want remote work")
        self.assertIn("remote work", base.respond("show my notes"))


if __name__ == "__main__":
    unittest.main()
