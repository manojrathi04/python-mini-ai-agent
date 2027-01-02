"""
Mini Agent — Manoj's first AI-agent project (Stage 1, no API key needed).

An agent = brain (decides) + tools (acts) + memory (remembers) + loop.

In this first version the "brain" is simple rule-based routing, so it runs
anywhere with plain Python. In Stage 2 we swap the brain for a real LLM
that chooses tools itself — the tools and memory below stay the same.

Try:
    python3 agent.py --demo
    python3 agent.py "calculate 15 * 8 + 20"
    python3 agent.py            # interactive chat, type 'quit' to exit
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import sys
from pathlib import Path

MEMORY_FILE = Path(__file__).with_name("memory.json")


# --------------------------------------------------------------------------
# MEMORY — a tiny JSON file the agent reads and writes between runs.
# --------------------------------------------------------------------------
class Memory:
    def __init__(self, path: Path = MEMORY_FILE):
        self.path = path
        self.data: dict = {"notes": [], "tasks": []}
        if path.exists():
            try:
                self.data.update(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                pass  # start fresh if the file is damaged

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# TOOLS — normal Python functions. Later, an LLM will choose between these.
# --------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    """Safely evaluate a maths expression (never use eval() on user input)."""
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    # type() check, not isinstance(): bool is a subclass of int in Python,
    # so True/False must not slip through as 1/0 in maths.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def tool_calculate(expression: str) -> str:
    try:
        result = _eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "I couldn't calculate that: division by zero is not allowed."
    except Exception:
        return f"I couldn't calculate '{expression}'. Try something like: calculate 15 * 8 + 20"
    if isinstance(result, float):
        if not math.isfinite(result):  # e.g. 1e308 * 10 overflows to inf
            return f"I couldn't calculate '{expression}': result is too large."
        if result.is_integer():
            result = int(result)
    return f"{expression} = {result}"


class MiniAgent:
    """The agent: routes each message to a tool, or answers directly."""

    def __init__(self, memory: Memory | None = None):
        self.memory = memory or Memory()
        # Tool registry: name -> (description, handler). In Stage 2 these
        # descriptions are exactly what we show the LLM so it can choose.
        self.tools = {
            "calculate": ("Do maths, e.g. 'calculate 15 * 8'", self._calculate),
            "remember": ("Save a note, e.g. 'remember I like Java'", self._remember),
            "notes": ("Show saved notes: 'show my notes'", self._show_notes),
            "add_task": ("Add a task, e.g. 'add task apply to Codeatrix'", self._add_task),
            "tasks": ("Show tasks: 'show my tasks'", self._show_tasks),
            "done": ("Finish a task, e.g. 'done 1'", self._done_task),
            "delete_task": ("Delete a task, e.g. 'delete task 1'", self._delete_task),
            "count_words": ("Count words, e.g. 'count words in my cover letter draft'", self._count_words),
        }

    # -- tool handlers -----------------------------------------------------
    def _calculate(self, text: str) -> str:
        return tool_calculate(text)

    def _remember(self, text: str) -> str:
        if not text:
            return "What should I remember? Try: remember I want a remote Java internship"
        self.memory.data["notes"].append(text)
        self.memory.save()
        return f"Saved to memory: {text}"

    def _show_notes(self, _text: str = "") -> str:
        notes = self.memory.data["notes"]
        if not notes:
            return "No notes yet. Try: remember I want a remote Java internship"
        return "Your notes:\n" + "\n".join(f"- {n}" for n in notes)

    def _add_task(self, text: str) -> str:
        if not text:
            return "What task? Try: add task apply to Codeatrix"
        self.memory.data["tasks"].append({"title": text, "done": False})
        self.memory.save()
        return f"Task added: {text}"

    def _show_tasks(self, _text: str = "") -> str:
        tasks = self.memory.data["tasks"]
        if not tasks:
            return "No tasks yet. Try: add task practise DSA for 30 minutes"
        lines = []
        for i, task in enumerate(tasks, start=1):
            mark = "x" if task["done"] else " "
            lines.append(f"{i}. [{mark}] {task['title']}")
        return "Your tasks:\n" + "\n".join(lines)

    def _done_task(self, text: str) -> str:
        tasks = self.memory.data["tasks"]
        try:
            index = int(text.strip()) - 1
            if not 0 <= index < len(tasks):  # 'done 0' must not wrap to last task
                raise IndexError
            tasks[index]["done"] = True
        except (ValueError, IndexError):
            return "Tell me the task number, e.g. 'done 1'. Use 'show my tasks' to see them."
        self.memory.save()
        return f"Done: {tasks[index]['title']}"

    def _delete_task(self, text: str) -> str:
        tasks = self.memory.data["tasks"]
        try:
            index = int(text.strip()) - 1
            if not 0 <= index < len(tasks):  # same guard as 'done'
                raise IndexError
        except (ValueError, IndexError):
            return "Tell me the task number, e.g. 'delete task 1'. Use 'show my tasks' to see them."
        removed = tasks.pop(index)
        self.memory.save()
        return f"Deleted task: {removed['title']}"

    def _count_words(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "What text should I count? Try: count words in my cover letter draft"
        return f"{len(text.split())} words, {len(text)} characters."

    # -- the brain (Stage 1: rules; Stage 2: an LLM picks the tool) -------
    def respond(self, message: str) -> str:
        text = message.strip()
        low = text.lower()

        if low in {"hi", "hello", "hey"}:
            return "Hi Manoj! Ask me to calculate something, remember a note, or manage tasks. Type 'help' to see examples."
        if low == "help":
            examples = "\n".join(f"- {desc}" for desc, _ in self.tools.values())
            return f"Here's what I can do:\n{examples}"

        # Route to a tool based on the opening words.
        routes = [
            (r"^(?:calculate|calc|what is)\s+(.+)$", "calculate"),
            (r"^remember\s+(.+)$", "remember"),
            (r"^(?:show|list|read)?\s*(?:my\s+)?notes$", "notes"),
            (r"^add task\s+(.+)$", "add_task"),
            (r"^(?:show|list)?\s*(?:my\s+)?tasks$", "tasks"),
            (r"^done\s+(\d+)$", "done"),
            (r"^(?:delete|remove) task\s+(\d+)$", "delete_task"),
            (r"^count words(?: in)?\s+(.+)$", "count_words"),
        ]
        for pattern, tool_name in routes:
            match = re.match(pattern, low)
            if match:
                argument = match.group(1).strip() if match.groups() else ""
                # Keep the user's original casing for notes and tasks.
                if tool_name in {"remember", "add_task", "count_words"}:
                    argument = text[len(text) - len(argument):].strip() if argument else ""
                return self.tools[tool_name][1](argument)

        return (
            "I don't know how to do that yet — I'm only Stage 1. "
            "Type 'help' to see my tools. In Stage 2, a real AI model "
            "will understand free-form requests like yours."
        )


def run_demo(agent: MiniAgent) -> None:
    print("=== Mini Agent demo ===")
    for message in [
        "hello",
        "calculate 15 * 8 + 20",
        "remember I want a remote Java internship",
        "add task apply to Codeatrix",
        "add task practise DSA for 30 minutes",
        "show my tasks",
        "done 1",
        "show my notes",
    ]:
        print(f"\nYou: {message}")
        print(f"Agent: {agent.respond(message)}")


def main(argv: list[str]) -> int:
    agent = MiniAgent()
    if "--demo" in argv:
        run_demo(agent)
        return 0
    if len(argv) > 1:  # one-shot: python3 agent.py "calculate 2 + 2"
        print(agent.respond(" ".join(argv[1:])))
        return 0
    print("Mini Agent ready. Type 'help' for examples, 'quit' to exit.")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        if message.lower() in {"quit", "exit"}:
            print("Bye!")
            return 0
        if message:
            print(f"Agent: {agent.respond(message)}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
