"""
Mini Agent — Stage 2: a real AI brain.

Same tools and memory as Stage 1 (agent.py), but now an LLM decides
which tool to call. The loop is the heart of every agent:

    user message -> LLM -> (tool call -> run tool -> result back to LLM)*
                 -> final answer

It talks to any OpenAI-compatible API using only the Python standard
library. Defaults point at NVIDIA's hosted models, since Manoj already
has an NVIDIA Developer account:

    1. Get a free API key: https://build.nvidia.com/settings/api-keys
    2. Copy .env.example to .env and paste your key there (never share it,
       never commit it to GitHub).
    3. Run:  python3 llm_agent.py
       Or:   python3 llm_agent.py "Remind me what I saved, and what is 15*8?"

To use a different provider (Gemini, Groq, OpenAI, ...), just change
LLM_BASE_URL, LLM_MODEL and LLM_API_KEY in .env — no code changes.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from agent import MiniAgent

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"
MAX_TOOL_ROUNDS = 5  # guardrail: never loop forever

SYSTEM_PROMPT = (
    "You are Manoj's friendly personal assistant. Use the tools when they "
    "help: calculate for maths, remember/show_notes for his notes, "
    "add_task/show_tasks/done_task/delete_task for his task list, and count_words to "
    "count words/characters in a draft. Answer directly for "
    "general questions. Keep replies short and clear."
)

# Tool schemas shown to the LLM. The descriptions teach it when to call each.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a maths expression, e.g. '15 * 8 + 20'.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "Save a note/fact to long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string"}},
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_notes",
            "description": "Show all notes saved in memory.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Add a task to Manoj's task list.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "show_tasks",
            "description": "Show Manoj's task list with numbers.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done_task",
            "description": "Mark a task as done by its number from show_tasks.",
            "parameters": {
                "type": "object",
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_task",
            "description": "Delete a task by its number from show_tasks.",
            "parameters": {
                "type": "object",
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "count_words",
            "description": "Count words and characters in a piece of text, e.g. a cover-letter draft.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
]


def load_dotenv(path: Path | None = None) -> None:
    """Tiny .env loader: KEY=value lines, existing env vars win."""
    path = path or Path(__file__).with_name(".env")
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMClient:
    """Minimal OpenAI-compatible chat client (standard library only)."""

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL,
                 model: str = DEFAULT_MODEL):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        """Send messages + tool schemas; return the assistant message dict."""
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": 0.3,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"API error {error.code}: {detail}") from error
        return data["choices"][0]["message"]


class LLMAgent:
    """Stage 2 agent: LLM brain + Stage 1 tools/memory + tool loop."""

    def __init__(self, chat_fn: Callable[[list[dict], list[dict]], dict],
                 base_agent: MiniAgent | None = None):
        self.chat_fn = chat_fn
        self.base = base_agent or MiniAgent()
        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Map LLM tool names to the Stage 1 handlers.
        self.handlers = {
            "calculate": lambda a: self.base._calculate(a.get("expression", "")),
            "remember": lambda a: self.base._remember(a.get("note", "")),
            "show_notes": lambda a: self.base._show_notes(),
            "add_task": lambda a: self.base._add_task(a.get("title", "")),
            "show_tasks": lambda a: self.base._show_tasks(),
            "done_task": lambda a: self.base._done_task(str(a.get("number", ""))),
            "delete_task": lambda a: self.base._delete_task(str(a.get("number", ""))),
            "count_words": lambda a: self.base._count_words(a.get("text", "")),
        }

    def respond(self, message: str) -> str:
        self.history.append({"role": "user", "content": message})
        for _ in range(MAX_TOOL_ROUNDS):
            assistant = self.chat_fn(self.history, TOOL_SCHEMAS)
            self.history.append(assistant)
            tool_calls = assistant.get("tool_calls") or []
            if not tool_calls:
                return assistant.get("content") or "(no reply)"
            for call in tool_calls:
                result = self._run_tool(call)
                self.history.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": result,
                })
        return "I hit my tool-call limit for one message. Try asking in smaller steps."

    def _run_tool(self, call: dict) -> str:
        function = call.get("function", {})
        name = function.get("name", "")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            return f"Error: bad arguments for tool {name}"
        handler = self.handlers.get(name)
        if handler is None:
            return f"Error: unknown tool {name}"
        print(f"  [tool] {name}({arguments})")
        return handler(arguments)


def main(argv: list[str]) -> int:
    load_dotenv()
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        print(
            "No API key found yet. To give your agent its AI brain:\n"
            "  1. Get a free key at https://build.nvidia.com/settings/api-keys\n"
            "  2. Copy .env.example to .env and paste the key after NVIDIA_API_KEY=\n"
            "  3. Run this again: python3 llm_agent.py\n"
            "Never share the key or commit .env to GitHub."
        )
        return 1
    client = LLMClient(
        api_key=api_key,
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
    )
    agent = LLMAgent(client.chat)
    if len(argv) > 1:
        print(agent.respond(" ".join(argv[1:])))
        return 0
    print("Mini Agent (Stage 2, AI brain) ready. Type 'quit' to exit.")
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
            try:
                print(f"Agent: {agent.respond(message)}")
            except RuntimeError as error:
                print(f"Agent: {error}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
