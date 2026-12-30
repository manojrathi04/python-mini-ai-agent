# Mini Agent (Python)

Manoj's first AI-agent project, built step by step with Don.

An agent is: **brain** (decides) + **tools** (acts) + **memory** (remembers) + **loop**.

## Ready-to-use web form

```bash
python3 app.py
```

That opens a chat page in your browser at http://127.0.0.1:8765 with
example buttons. It works immediately with the Stage 1 brain, and
automatically upgrades to the AI brain if a key is set in `.env`.
No installs needed.

## Stage 1 — tools + memory (done)

No API key or installs needed, just Python 3.

```bash
python3 agent.py --demo                  # see it work
python3 agent.py "calculate 15 * 8 + 20" # one command
python3 agent.py                         # chat with it, 'quit' to exit
python3 -m unittest -v                   # run the tests
```

Things it can do:

- `calculate 15 * 8 + 20` — safe maths tool (no `eval()`; division by zero and huge powers are rejected)
- `remember I want a remote Java internship` — saves to `memory.json`
- `show my notes` — reads memory back, even after restarting
- `add task apply to Codeatrix`, `show my tasks`, `done 1`, `delete task 1`
- `count words in my cover letter draft` — word/character count for drafts

How it works: `MiniAgent.respond()` is the "brain" — for now it routes
messages to tools with simple patterns. Each tool is a normal Python
function registered in `self.tools` with a description.

## Stage 2 — real AI brain (done, needs your free API key)

`llm_agent.py` swaps the rule-based routing for an LLM. The model reads the
tool descriptions, decides which tool to call (or answers directly), and
your code runs the tool and feeds the result back — that loop is what
makes it an agent. The tools and memory from Stage 1 stay exactly the same.

It uses NVIDIA's hosted models by default (OpenAI-compatible API), since
Manoj already has an NVIDIA Developer account. No installs needed — it
uses only the Python standard library.

```bash
# 1. Get a free key: https://build.nvidia.com/settings/api-keys
# 2. Copy .env.example to .env and paste your key after NVIDIA_API_KEY=
# 3. Run it:
python3 llm_agent.py
python3 llm_agent.py "What did I save in my notes, and what is 15 * 8?"
```

Now you can ask in your own words, e.g. "remind me what I'm working on",
"add applying to Evolvra to my list", or "how much is 20% of 45000?" — the
model picks the right tool itself. Watch for `[tool]` lines showing its
decisions.

Safety rules: never share your API key, never commit `.env` to GitHub
(it's already in `.gitignore`), and the agent stops after 5 tool rounds
per message so it can't loop forever.

Other providers work too: set `LLM_BASE_URL`, `LLM_MODEL` and
`LLM_API_KEY` in `.env` (Gemini, Groq, OpenAI, ...). No code changes.

## Stage 3 — internship assistant

Add tools like `search_internships()` and `draft_cover_letter()`, plus a
simple web page so anyone can use it. Then rebuild in Java with Spring Boot
+ LangChain4j for the Java internship applications.
