"""
Mini Agent — ready-to-use web form.

Run:  python3 app.py
Then open http://127.0.0.1:8765 in your browser (it opens automatically).

No installs needed. If an API key is set in .env, the AI brain
(llm_agent.py) answers; otherwise the Stage 1 agent answers, so it
always works out of the box.
"""

from __future__ import annotations

import json
import os
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent import MiniAgent
from llm_agent import DEFAULT_BASE_URL, DEFAULT_MODEL, LLMAgent, LLMClient, load_dotenv

HOST, PORT = "127.0.0.1", 8765

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mini Agent</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  main { max-width: 720px; margin: 0 auto; padding: 24px 16px 120px; }
  h1 { font-size: 28px; margin: 8px 0 4px; }
  p.sub { color: #94a3b8; margin-top: 0; }
  #chat { display: flex; flex-direction: column; gap: 10px; margin-top: 20px; }
  .msg { padding: 10px 14px; border-radius: 16px; max-width: 85%; white-space: pre-wrap; line-height: 1.45; }
  .you { background: #2563eb; align-self: flex-end; }
  .agent { background: #1e293b; align-self: flex-start; }
  form { position: fixed; left: 0; right: 0; bottom: 0; background: #0f172a; padding: 12px; }
  .row { max-width: 720px; margin: 0 auto; display: flex; gap: 8px; }
  input { flex: 1; padding: 12px 14px; border-radius: 999px; border: 1px solid #334155;
          background: #1e293b; color: #e2e8f0; font-size: 16px; }
  button { padding: 12px 20px; border: 0; border-radius: 999px; background: #2563eb;
           color: white; font-size: 16px; cursor: pointer; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .chip { background: #1e293b; border: 1px solid #334155; color: #cbd5e1;
          padding: 8px 12px; border-radius: 999px; cursor: pointer; font-size: 14px; }
</style>
</head>
<body>
<main>
  <h1>🤖 Mini Agent</h1>
  <p class="sub">Your agent with tools + memory. Try the examples, or type your own.</p>
  <div class="chips">
    <button class="chip">calculate 15 * 8 + 20</button>
    <button class="chip">remember I want a remote Java internship</button>
    <button class="chip">show my notes</button>
    <button class="chip">add task apply to Codeatrix</button>
    <button class="chip">show my tasks</button>
    <button class="chip">help</button>
  </div>
  <div id="chat"></div>
</main>
<form id="form"><div class="row">
  <input id="input" placeholder="Message your agent…" autocomplete="off">
  <button type="submit">Send</button>
</div></form>
<script>
const chat = document.getElementById('chat');
const input = document.getElementById('input');
function add(text, cls) {
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.textContent = text;
  chat.appendChild(div);
  window.scrollTo(0, document.body.scrollHeight);
}
async function send(message) {
  if (!message.trim()) return;
  add(message, 'you');
  input.value = '';
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message})
    });
    const data = await res.json();
    add(data.reply || data.error || 'Something went wrong.', 'agent');
  } catch (e) {
    add('Could not reach the agent. Is app.py still running?', 'agent');
  }
}
document.getElementById('form').addEventListener('submit', e => {
  e.preventDefault();
  send(input.value);
});
document.querySelectorAll('.chip').forEach(chip =>
  chip.addEventListener('click', () => send(chip.textContent)));
add('Hi Manoj! I can calculate, remember notes, and manage your tasks.', 'agent');
</script>
</body>
</html>
"""


def build_agent():
    """AI brain if a key is configured, otherwise the Stage 1 agent."""
    load_dotenv()
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
    if api_key and "paste-your-key" not in api_key:
        client = LLMClient(
            api_key=api_key,
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        )
        return LLMAgent(client.chat), "AI brain"
    return MiniAgent(), "Stage 1 brain (add a key in .env for the AI brain)"


AGENT, MODE = build_agent()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (http.server naming)
        if self.path in {"/", "/index.html"}:
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):  # noqa: N802
        if self.path != "/api/chat":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            message = json.loads(self.rfile.read(length) or b"{}").get("message", "")
            reply = AGENT.respond(str(message))
            payload, status = {"reply": reply}, 200
        except Exception as error:  # keep the UI alive on any agent error
            payload, status = {"error": f"Agent error: {error}"}, 500
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the terminal quiet
        pass


def main() -> int:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print(f"Mini Agent ready ({MODE}) at {url} — press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
