# Autonomous Goal-Driven Agent

An LLM-powered agent that takes a goal in plain English and pursues it **without human help**:
it perceives its environment, plans, chooses tools, acts, checks its own results, recovers from
failures by re-planning, and writes an honest final report. No scripted answers, no rule tables:
every decision (what to do next, whether a step worked, when the goal is truly done) comes from
the LLM's reasoning at run time.

## How it works

```
            +-----------+     no plan / replan     +--------+
 goal ----> | PERCEIVE  | -----------------------> |  PLAN  |
            | (env      |                          | (LLM)  |
            | snapshot) |                          +---+----+
            +-----^-----+                              |
                  |            +---------+             v
                  |            | REFLECT |<------+  +--------+
                  +------------+  (LLM)  |       +--|  ACT   |
              continue/replan  +----+----+  result  | (LLM + |
                                    |               | tools) |
                       done / failed / budget       +--------+
                                    v
                              +-----------+
                              |  FINISH   |  -> REPORT.md + lesson saved to memory
                              +-----------+
```

| Stage | What it does |
|-------|--------------|
| **Perceive** | Builds a snapshot of the world: workspace file tree, time, steps used, result of the last action, lessons from earlier runs (long-term memory). Re-run every loop, so the agent sees what its own actions changed. |
| **Plan** | LLM turns the goal into 3-8 verifiable steps. Called again with the full history when the agent is stuck. |
| **Act** | LLM picks exactly one tool call (or `finish`) with a short thought. |
| **Reflect** | A separate LLM call critiques the step against the goal using evidence only, updates plan statuses, **extracts verified facts into a scratchpad** (so nothing is lost when old observations are trimmed), and decides `continue`, `replan`, `done` or `failed`. This is what stops the agent from just claiming success. |
| **Finish** | LLM writes an honest `REPORT.md` and one reusable lesson, which is stored in persistent memory for future runs. |

Built with **LangGraph** (state machine) and any **OpenAI-compatible LLM API** (Groq by default).

### Tools the agent can use
`list_dir`, `read_file`, `write_file` (sandboxed to the workspace), `web_search` (Tavily, or DuckDuckGo fallback
with no key), `fetch_url`, `run_python` (subprocess with timeout), `remember` (long-term memory), `finish`.

### Safety / autonomy guard rails
- File tools cannot leave the workspace directory (path traversal is rejected).
- `fetch_url` refuses localhost/private network addresses.
- `run_python` has a timeout and runs with a stripped environment, so generated code never sees your API keys.
  It is **not** a hardened container; run the agent in a VM/container if you give it untrusted goals.
- Hard step budget (`--max-steps`), plus a loop guard that forces a re-plan if the same action repeats 3 times.
- Tool errors never crash the loop; they are returned to the LLM as observations so it can adapt.
- Full audit trail in `workspace/.agent/trace.jsonl`.

## Installation

Requires **Python 3.10+** and an LLM API key (free Groq key: https://console.groq.com/keys).

```bash
git clone <your-repo-url> autonomous-agent      # or unzip the ZIP
cd autonomous-agent

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # Windows: copy .env.example .env
# edit .env and set LLM_API_KEY (optionally TAVILY_API_KEY for better search)
```

### Using another provider
Any OpenAI-compatible endpoint works; change two lines in `.env`:
```
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```
If you get a "model decommissioned / not found" error, your `LLM_MODEL` is outdated: run
`python -m autonomous_agent --list-models` to see what your key can use.

(Ollama: `LLM_BASE_URL=http://localhost:11434/v1`, any non-empty `LLM_API_KEY`.)

## Usage

```bash
python -m autonomous_agent "Research the 3 most popular open-source vector databases and write a comparison table to comparison.md"
```

Options: `--workspace DIR` (default `./workspace`), `--max-steps N` (default 15), `--model NAME`, `--goal-file FILE`.

The console streams each `[plan]`, `[act]`, `[observe]`, `[reflect]` event. When the run ends you get:
- `workspace/REPORT.md`: the agent's final report
- any files the agent produced (all inside `workspace/`)
- `workspace/.agent/trace.jsonl`: complete step-by-step trace
- `workspace/.agent/memory.json`: lessons carried into future runs

More ready-to-run goals are in [`examples/goals.md`](examples/goals.md).

## Tests

```bash
pytest -q
```
The tests drive the real LangGraph loop and real tools with a scripted fake LLM (happy path, re-plan after a
tool error, budget exhaustion, sandbox escape attempts). They need no API key or network.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `model ... decommissioned / not found` | Providers retire models. Run `python -m autonomous_agent --list-models` and set `LLM_MODEL` in `.env`. |
| `Daily quota exhausted` (Groq free tier: tokens per day) | Wait for the reset time in the message, or run with another model (`--model`). Quotas are tracked per model; see console.groq.com/settings/limits. |
| `blocked: <host> resolves to ... (non-public)` | Your DNS/VPN returns a local address for that site. The agent simply tries another source; fix your DNS if it happens a lot. |
| `ModuleNotFoundError: autonomous_agent` when testing | Run `python -m pytest -q` from the project root. |
| `model failed to produce a valid action 3 times` | Re-run; if it persists try `LLM_REASONING_EFFORT=medium` or another model. |

## Project structure

```
autonomous_agent/
  main.py      CLI entry point
  graph.py     LangGraph state machine: perceive, plan, act, reflect, finish
  prompts.py   System prompts for the planning / acting / reflection / reporting roles
  tools.py     Sandboxed tool implementations
  llm.py       OpenAI-compatible client with JSON-output handling and retries
  memory.py    Persistent long-term memory
  config.py    Settings from environment
tests/         Offline tests
examples/      Example goals
```

## Limitations
- Quality depends on the model; small models may need more steps. Groq's free tier is rate limited, and the client retries automatically.
- DuckDuckGo fallback search is best effort; set `TAVILY_API_KEY` for reliable results.
- Single agent, one tool call per step; no parallel tool use or human-in-the-loop approvals.
