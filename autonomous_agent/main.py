import argparse
import sys
from pathlib import Path

from .config import load_settings
from .graph import Agent
from .llm import LLM, FatalLLMError, LLMError
from .memory import Memory
from .tools import Toolbox


def build_agent(settings, llm=None, on_event=print) -> Agent:
    root = Path(settings.workspace)
    memory = Memory(root / ".agent" / "memory.json")
    tools = Toolbox(root, settings, memory)
    return Agent(llm or LLM(settings), tools, memory, settings, on_event=on_event)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="autonomous_agent", description="Run an autonomous LLM agent on a goal.")
    parser.add_argument("goal", nargs="?", help="Goal in natural language (or use --goal-file)")
    parser.add_argument("--goal-file", help="Read the goal from a text file")
    parser.add_argument("--workspace", help="Sandbox directory the agent works in (default: ./workspace)")
    parser.add_argument("--max-steps", type=int, help="Maximum number of act steps")
    parser.add_argument("--model", help="Override LLM_MODEL")
    parser.add_argument("--list-models", action="store_true", help="List models available to your API key and exit")
    args = parser.parse_args(argv)

    if args.list_models:
        settings = load_settings()
        if args.model:
            settings.model = args.model
        try:
            models = LLM(settings).available_models()
        except LLMError as exc:
            print(f"Setup error: {exc}", file=sys.stderr)
            return 2
        print("\n".join(models) or "could not list models (check key / base URL)")
        return 0

    goal = args.goal or (Path(args.goal_file).read_text(encoding="utf-8") if args.goal_file else "")
    if not goal.strip():
        parser.error("provide a goal or --goal-file")

    settings = load_settings()
    if args.workspace:
        settings.workspace = args.workspace
    if args.max_steps:
        settings.max_steps = args.max_steps
    if args.model:
        settings.model = args.model

    try:
        llm = LLM(settings)
        llm.check_model()
        agent = build_agent(settings, llm=llm)
        final = agent.run(goal.strip())
    except (LLMError, FatalLLMError) as exc:
        print(f"\nStopped: {exc}", file=sys.stderr)
        print(f"Anything produced so far is in {Path(settings.workspace).resolve()}", file=sys.stderr)
        return 2
    print("\n" + "=" * 60 + f"\nSTATUS: {final['status']}  (steps used: {final['iteration']})\n" + "=" * 60)
    print(final["final_report"])
    print(f"\nWorkspace: {Path(settings.workspace).resolve()}  |  Trace: .agent/trace.jsonl")
    return 0 if final["status"] == "done" else 1
