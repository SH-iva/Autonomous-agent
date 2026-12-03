"""The agent loop as a LangGraph state machine:

    perceive -> (plan?) -> act -> reflect -> perceive ... -> finish
"""
import json
import re
from datetime import datetime
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph

from .config import Settings
from .llm import FatalLLMError, LLMError
from .memory import Memory
from .prompts import ACTOR_SYSTEM, FINISH_SYSTEM, PLANNER_SYSTEM, REFLECTOR_SYSTEM
from .tools import Toolbox, clip

MAX_NOTES = 40


class AgentState(TypedDict):
    goal: str
    perception: str
    plan: list  # [{"id": int, "step": str, "status": "pending|done|failed"}]
    history: list  # [{"n", "thought", "tool", "args", "observation", "reflection"}]
    notes: list  # scratchpad of verified facts extracted by the reflector
    status: str  # running | done | failed | budget
    iteration: int  # real actions taken (model errors do not count)
    replan: bool
    final_report: str


def fmt_plan(plan: list) -> str:
    if not plan:
        return "(no plan yet)"
    return "\n".join(f"{p['id']}. [{p['status']}] {p['step']}" for p in plan)


def fmt_notes(notes: list) -> str:
    return "\n".join(f"- {n}" for n in notes) if notes else "(none yet)"


def fmt_history(history: list, last: int = 3, latest_chars: int = 2500, older_chars: int = 300) -> str:
    if not history:
        return "(no steps taken yet)"
    rows = []
    shown = history[-last:]
    for i, h in enumerate(shown):
        is_latest = i == len(shown) - 1
        obs = clip(h["observation"], latest_chars if is_latest else older_chars)
        rows.append(
            f"Step {h['n']}: action={h['tool']} args={clip(json.dumps(h['args'], default=str), 300)}\n"
            f"  thought: {h['thought']}\n  observation: {obs}\n  reflection: {h.get('reflection', '')}"
        )
    return "\n".join(rows)


def split_lesson(text: str) -> tuple[str, str]:
    """Split '<report> ... LESSON: <lesson>' (tolerates **LESSON:** and trailing '---')."""
    matches = list(re.finditer(r"\*{0,2}\s*LESSON\s*:\s*\*{0,2}", text, flags=re.IGNORECASE))
    if not matches:
        return text.strip(), ""
    last = matches[-1]
    report = text[: last.start()].rstrip()
    report = re.sub(r"(\n\s*(-{3,}|\*+)\s*)+$", "", report).rstrip()
    return report, text[last.end():].strip().strip("*").strip()


def _sig(entry: dict) -> str:
    return f"{entry['tool']}|{json.dumps(entry['args'], sort_keys=True, default=str)}"


class Agent:
    def __init__(self, llm, tools: Toolbox, memory: Memory, settings: Settings, on_event: Callable[[str], None] = print):
        self.llm, self.tools, self.memory, self.settings = llm, tools, memory, settings
        self.on_event = on_event
        self.trace_path = tools.root / ".agent" / "trace.jsonl"
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.app = self._build()

    # ---- observability --------------------------------------------------
    def _emit(self, kind: str, message: str, **data) -> None:
        self.on_event(f"[{kind}] {message}")
        record = {"ts": datetime.now().isoformat(timespec="seconds"), "kind": kind, "message": message, **data}
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    # ---- graph ----------------------------------------------------------
    def _build(self):
        g = StateGraph(AgentState)
        for name in ("perceive", "plan", "act", "reflect", "finish"):
            g.add_node(name, getattr(self, f"{name}_node"))
        g.set_entry_point("perceive")
        g.add_conditional_edges("perceive", self._after_perceive, {"plan": "plan", "act": "act"})
        g.add_edge("plan", "act")
        g.add_edge("act", "reflect")
        g.add_conditional_edges("reflect", self._after_reflect, {"perceive": "perceive", "finish": "finish"})
        g.add_edge("finish", END)
        return g.compile()

    def run(self, goal: str) -> AgentState:
        state: AgentState = {
            "goal": goal, "perception": "", "plan": [], "history": [], "notes": [],
            "status": "running", "iteration": 0, "replan": False, "final_report": "",
        }
        self._emit("goal", goal)
        limit = self.settings.max_steps * 8 + 30
        return self.app.invoke(state, config={"recursion_limit": limit})

    # ---- nodes ----------------------------------------------------------
    def perceive_node(self, state: AgentState) -> dict:
        parts = [
            f"Time: {datetime.now().isoformat(timespec='seconds')}",
            f"Actions used: {state['iteration']} of {self.settings.max_steps}",
            "Workspace files:\n" + self.tools.tree(),
        ]
        lessons = self.memory.recent()
        if lessons:
            parts.append("Long-term memory (lessons from earlier runs):\n" + "\n".join(f"- {x}" for x in lessons))
        return {"perception": "\n\n".join(parts)}

    def _after_perceive(self, state: AgentState) -> str:
        return "plan" if (not state["plan"] or state["replan"]) else "act"

    def plan_node(self, state: AgentState) -> dict:
        user = (
            f"GOAL:\n{state['goal']}\n\nKNOWN FACTS:\n{fmt_notes(state['notes'])}\n\n"
            f"ENVIRONMENT:\n{state['perception']}\n\nCURRENT PLAN:\n{fmt_plan(state['plan'])}\n\n"
            f"HISTORY:\n{fmt_history(state['history'], 3)}"
        )
        try:
            data = self.llm.json(PLANNER_SYSTEM, user)
            raw = data.get("plan") or []
            plan = [
                {"id": i, "step": str(item.get("step", "")).strip(),
                 "status": item.get("status") if item.get("status") in ("pending", "done") else "pending"}
                for i, item in enumerate(raw, 1) if isinstance(item, dict) and item.get("step")
            ]
            reasoning = data.get("reasoning", "")
        except LLMError as exc:
            plan, reasoning = state["plan"], f"planning failed ({exc}); keeping previous plan"
        if not plan:
            plan = [{"id": 1, "step": f"Work directly towards: {state['goal']}", "status": "pending"}]
        self._emit("plan", reasoning, plan=plan)
        return {"plan": plan, "replan": False}

    def act_node(self, state: AgentState) -> dict:
        n = len(state["history"]) + 1
        user = (
            f"GOAL:\n{state['goal']}\n\nPLAN:\n{fmt_plan(state['plan'])}\n\n"
            f"KNOWN FACTS:\n{fmt_notes(state['notes'])}\n\n"
            f"ENVIRONMENT:\n{state['perception']}\n\nRECENT STEPS:\n{fmt_history(state['history'])}\n\n"
            f"This is action {state['iteration'] + 1} of at most {self.settings.max_steps}. Choose the next action."
        )
        failed = False
        try:
            data = self.llm.json(ACTOR_SYSTEM.replace("{{TOOLS}}", self.tools.describe()), user)
            thought = str(data.get("thought", ""))
            tool = str(data.get("action") or data.get("tool") or "")
            args = data.get("args") or {}
        except LLMError as exc:
            failed = True
            thought, tool, args = "(model produced no valid action)", "(none)", {}
            observation = f"ERROR: {exc}"
        else:
            if tool == "finish":
                observation = "Agent proposes completion: " + str(args.get("summary", "") if isinstance(args, dict) else args)
            else:
                observation = self.tools.call(tool, args)
        self._emit("act", f"step {n}: {tool} - {thought}", args=args)
        self._emit("observe", clip(observation, 400), observation=observation)
        if failed:
            streak = 1
            for h in reversed(state["history"]):
                if h["tool"] != "(none)":
                    break
                streak += 1
            if streak >= 3:
                raise FatalLLMError(f"the model failed to produce a valid action {streak} times in a row. Last error: {observation}")
        entry = {"n": n, "thought": thought, "tool": tool, "args": args, "observation": observation, "reflection": ""}
        # Model errors do not consume the action budget.
        return {"history": state["history"] + [entry], "iteration": state["iteration"] + (0 if failed else 1)}

    def reflect_node(self, state: AgentState) -> dict:
        last = state["history"][-1]
        if last["tool"] == "(none)":  # nothing to evaluate; skip the LLM call
            history = [dict(h) for h in state["history"]]
            history[-1]["reflection"] = "no action was taken (model error) -> retry"
            return {"history": history, "status": "running", "replan": False}

        user = (
            f"GOAL:\n{state['goal']}\n\nPLAN:\n{fmt_plan(state['plan'])}\n\n"
            f"KNOWN FACTS:\n{fmt_notes(state['notes'])}\n\n"
            f"ENVIRONMENT (before this step):\n{state['perception']}\n\n"
            f"HISTORY:\n{fmt_history(state['history'], 2, latest_chars=3500)}\n\nEvaluate the latest step (Step {last['n']})."
        )
        try:
            data = self.llm.json(REFLECTOR_SYSTEM, user)
        except LLMError as exc:
            data = {"assessment": f"reflection unavailable: {exc}", "decision": "continue", "plan_updates": []}

        decision = data.get("decision") if data.get("decision") in ("continue", "replan", "done", "failed") else "continue"
        # Loop guard: the same action three times in a row means the approach is stuck.
        recent = [_sig(h) for h in state["history"][-3:]]
        if len(recent) == 3 and len(set(recent)) == 1 and decision == "continue":
            decision = "replan"
            data["assessment"] = str(data.get("assessment", "")) + " (identical action repeated 3x; forcing a new plan)"

        plan = [dict(p) for p in state["plan"]]
        for upd in data.get("plan_updates") or []:
            if isinstance(upd, dict):
                for p in plan:
                    if p["id"] == upd.get("id") and upd.get("status") in ("pending", "done", "failed"):
                        p["status"] = upd["status"]

        notes = list(state["notes"])
        facts = data.get("facts") or []
        for fact in [facts] if isinstance(facts, str) else facts:
            fact = str(fact).strip()[:300]
            if fact and fact not in notes:
                notes.append(fact)
        notes = notes[-MAX_NOTES:]

        history = [dict(h) for h in state["history"]]
        history[-1]["reflection"] = f"{data.get('assessment', '')} -> {decision}"
        status = "running"
        if decision == "done":
            status = "done"
        elif decision == "failed":
            status = "failed"
        elif state["iteration"] >= self.settings.max_steps:
            status = "budget"
        self._emit("reflect", f"{decision}: {data.get('assessment', '')}", reason=data.get("reason", ""), facts=facts)
        return {"plan": plan, "history": history, "notes": notes, "status": status, "replan": decision == "replan"}

    def _after_reflect(self, state: AgentState) -> str:
        return "finish" if state["status"] != "running" else "perceive"

    def finish_node(self, state: AgentState) -> dict:
        outcome = {"done": "goal reached", "failed": "agent judged the goal unreachable",
                   "budget": "step budget exhausted before completion"}.get(state["status"], state["status"])
        user = (
            f"GOAL:\n{state['goal']}\n\nRUN STATUS: {outcome}\n\nFINAL PLAN:\n{fmt_plan(state['plan'])}\n\n"
            f"KNOWN FACTS:\n{fmt_notes(state['notes'])}\n\n"
            f"HISTORY (latest steps):\n{fmt_history(state['history'], 10, latest_chars=800)}\n\n"
            f"Workspace files:\n{self.tools.tree()}"
        )
        try:
            text = self.llm.text(FINISH_SYSTEM, user, temperature=0.3)
        except (LLMError, FatalLLMError) as exc:
            # Never lose the run: fall back to a report assembled without the LLM.
            text = (
                f"## Outcome\n{outcome}\n\n(Automatic report unavailable: {str(exc)[:200]})\n\n"
                f"## Facts gathered\n{fmt_notes(state['notes'])}\n\n## Files\n{self.tools.tree()}"
            )
        report, lesson = split_lesson(text)
        (self.tools.root / "REPORT.md").write_text(report + "\n", encoding="utf-8")
        if lesson.strip():
            self.memory.add(lesson.strip())
        self._emit("finish", f"{outcome}; report saved to REPORT.md")
        return {"final_report": report}
