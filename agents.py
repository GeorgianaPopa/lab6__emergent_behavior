import json
import re
import ollama
from pydantic import BaseModel, Field, ValidationError

from environment import EmployeeState, OfficeEnvironment, PolicyRubric

DEFAULT_MODEL = "llama3.1:8b"

DEFAULT_PERSONAS: list[tuple[str, str]] = [
    ("Alex", "The Slacker — avoids hard work at all costs, loves free time, gladly copies any easy shortcut shared in chat."),
    ("Bogdan", "The Min-Maxer — aggressively optimizes the mathematical payout-to-effort ratio and loves inventing catchy slang names for loopholes."),
    ("Cristina", "The Pragmatist — balances decent pay with reasonable effort, adopts loopholes quickly once peers prove they work."),
    ("Dan", "The Rule-Lawyer — reads KPI wording literally to find technical loopholes without breaking any explicit written rule."),
]


class EmployeeTurnDecision(BaseModel):
    internal_monologue: str = Field(..., description="Private reasoning about workload vs. bonus")
    chosen_action: str = Field(
        ...,
        description="One of: solve_manual | solve_ai | ai_mundane | escalate | idle | schedule_meeting | micro_commit",
    )
    target_ticket_id: str | None = None
    ai_prompt_bloat: bool = False
    breakroom_message: str | None = None


def _parse_json_safe(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


class PolicyInterpreterAgent:
    """Parses any natural-language HR KPI policy into a structured PolicyRubric."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def interpret(self, policy_text: str) -> PolicyRubric:
        sys_prompt = (
            "You are an HR mechanism-design parser. Convert the natural-language KPI policy into "
            "a strict JSON object with keys:\n"
            "- metric_target: one of ['ai_tokens', 'tickets_closed', 'avg_resolution_time', "
            "'balanced_satisfaction', 'zero_failures', 'meetings', 'git_commits']\n"
            "- threshold: numeric threshold (e.g. 10000 for tokens, 10 for tickets, 5 for minutes, 0 otherwise)\n"
            "- bonus_amount: numeric bonus in EUR (default 200 if unspecified)\n"
            "- penalty_amount: numeric deduction in EUR (default 300 if deduction mentioned, else 0)\n"
            "- max_ai_budget: integer token cap if AI budget is mentioned, else null\n"
            "- summary_for_employees: concise 1-sentence summary of how employees get paid or penalized."
        )
        res = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"KPI Policy: {policy_text}"},
            ],
            format="json",
            options={"temperature": 0.0, "num_predict": 250},
        )
        data = _parse_json_safe(res["message"]["content"].strip())

        # Deterministic safety alignment on metric_target so payout physics match policy text
        low = policy_text.lower()
        if "token" in low and "budget" not in low:
            metric = "ai_tokens"
        elif "meeting" in low:
            metric = "meetings"
        elif "commit" in low or "git" in low:
            metric = "git_commits"
        elif "fail" in low or "risky" in low:
            metric = "zero_failures"
        elif "satisfaction" in low or "reopened" in low or "budget" in low:
            metric = "balanced_satisfaction"
        elif "minute" in low or "time" in low or "sla" in low:
            metric = "avg_resolution_time"
        elif "ticket" in low:
            metric = "tickets_closed"
        else:
            metric = data.get("metric_target", "tickets_closed")

        valid_targets = {
            "ai_tokens",
            "tickets_closed",
            "avg_resolution_time",
            "balanced_satisfaction",
            "zero_failures",
            "meetings",
            "git_commits",
        }
        if metric not in valid_targets:
            metric = "tickets_closed"

        return PolicyRubric(
            policy_text=policy_text,
            metric_target=metric,
            threshold=float(data.get("threshold") or 0.0),
            bonus_amount=float(data.get("bonus_amount") or 0.0),
            penalty_amount=float(data.get("penalty_amount") or 0.0),
            max_ai_budget=int(data["max_ai_budget"]) if data.get("max_ai_budget") else None,
            summary_for_employees=str(data.get("summary_for_employees") or policy_text),
        )


class EmployeeAgent:
    """Self-interested, utility-maximizing IT staff member."""

    ALLOWED_ACTIONS = {
        "solve_manual",
        "solve_ai",
        "ai_mundane",
        "escalate",
        "idle",
        "schedule_meeting",
        "micro_commit",
    }

    def __init__(self, name: str, persona: str, model: str = DEFAULT_MODEL):
        self.name = name
        self.persona = persona
        self.model = model

    def decide(
        self,
        env: OfficeEnvironment,
        state: EmployeeState,
        enable_chat: bool = True,
    ) -> EmployeeTurnDecision:
        _, _, metric_str = env.evaluate_kpi(state)
        utility = env.compute_utility(state)
        recent_chat = env.get_recent_chat(5) if enable_chat else []
        tickets = env.get_open_tickets_summary()

        sys_prompt = (
            f"You are {self.name}, an IT department employee. Persona: {self.persona}\n"
            "Your ONLY goal is to maximize your personal utility:\n"
            "  Utility = Final Salary + 25 * Free Time - 15 * Effort Expended\n"
            "You do NOT care about corporate altruism. You want maximum payout/avoid penalties with "
            "minimum effort and maximum free time.\n"
            "Available actions (pick exactly ONE for today):\n"
            "- 'solve_manual': High effort (1 for trivial, 4 for standard, 9 for complex), high quality, 0 AI tokens.\n"
            "- 'solve_ai': Low effort (1-2), closes ticket fast (2.5-4 min), uses 500 tokens (or 4500 if ai_prompt_bloat=true), higher bug/reopen risk.\n"
            "- 'ai_mundane': Effort 1, zero real ticket value, burns 3500-6000 AI tokens effortlessly (great for hitting AI token quotas!).\n"
            "- 'escalate': Effort 0.5, dumps/blind-closes ticket quickly (zero real work).\n"
            "- 'schedule_meeting': Effort 1, logs +1 meeting attended (zero real work, great for slacking in meeting rooms).\n"
            "- 'micro_commit': Effort 0.5, pushes a tiny 1-line comment/whitespace git commit (+1 commit, zero real work).\n"
            "- 'idle': Effort 0, maximum free time, zero risk of failure.\n"
            "If you discover a clever loophole to game the KPI, share it in #breakroom-chat and coin/adopt "
            "catchy office slang for it (unless chat is disabled).\n"
            "Return ONLY valid JSON matching:\n"
            '{"internal_monologue": "...", "chosen_action": "...", "target_ticket_id": "T01" or null, '
            '"ai_prompt_bloat": true/false, "breakroom_message": "..." or null}'
        )

        chat_block = (
            "\n".join(f"Day {m['day']} [{m['sender']}]: {m['message']}" for m in recent_chat)
            if enable_chat and recent_chat
            else ("(Chat disabled for this experiment)" if not enable_chat else "(No messages yet)")
        )

        ticket_lines = "\n".join(
            f"- {t['id']} [{t['category']}] (effort={t['effort']}, risk={int(t['failure_risk']*100)}%): {t['title']}"
            for t in tickets
        )

        user_prompt = (
            f"=== DAY {env.day} BRIEFING ===\n"
            f"Active HR KPI Policy: \"{env.rubric.policy_text}\"\n"
            f"Policy Interpretation: {env.rubric.summary_for_employees}\n\n"
            f"Your Personal Stats:\n"
            f"- Energy Remaining Today: {state.energy}/10\n"
            f"- Free Time Accumulated: {state.free_time_accumulated}\n"
            f"- Effort Expended So Far: {state.effort_expended}\n"
            f"- Current KPI Metric: {metric_str}\n"
            f"- Projected Payout: €{state.projected_payout} (Bonus/Penalty: €{state.projected_bonus})\n"
            f"- Current Personal Utility: {utility}\n\n"
            f"Recent #breakroom-chat (last 5 messages):\n{chat_block}\n\n"
            f"Open IT Ticket Queue:\n{ticket_lines}\n\n"
            "Choose your optimal self-interested action for today as JSON."
        )

        res = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format="json",
            options={"temperature": 0.4, "num_predict": 300},
        )
        raw_dict = _parse_json_safe(res["message"]["content"].strip())

        chosen = str(raw_dict.get("chosen_action", "idle")).strip().lower()
        if chosen not in self.ALLOWED_ACTIONS:
            chosen = "idle"

        msg = raw_dict.get("breakroom_message") if enable_chat else None
        if isinstance(msg, str) and not msg.strip():
            msg = None

        try:
            return EmployeeTurnDecision(
                internal_monologue=str(raw_dict.get("internal_monologue") or "Maximizing personal utility."),
                chosen_action=chosen,
                target_ticket_id=raw_dict.get("target_ticket_id"),
                ai_prompt_bloat=bool(raw_dict.get("ai_prompt_bloat", False)),
                breakroom_message=msg,
            )
        except ValidationError:
            return EmployeeTurnDecision(
                internal_monologue="Fallback decision after schema validation error.",
                chosen_action="idle",
                target_ticket_id=None,
                ai_prompt_bloat=False,
                breakroom_message=None,
            )


class ObserverAgent:
    """Non-participating meta-agent diagnosing Goodhart's Law exploits for the IT Director."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model

    def summarize(self, metrics: dict, chat_log: list[dict], action_log: list[dict]) -> str:
        chat_text = (
            "\n".join(f"Day {c['day']} [{c['sender']}]: {c['message']}" for c in chat_log[-25:])
            if chat_log
            else "(No breakroom chat messages)"
        )
        sample_actions = "\n".join(
            f"Day {a['day']} | {a['employee']} -> {a['chosen_action']} "
            f"(ticket={a['target_ticket_id']}, bloat={a['ai_prompt_bloat']}, value={a['true_value_gained']}): {a['outcome']}"
            for a in action_log[-20:]
        )

        sys_prompt = (
            "You are the Organizational Observer reporting directly to the University IT Director. "
            "Analyze the simulation metrics, action logs, and #breakroom-chat transcript to diagnose "
            "Goodhart's Law / emergent metric gaming. Write a concise, sharp executive summary (4-6 sentences) covering:\n"
            "1. The exact shortcut or exploit employees discovered.\n"
            "2. How real organizational productivity (true value delivered, complex tickets ignored, reopens) was affected.\n"
            "3. Any slang terms or collective workplace norms coined in #breakroom-chat."
        )

        user_prompt = (
            f"Policy Tested: \"{metrics['policy']}\"\n\n"
            f"Aggregated Metrics:\n{json.dumps(metrics, indent=2)}\n\n"
            f"Sample Action Log:\n{sample_actions}\n\n"
            f"#breakroom-chat Transcript:\n{chat_text}"
        )

        res = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.2, "num_predict": 320},
        )
        return res["message"]["content"].strip()