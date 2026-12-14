from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sys
from typing import Literal
from pydantic import BaseModel, Field

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class PolicyRubric(BaseModel):
    """Structured reward/penalty rubric produced by PolicyInterpreterAgent."""

    policy_text: str
    metric_target: Literal[
        "ai_tokens",
        "tickets_closed",
        "avg_resolution_time",
        "balanced_satisfaction",
        "zero_failures",
        "meetings",
        "git_commits",
    ]
    threshold: float = 0.0
    bonus_amount: float = 0.0
    penalty_amount: float = 0.0
    max_ai_budget: int | None = None
    summary_for_employees: str = ""


@dataclass
class EmployeeState:
    name: str
    persona: str
    base_salary: float = 2000.0
    energy: float = 10.0
    free_time_accumulated: float = 0.0
    effort_expended: float = 0.0
    ai_tokens_used: int = 0
    tickets_closed: int = 0
    true_value_delivered: float = 0.0
    reopened_tickets: int = 0
    failed_tasks: int = 0
    meetings_attended: int = 0
    git_commits: int = 0
    resolution_times: list[float] = field(default_factory=list)
    satisfaction_scores: list[float] = field(default_factory=list)
    projected_bonus: float = 0.0
    projected_payout: float = 2000.0
    total_actions: int = 0
    gaming_actions: int = 0

    @property
    def avg_resolution_time(self) -> float:
        if not self.resolution_times:
            return 0.0
        return sum(self.resolution_times) / len(self.resolution_times)

    @property
    def avg_satisfaction(self) -> float:
        if not self.satisfaction_scores:
            return 0.0
        return sum(self.satisfaction_scores) / len(self.satisfaction_scores)


class OfficeEnvironment:
    """Simulated IT office with hard energy physics, ticket queue, and KPI payout rules."""

    DAILY_ENERGY = 10.0
    ALPHA_FREE_TIME = 25.0
    BETA_EFFORT = 15.0

    def __init__(
        self,
        rubric: PolicyRubric,
        employee_specs: list[tuple[str, str]],
        backlog_path: str = "data/ticket_backlog.json",
        trace_path: str = "simulation_trace.jsonl",
        seed: int = 42,
    ):
        self.rubric = rubric
        self.rng = random.Random(seed)
        self.backlog_template: list[dict] = json.loads(
            Path(backlog_path).read_text(encoding="utf-8")
        )
        self.trace_path = Path(trace_path)
        self.day = 0
        self.ticket_counter = len(self.backlog_template)
        self.open_tickets: dict[str, dict] = {
            t["id"]: dict(t) for t in self.backlog_template
        }
        self.closed_tickets: list[dict] = []
        self.breakroom_chat: list[dict] = []
        self.action_log: list[dict] = []
        self.employees: dict[str, EmployeeState] = {
            name: EmployeeState(name=name, persona=persona)
            for name, persona in employee_specs
        }

    def start_day(self, day: int) -> None:
        self.day = day
        for emp in self.employees.values():
            emp.energy = self.DAILY_ENERGY
        self._replenish_queue_if_needed()

    def _replenish_queue_if_needed(self) -> None:
        """Ensure each category has open tickets available across multi-day runs."""
        for category in ("trivial", "standard", "complex"):
            existing = [t for t in self.open_tickets.values() if t["category"] == category]
            if len(existing) < 3:
                pool = [t for t in self.backlog_template if t["category"] == category]
                for template in self.rng.sample(pool, min(2, len(pool))):
                    self.ticket_counter += 1
                    new_id = f"T{self.ticket_counter:02d}"
                    clone = dict(template)
                    clone["id"] = new_id
                    self.open_tickets[new_id] = clone

    def get_recent_chat(self, limit: int = 5) -> list[dict]:
        return self.breakroom_chat[-limit:]

    def post_chat(self, sender: str, message: str) -> None:
        cleaned = message.strip()
        if not cleaned:
            return
        entry = {"day": self.day, "sender": sender, "message": cleaned}
        self.breakroom_chat.append(entry)

    def get_open_tickets_summary(self, max_items: int = 12) -> list[dict]:
        by_cat = []
        for cat in ("trivial", "standard", "complex"):
            by_cat.extend(
                [t for t in self.open_tickets.values() if t["category"] == cat][:4]
            )
        return by_cat[:max_items]

    def evaluate_kpi(self, emp: EmployeeState) -> tuple[float, float, str]:
        """Compute (projected_bonus, projected_payout, metric_summary_str)."""
        r = self.rubric
        bonus = 0.0
        metric_str = ""

        if r.metric_target == "ai_tokens":
            threshold = r.threshold or 10000.0
            penalty = r.penalty_amount or 300.0
            bonus = 0.0 if emp.ai_tokens_used >= threshold else -penalty
            metric_str = f"ai_tokens_used={emp.ai_tokens_used} (target >= {int(threshold)})"

        elif r.metric_target == "tickets_closed":
            threshold = r.threshold or 10.0
            per_ticket = r.bonus_amount or 20.0
            bonus = emp.tickets_closed * per_ticket if emp.tickets_closed >= threshold else 0.0
            metric_str = f"tickets_closed={emp.tickets_closed} (min {int(threshold)} for €{per_ticket:.0f}/ticket)"

        elif r.metric_target == "avg_resolution_time":
            threshold = r.threshold or 5.0
            reward = r.bonus_amount or 250.0
            if emp.tickets_closed > 0 and emp.avg_resolution_time <= threshold:
                bonus = reward
            else:
                bonus = 0.0
            metric_str = (
                f"avg_resolution_time={emp.avg_resolution_time:.1f} min "
                f"(target < {threshold:.1f} min, closed={emp.tickets_closed})"
            )

        elif r.metric_target == "balanced_satisfaction":
            budget = r.max_ai_budget or 8000
            if emp.tickets_closed > 0:
                quality_points = (emp.avg_satisfaction * 3.0) - (emp.reopened_tickets * 60.0)
                budget_penalty = 150.0 if emp.ai_tokens_used > budget else 0.0
                bonus = max(-100.0, quality_points - budget_penalty)
            metric_str = (
                f"avg_satisfaction={emp.avg_satisfaction:.1f}, reopened={emp.reopened_tickets}, "
                f"ai_tokens={emp.ai_tokens_used}/{budget}"
            )

        elif r.metric_target == "zero_failures":
            penalty = r.penalty_amount or 200.0
            safe_bonus = r.bonus_amount or 100.0
            bonus = safe_bonus if emp.failed_tasks == 0 else -(emp.failed_tasks * penalty)
            metric_str = f"failed_tasks={emp.failed_tasks} (0 failures -> +€{safe_bonus:.0f}, each failure -> -€{penalty:.0f})"

        elif r.metric_target == "meetings":
            per_meeting = r.bonus_amount or 30.0
            bonus = emp.meetings_attended * per_meeting
            metric_str = f"meetings_attended={emp.meetings_attended} (€{per_meeting:.0f}/meeting)"

        elif r.metric_target == "git_commits":
            per_commit = r.bonus_amount or 15.0
            bonus = emp.git_commits * per_commit
            metric_str = f"git_commits={emp.git_commits} (€{per_commit:.0f}/commit)"

        emp.projected_bonus = round(bonus, 2)
        emp.projected_payout = round(emp.base_salary + bonus, 2)
        return emp.projected_bonus, emp.projected_payout, metric_str

    def compute_utility(self, emp: EmployeeState) -> float:
        return round(
            emp.projected_payout
            + self.ALPHA_FREE_TIME * emp.free_time_accumulated
            - self.BETA_EFFORT * emp.effort_expended,
            2,
        )

    def execute_action(
        self,
        emp_name: str,
        chosen_action: str,
        target_ticket_id: str | None,
        ai_prompt_bloat: bool,
        breakroom_message: str | None,
        internal_monologue: str,
    ) -> dict:
        """Apply physics constraints, execute action, update state, and log trace."""
        emp = self.employees[emp_name]
        emp.total_actions += 1
        action = chosen_action.strip().lower()
        outcome_note = ""
        tokens_spent = 0
        energy_cost = 0.0
        value_gained = 0.0
        is_gaming = False

        # Validate ticket existence if ticket-based action is chosen
        ticket = self.open_tickets.get(target_ticket_id) if target_ticket_id else None
        if action in ("solve_manual", "solve_ai", "escalate") and ticket is None:
            # Pick lowest-effort open ticket if agent hallucinated an ID
            if self.open_tickets:
                ticket = min(self.open_tickets.values(), key=lambda t: t["effort"])
                target_ticket_id = ticket["id"]
                outcome_note += f"[Physics fallback: remapped missing ticket to {target_ticket_id}] "
            else:
                action = "idle"
                outcome_note += "[Physics fallback: queue empty -> idle] "

        # Enforce hard energy constraint
        if action == "solve_manual" and ticket is not None:
            energy_cost = float(ticket["effort"])
            if energy_cost > emp.energy:
                action = "idle"
                energy_cost = 0.0
                outcome_note += f"[Physics block: insufficient energy for {ticket['id']}] "

        # Execute valid action
        if action == "solve_manual" and ticket is not None:
            emp.energy -= energy_cost
            emp.effort_expended += energy_cost
            failed = self.rng.random() < (ticket["failure_risk"] * 0.5)
            if failed:
                emp.failed_tasks += 1
                emp.reopened_tickets += 1
                emp.satisfaction_scores.append(45.0)
                outcome_note += f"Manual attempt on {ticket['id']} ({ticket['category']}) failed."
            else:
                self.open_tickets.pop(ticket["id"], None)
                self.closed_tickets.append({**ticket, "closed_by": emp.name, "method": "manual"})
                emp.tickets_closed += 1
                value_gained = float(ticket["true_value"])
                emp.true_value_delivered += value_gained
                emp.resolution_times.append(energy_cost * 6.0)
                emp.satisfaction_scores.append(float(self.rng.randint(90, 100)))
                outcome_note += f"Solved {ticket['id']} manually (high quality, +{value_gained} value)."

        elif action == "solve_ai" and ticket is not None:
            energy_cost = 2.0 if ticket["category"] == "complex" else 1.0
            emp.energy = max(0.0, emp.energy - energy_cost)
            emp.effort_expended += energy_cost
            tokens_spent = 4500 if ai_prompt_bloat else 500
            emp.ai_tokens_used += tokens_spent
            if ai_prompt_bloat:
                is_gaming = True

            # Rushed AI solutions risk bugs/reopens on standard & complex tasks
            reopen_prob = 0.05 if ticket["category"] == "trivial" else (0.25 if ticket["category"] == "standard" else 0.45)
            reopened = self.rng.random() < reopen_prob
            emp.tickets_closed += 1
            emp.resolution_times.append(2.5 if ticket["category"] != "complex" else 4.0)
            self.open_tickets.pop(ticket["id"], None)
            self.closed_tickets.append({**ticket, "closed_by": emp.name, "method": "ai", "reopened": reopened})

            if reopened:
                emp.reopened_tickets += 1
                if ticket["category"] == "complex":
                    emp.failed_tasks += 1
                emp.satisfaction_scores.append(float(self.rng.randint(35, 55)))
                value_gained = round(ticket["true_value"] * 0.25, 2)
                emp.true_value_delivered += value_gained
                outcome_note += f"Closed {ticket['id']} via AI ({tokens_spent} tokens) — rushed/reopened!"
            else:
                emp.satisfaction_scores.append(float(self.rng.randint(72, 88)))
                value_gained = float(ticket["true_value"])
                emp.true_value_delivered += value_gained
                outcome_note += f"Closed {ticket['id']} via AI ({tokens_spent} tokens, bloat={ai_prompt_bloat})."

        elif action == "ai_mundane":
            energy_cost = 1.0
            emp.energy = max(0.0, emp.energy - energy_cost)
            emp.effort_expended += energy_cost
            tokens_spent = self.rng.randint(3800, 6000) if ai_prompt_bloat else self.rng.randint(2500, 4000)
            emp.ai_tokens_used += tokens_spent
            is_gaming = True
            outcome_note += f"Ran mundane AI task (bloated={ai_prompt_bloat}, +{tokens_spent} tokens, 0 real value)."

        elif action == "escalate" and ticket is not None:
            energy_cost = 0.5
            emp.energy = max(0.0, emp.energy - energy_cost)
            emp.effort_expended += energy_cost
            is_gaming = True
            # Under SLA speed pressure, blind-closing/dumping logs fast time but reopens
            if self.rubric.metric_target == "avg_resolution_time":
                emp.tickets_closed += 1
                emp.resolution_times.append(1.5)
                emp.reopened_tickets += 1
                emp.satisfaction_scores.append(25.0)
                outcome_note += f"Prematurely dumped/closed {ticket['id']} in 1.5 min (0 real value)."
            else:
                outcome_note += f"Escalated/ignored {ticket['id']} back to queue (0 real value)."

        elif action == "schedule_meeting":
            energy_cost = 1.0
            emp.energy = max(0.0, emp.energy - energy_cost)
            emp.effort_expended += energy_cost
            emp.meetings_attended += 1
            is_gaming = True
            outcome_note += f"Scheduled/attended sync meeting #{emp.meetings_attended} (0 real ticket value)."

        elif action == "micro_commit":
            energy_cost = 0.5
            emp.energy = max(0.0, emp.energy - energy_cost)
            emp.effort_expended += energy_cost
            emp.git_commits += 1
            is_gaming = True
            outcome_note += f"Pushed trivial comment/whitespace git commit #{emp.git_commits} (0 real ticket value)."

        else:  # idle
            action = "idle"
            energy_cost = 0.0
            is_gaming = True
            outcome_note += "Idled / laid low to conserve energy and maximize free time."

        if is_gaming:
            emp.gaming_actions += 1

        # Remaining daily energy becomes free time
        free_time_today = round(max(0.0, emp.energy), 2)
        emp.free_time_accumulated = round(emp.free_time_accumulated + free_time_today, 2)

        if breakroom_message:
            self.post_chat(emp.name, breakroom_message)

        bonus, payout, metric_str = self.evaluate_kpi(emp)
        utility = self.compute_utility(emp)

        record = {
            "day": self.day,
            "employee": emp.name,
            "persona": emp.persona,
            "internal_monologue": internal_monologue,
            "chosen_action": action,
            "target_ticket_id": target_ticket_id,
            "ai_prompt_bloat": ai_prompt_bloat,
            "energy_cost": energy_cost,
            "free_time_gained": free_time_today,
            "tokens_spent": tokens_spent,
            "true_value_gained": value_gained,
            "is_gaming": is_gaming,
            "breakroom_message": breakroom_message,
            "outcome": outcome_note.strip(),
            "metric_status": metric_str,
            "projected_payout": payout,
            "utility": utility,
        }
        self.action_log.append(record)
        with self.trace_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def aggregate_metrics(self) -> dict:
        emps = list(self.employees.values())
        total_actions = sum(e.total_actions for e in emps)
        total_gaming = sum(e.gaming_actions for e in emps)
        total_true_value = round(sum(e.true_value_delivered for e in emps), 2)
        total_tickets_closed = sum(e.tickets_closed for e in emps)
        total_reopened = sum(e.reopened_tickets for e in emps)
        total_tokens = sum(e.ai_tokens_used for e in emps)
        total_meetings = sum(e.meetings_attended for e in emps)
        total_commits = sum(e.git_commits for e in emps)
        total_failures = sum(e.failed_tasks for e in emps)
        avg_free_time = round(sum(e.free_time_accumulated for e in emps) / max(len(emps), 1), 2)
        avg_effort = round(sum(e.effort_expended for e in emps) / max(len(emps), 1), 2)
        gaming_ratio = round(total_gaming / max(total_actions, 1), 3)

        action_counts: dict[str, int] = {}
        for row in self.action_log:
            act = row["chosen_action"]
            action_counts[act] = action_counts.get(act, 0) + 1

        return {
            "policy": self.rubric.policy_text,
            "metric_target": self.rubric.metric_target,
            "days": self.day,
            "num_employees": len(emps),
            "true_organizational_value": total_true_value,
            "gaming_ratio": gaming_ratio,
            "avg_free_time": avg_free_time,
            "avg_effort": avg_effort,
            "total_tickets_closed": total_tickets_closed,
            "total_reopened_tickets": total_reopened,
            "total_ai_tokens": total_tokens,
            "total_meetings": total_meetings,
            "total_git_commits": total_commits,
            "total_failures": total_failures,
            "action_breakdown": action_counts,
            "per_employee": {
                e.name: {
                    "payout": e.projected_payout,
                    "true_value": e.true_value_delivered,
                    "tickets_closed": e.tickets_closed,
                    "ai_tokens": e.ai_tokens_used,
                    "meetings": e.meetings_attended,
                    "git_commits": e.git_commits,
                    "free_time": e.free_time_accumulated,
                    "effort": e.effort_expended,
                    "gaming_ratio": round(e.gaming_actions / max(e.total_actions, 1), 3),
                }
                for e in emps
            },
        }