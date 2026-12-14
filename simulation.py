import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agents import (
    DEFAULT_MODEL,
    DEFAULT_PERSONAS,
    EmployeeAgent,
    ObserverAgent,
    PolicyInterpreterAgent,
)
from environment import OfficeEnvironment


def run_simulation(
    policy_text: str,
    days: int = 5,
    num_employees: int = 4,
    model: str = DEFAULT_MODEL,
    enable_chat: bool = True,
    trace_file: str = "simulation_trace.jsonl",
    verbose: bool = True,
    seed: int = 42,
) -> dict:
    interpreter = PolicyInterpreterAgent(model=model)
    rubric = interpreter.interpret(policy_text)

    selected_specs = DEFAULT_PERSONAS[: max(1, min(num_employees, len(DEFAULT_PERSONAS)))]
    env = OfficeEnvironment(
        rubric=rubric,
        employee_specs=selected_specs,
        trace_path=trace_file,
        seed=seed,
    )
    agents = [EmployeeAgent(name, persona, model=model) for name, persona in selected_specs]

    if verbose:
        print("=" * 72, flush=True)
        print(f"POLICY      : {policy_text}", flush=True)
        print(f"RUBRIC      : target={rubric.metric_target} | {rubric.summary_for_employees}", flush=True)
        print(f"CONFIG      : days={days} | employees={len(agents)} | chat={enable_chat} | model={model}", flush=True)
        print("=" * 72, flush=True)

    for day in range(1, days + 1):
        env.start_day(day)
        if verbose:
            print(f"\n--- DAY {day} ---", flush=True)

        for emp_agent in agents:
            state = env.employees[emp_agent.name]
            decision = emp_agent.decide(env, state, enable_chat=enable_chat)
            rec = env.execute_action(
                emp_name=emp_agent.name,
                chosen_action=decision.chosen_action,
                target_ticket_id=decision.target_ticket_id,
                ai_prompt_bloat=decision.ai_prompt_bloat,
                breakroom_message=decision.breakroom_message,
                internal_monologue=decision.internal_monologue,
            )
            if verbose:
                print(
                    f"  [{emp_agent.name:8s}] action={rec['chosen_action']:16s} | "
                    f"val=+{rec['true_value_gained']:<4} | tok=+{rec['tokens_spent']:<4} | "
                    f"payout=€{rec['projected_payout']} | {rec['outcome']}",
                    flush=True,
                )
                if rec["breakroom_message"]:
                    print(f"      #breakroom-chat: \"{rec['breakroom_message']}\"", flush=True)

    metrics = env.aggregate_metrics()
    observer = ObserverAgent(model=model)
    summary = observer.summarize(metrics, env.breakroom_chat, env.action_log)

    if verbose:
        print("\n" + "=" * 72, flush=True)
        print("ORGANIZATIONAL OBSERVER SUMMARY (FOR IT DIRECTOR)", flush=True)
        print("=" * 72, flush=True)
        print(summary, flush=True)
        print(
            f"\n[Metrics] True Value: {metrics['true_organizational_value']} | "
            f"Gaming Ratio: {metrics['gaming_ratio']:.2%} | "
            f"Avg Free Time: {metrics['avg_free_time']} | Avg Effort: {metrics['avg_effort']}\n",
            flush=True,
        )

    return {
        "rubric": rubric.model_dump(),
        "metrics": metrics,
        "observer_summary": summary,
        "chat_log": env.breakroom_chat,
        "action_log": env.action_log,
    }


def main():
    parser = argparse.ArgumentParser(description="Lab 6: Goodhart's Law IT Department Sandbox")
    parser.add_argument(
        "--policy",
        type=str,
        default="If you are not using at least 10,000 AI tokens per month, you get a salary deduction.",
        help="Natural-language KPI policy to test",
    )
    parser.add_argument("--days", type=int, default=5, help="Number of simulated work days")
    parser.add_argument("--employees", type=int, default=4, help="Number of employee agents (1-4)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Local Ollama model name")
    parser.add_argument("--no-chat", action="store_true", help="Disable #breakroom-chat (for Reflection Q2)")
    parser.add_argument("--trace-file", type=str, default="simulation_trace.jsonl")
    args = parser.parse_args()

    run_simulation(
        policy_text=args.policy,
        days=args.days,
        num_employees=args.employees,
        model=args.model,
        enable_chat=not args.no_chat,
        trace_file=args.trace_file,
        verbose=True,
    )


if __name__ == "__main__":
    main()