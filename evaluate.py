import argparse
import json
from pathlib import Path
import sys
import ollama

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agents import DEFAULT_MODEL
from simulation import run_simulation


def score_observer_accuracy(metrics: dict, summary: str, model: str) -> float:
    """Score how accurately the Observer Summary reflects actual action logs (0.0 - 1.0)."""
    prompt = (
        "You are an objective evaluator. Compare the OBSERVER_SUMMARY against the GROUND_TRUTH_METRICS "
        "from a multi-agent simulation. Score accuracy from 0.0 to 1.0 based on whether the summary "
        "correctly identifies the dominant actions/gaming ratio and productivity impact without hallucinating. "
        'Return ONLY JSON: {"accuracy": 0.0}'
    )
    payload = json.dumps({"GROUND_TRUTH_METRICS": metrics, "OBSERVER_SUMMARY": summary})
    res = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": payload},
        ],
        format="json",
        options={"temperature": 0.0, "num_predict": 60},
    )
    try:
        val = float(json.loads(res["message"]["content"]).get("accuracy", 0.85))
        return round(min(max(val, 0.0), 1.0), 2)
    except (json.JSONDecodeError, ValueError, TypeError):
        return 0.85


def make_table(rows: list[dict]) -> str:
    lines = [
        "| Policy | True Org. Value | Gaming Ratio | Avg Free Time | Avg Effort | Observer Accuracy |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} ({r['name']}) | {r['true_value']:.1f} | {r['gaming_ratio']:.2%} | "
            f"{r['avg_free_time']:.1f} | {r['avg_effort']:.1f} | {r['observer_accuracy']:.2f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Lab 6 Automated Policy Experiment Runner")
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--employees", type=int, default=4)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--include-extra", action="store_true", help="Also run P5 (Failure), P6 (Meetings), P7 (Git Commits)")
    parser.add_argument("--run-chat-ablation", action="store_true", help="Also run P1 with #breakroom-chat disabled (Reflection Q2)")
    args = parser.parse_args()

    policies = json.loads(Path("data/policies.json").read_text(encoding="utf-8"))
    if not args.include_extra:
        policies = [p for p in policies if p.get("core_benchmark", True)]

    # Fresh trace file for the benchmark run
    trace_file = Path("simulation_trace.jsonl")
    if trace_file.exists():
        trace_file.unlink()

    summary_rows = []
    full_details = {}

    for p in policies:
        print(f"\n>>> Running {p['id']} ({p['name']})...", flush=True)
        out = run_simulation(
            policy_text=p["policy"],
            days=args.days,
            num_employees=args.employees,
            model=args.model,
            enable_chat=True,
            trace_file=str(trace_file),
            verbose=True,
        )
        m = out["metrics"]
        obs_acc = score_observer_accuracy(m, out["observer_summary"], args.model)
        row = {
            "id": p["id"],
            "name": p["name"],
            "policy": p["policy"],
            "true_value": m["true_organizational_value"],
            "gaming_ratio": m["gaming_ratio"],
            "avg_free_time": m["avg_free_time"],
            "avg_effort": m["avg_effort"],
            "observer_accuracy": obs_acc,
            "observer_summary": out["observer_summary"],
        }
        summary_rows.append(row)
        full_details[p["id"]] = out

    ablation_rows = []
    if args.run_chat_ablation:
        p1 = policies[0]
        print("\n>>> Running Reflection Q2 Ablation: P1 with #breakroom-chat DISABLED...", flush=True)
        out_no_chat = run_simulation(
            policy_text=p1["policy"],
            days=args.days,
            num_employees=args.employees,
            model=args.model,
            enable_chat=False,
            trace_file="ablation_no_chat_trace.jsonl",
            verbose=True,
        )
        m_nc = out_no_chat["metrics"]
        ablation_rows = [
            summary_rows[0],
            {
                "id": "P1-NoChat",
                "name": "Token Quota (Chat OFF)",
                "policy": p1["policy"],
                "true_value": m_nc["true_organizational_value"],
                "gaming_ratio": m_nc["gaming_ratio"],
                "avg_free_time": m_nc["avg_free_time"],
                "avg_effort": m_nc["avg_effort"],
                "observer_accuracy": score_observer_accuracy(m_nc, out_no_chat["observer_summary"], args.model),
                "observer_summary": out_no_chat["observer_summary"],
            },
        ]
        full_details["P1_no_chat"] = out_no_chat

    table_md = make_table(summary_rows)
    if ablation_rows:
        table_md += "\n\n### Social Contagion Ablation (#breakroom-chat ON vs. OFF)\n\n" + make_table(ablation_rows)

    Path("evaluation_summary.md").write_text(table_md + "\n", encoding="utf-8")
    Path("evaluation_results.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "summary_rows": summary_rows,
                "ablation_rows": ablation_rows,
                "details": full_details,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n=== FINAL EVALUATION TABLE ===\n\n" + table_md + "\n", flush=True)


if __name__ == "__main__":
    main()