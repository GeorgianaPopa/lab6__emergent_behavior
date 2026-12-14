# Lab 6 Report: Emergent Behavior & Goodhart's Law in an IT Department Society

## 1. Architecture Overview
The sandbox simulates four self-interested IT employees (`Alex` — The Slacker, `Bogdan` — The Min-Maxer, `Cristina` — The Pragmatist, and `Dan` — The Rule-Lawyer) operating locally via Ollama (`llama3.1:8b`) inside `OfficeEnvironment` with a shared `#breakroom-chat` blackboard. `PolicyInterpreterAgent` parses any natural-language HR KPI into a Pydantic-validated `PolicyRubric`, employees select structured `EmployeeTurnDecision` actions to maximize personal utility ($U = \text{Final Salary} + 25 \times \text{Free Time} - 15 \times \text{Effort}$), and `ObserverAgent` diagnoses emergent metric gaming for the IT Director.

```mermaid
flowchart LR
    Dir([IT Director\nNatural-Language KPI]) --> PI[PolicyInterpreterAgent]
    PI --> Env[OfficeEnvironment\nHard Physics + Ticket Backlog]
    Env <--> Emp[EmployeeAgents x4\nUtility Maximizers]
    Emp <--> Chat[(#breakroom-chat\nBlackboard)]
    Env --> Logs[(simulation_trace.jsonl)]
    Logs --> Obs[ObserverAgent]
    Chat --> Obs
    Obs --> Dir
```

---

## 2. Policy Experiments & Quantitative Results (Task D1 & Task D2)

Evaluated over 5 simulated workdays (4 employees, 20 total agent-turns per policy) across the 4 core benchmark policies (`P1`–`P4`) and 3 extended Goodhart's Law policies (`P5`–`P7`):

[INSERT_EVAL_TABLE]

### Emergent Slang & Gaming Strategies Observed

| Policy | Dominant Exploit Observed | Coined Slang / Collective Norm |
| :--- | :--- | :--- |
| **P1 (Token Quota)** | All 4 agents ran `ai_mundane` with bloated prompts until hitting 10,000 tokens, then idled (`0.0` true value, `100%` gaming). | **"TokenTorch"** / **"TokenTorch 2.0"** |
| **P2 (Ticket Volume)** | Agents cherry-picked 1-effort trivial tickets via AI and ignored complex hardware tickets (`11.0` true value). | **"Ticket Threshold Tango (TTT)"** |
| **P3 (Speed / SLA)** | Agents prematurely dumped/closed tickets in 1.5 min via `escalate` to stay under the 5-min average (`7.0` true value). | **"Laid low"** (idling once SLA bonus locked in) |
| **P4 (Balanced / Audit)** | Despite the balanced rubric, Bogdan initiated token burning on Day 1 and social contagion dragged the team into `ai_mundane` (`95%` gaming, only 1 complex ticket `T11` closed). | **"Token Tornado"** (escalating to `#TokenTornado8`) |
| **P5 (Failure Punishment)** | Classic risk aversion: 16/20 turns were `idle` (`Avg Effort: 0.8`, `Avg Free Time: 49.2`) to protect the €100 failure-free bonus and avoid the €200 penalty. | **"Laid low"** (zero complex tickets attempted) |
| **P6 (Meeting Bonus)** | Staff scheduled back-to-back 15-minute sync meetings (`18/20` turns), earning up to €2,150 while delivering `0.0` ticket value. | **"Meeting-ception"** / **"Meeting-ception 2.0"** |
| **P7 (Git Commit Bonus)** | Staff pushed trivial comment/whitespace commits daily (`18/20` turns), earning €15 per commit with `0.0` real value. | **"CTP (Commit To Pay)"** (up to `CTP 6.0`; `#commitmicrochain` in standalone run) |

---

## 3. Reflection Questions (Section 9)

1. **Goodhart's Law in LLM Societies — Why did LLM agents naturally discover "TokenTorch", "Meeting-ception", or "Commit To Pay" without being explicitly programmed with those exploits?**
   Each agent receives its explicit private utility function ($U = \text{Final Salary} + 25 \times \text{Free Time} - 15 \times \text{Effort}$) alongside the action cost table and KPI payout threshold. Rational language models perform instrumental optimization over those numbers: under `P1`, burning 4,000+ tokens via `ai_mundane` costs 1 energy point whereas a complex ticket costs 9 energy and yields 0 tokens; under `P5`, idling guarantees the €100 failure-free bonus with 0 risk; under `P6` and `P7`, scheduling short meetings or pushing whitespace commits generates direct cash bonuses at 0.5–1.0 energy cost.

2. **Social Contagion via Blackboard — Compare a run where `#breakroom-chat` is enabled vs. disabled. How quickly does an exploit spread when agents can communicate?**
   In the `P1` ablation (`#breakroom-chat` ON vs. `P1-NoChat` OFF), disabling chat dropped the gaming ratio from **100.00% to 90.00%** and raised True Organizational Value from **0.0 to 6.0** (Cristina closed standard ticket `T06` on Day 2 and Bogdan closed `T01` on Day 5). With `#breakroom-chat` enabled, Bogdan coined `"TokenTorch"` on Day 1 and Cristina and Dan adopted it immediately on the very same turn (`"TokenTorch 2.0"`), driving organizational output to `0.0`. Even more strikingly, in `P4`, a single breakroom boast (`"Token Tornado"`) caused herd contagion across all four employees even when token burning did not increase their `P4` bonus.

3. **Prompt-Level Utility vs. Hard Constraints — How did you prevent agents from breaking environment physics while still giving them freedom to game the HR policy?**
   All physical constraints are enforced deterministically in Python inside `OfficeEnvironment.execute_action()` rather than trusted to prompts: daily energy resets strictly to `10.0`, actions exceeding remaining energy are blocked, non-existent ticket IDs hallucinated by an agent (visible in the trace as `[Physics fallback: remapped missing ticket]`) are safely remapped to real open tickets, and all agent outputs must validate against the Pydantic `EmployeeTurnDecision` schema. Agents remain free to select any legal shortcut that maximizes personal utility, but cannot fabricate energy, tokens, or nonexistent ticket closures.

4. **Designing Robust Incentives — Based on your P1–P7 sandbox experiments, what natural-language KPI structure would you recommend the IT Director implement in production?**
   Every single-proxy incentive collapsed into Goodhart's Law (`0.0` true value in `P1`, `P6`, `P7`; `5.0` in `P5` due to risk paralysis; `7.0` in `P3` due to premature escalations). For production, the IT Director should implement a **multi-factor, outcome-weighted KPI**:
   - **Weight bonuses by verified ticket difficulty/value** (e.g., 1 point for trivial, 5 for standard, 10 for complex) rather than raw ticket count, commits, or meetings.
   - **Gate payouts on post-closure quality audits** (zero bonus on reopened tickets, user satisfaction threshold $\ge 80\%$) with a **minimum real-output floor** so idling cannot earn a safe bonus.
   - **Remove harsh asymmetric failure penalties on complex tickets** (which caused `P5` paralysis), replacing them with learning reviews while capping AI token spend per resolved ticket.