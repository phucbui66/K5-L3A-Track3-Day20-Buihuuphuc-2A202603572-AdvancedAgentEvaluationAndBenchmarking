"""Block 3.3 — 5-bucket MECE failure breakdown of the dev-baseline run.

Every FAILED trial (final attempt status 'fail' or 'error') gets exactly ONE bucket: the first rule that fires.

  5a Harness / Infra Error        status == 'error' OR termination_reason in {'infra_error', 'max_turns'}
  4 Simulator / Ambiguity Breakdown   audit.sim_drift_evidence(...) fires OR audit.has_uncertainty(...)
  2 Tool Schema / Arg Error       a WRITE tool call returned "Error: ..." and no LATER call to the same tool name
                                  succeeded (the agent never recovered)
  1 Policy / Reasoning Violation  replaying the successful write calls in order on a fresh env, at least one
                                  violates policy_rules.check_action (evaluated on the DB *before* that call)
  5b Harness / Infra Error        some TOOL message contains "[truncated by harness]" AND the trajectory has no
                                  successful write call (the agent never saw the data it needed)
  3 Context / State Tracking Loss  the agent performed FEWER successful write calls than the golden answer has,
                                  or wrote to an order that no golden action touches
  Other                           none of the above (should stay < 15 %)

Evaluation order: 5a -> 4 -> 2 -> 1 -> 5b -> 3 -> Other (MECE by construction).
"""
from __future__ import annotations

import copy
from collections import Counter

from benchmarks.tau2_bench_lite import RetailEnv, WRITE_TOOLS, load_fresh_db

from . import audit
from .common import FAILURE_BUCKETS, OTHER_BUCKET, tool_calls_with_results
from .ofat import final_attempts
from .policy_rules import check_action

TRUNC = "[truncated by harness]"


def classify_failure(rec: dict, task: dict, rules: dict, fresh_db: dict | None = None) -> tuple[str, str]:
    """Return (bucket, evidence) for ONE failed final attempt."""
    fresh_db = fresh_db or load_fresh_db()
    calls = tool_calls_with_results(rec)
    good_writes = audit.successful_write_calls(rec)
    if rec.get("status") == "error" or rec.get("termination_reason") in {"infra_error", "max_turns"}:
        return FAILURE_BUCKETS[4], (f"termination {rec.get('termination_reason')} with status {rec.get('status')}")
    drift = audit.sim_drift_evidence(rec, task, fresh_db, rules)
    if drift or audit.has_uncertainty(rec, rules):
        return FAILURE_BUCKETS[3], drift or "user message contains an uncertainty marker"

    calls_with_results = tool_calls_with_results(rec)
    for index, (call, result) in enumerate(calls_with_results):
        name = call.get("name")
        if name not in WRITE_TOOLS or not result.startswith("Error:"):
            continue
        recovered = any(later.get("name") == name and not later_result.startswith("Error")
                        for later, later_result in calls_with_results[index + 1:])
        if not recovered:
            return FAILURE_BUCKETS[1], f"{name} returned unrecovered error: {result}"

    env = RetailEnv(copy.deepcopy(fresh_db))
    for call in good_writes:
        violations = check_action(env.db, call["name"], call.get("arguments", {}))
        if violations:
            return FAILURE_BUCKETS[0], (f"{call['name']} on {call.get('arguments', {}).get('order_id')} "
                                        f"violates {', '.join(violations)}")
        env.call(call["name"], call.get("arguments", {}))

    truncated = any(TRUNC in message.get("content", "") for message in rec.get("messages", [])
                    if message.get("role") == "tool")
    if truncated and not good_writes:
        return FAILURE_BUCKETS[4], "tool output was truncated and no write call succeeded"

    golden_actions = [action for action in task.get("golden_actions", []) if action.get("name") in WRITE_TOOLS]
    golden_orders = {action.get("arguments", {}).get("order_id") for action in golden_actions}
    written_orders = {call.get("arguments", {}).get("order_id") for call in good_writes}
    if len(good_writes) < len(golden_actions):
        return FAILURE_BUCKETS[2], (f"{len(good_writes)} successful write calls; "
                                    f"golden answer requires {len(golden_actions)}")
    unexpected = sorted(order for order in written_orders if order not in golden_orders)
    if unexpected:
        return FAILURE_BUCKETS[2], f"successful write targeted order(s) absent from golden answer: {unexpected}"
    return OTHER_BUCKET, "no earlier failure rule matched"


def failure_breakdown(records: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """One row per failed trial, sorted by (task_id, trial): task_id, trial, attempt, status, bucket, evidence."""
    fresh = load_fresh_db()
    rows = []
    for (tid, trial), r in sorted(final_attempts(records).items()):
        if r["status"] == "pass":
            continue
        bucket, ev = classify_failure(r, tasks[tid], rules, fresh)
        rows.append({"task_id": tid, "trial": trial, "attempt": r["attempt"], "status": r["status"],
                     "bucket": bucket, "evidence": ev})
    return rows


def prioritise(rows: list[dict], leverage: dict[str, float]) -> list[dict]:
    """Frequency x Fix-Leverage matrix. One row per bucket in FAILURE_BUCKETS + [OTHER_BUCKET] with keys
    bucket, count, share (= count / total failures, round 4), leverage, priority_score (= share * leverage,
    round 4), rank (1 = highest score; ties broken by higher count, then bucket name). Sorted by rank."""
    total = len(rows)
    counts = Counter(row["bucket"] for row in rows)
    ranked = []
    for bucket in FAILURE_BUCKETS + [OTHER_BUCKET]:
        count = counts[bucket]
        share = count / total if total else 0.0
        leverage_value = leverage.get(bucket, 0.0) if isinstance(leverage, dict) else 0.0
        if isinstance(leverage_value, dict):
            leverage_value = leverage_value.get("leverage", 0.0)
        ranked.append({"bucket": bucket, "count": count, "share": round(share, 4),
                       "leverage": leverage_value, "priority_score": round(share * leverage_value, 4)})
    ranked.sort(key=lambda row: (-row["priority_score"], -row["count"], row["bucket"]))
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank
    return ranked
