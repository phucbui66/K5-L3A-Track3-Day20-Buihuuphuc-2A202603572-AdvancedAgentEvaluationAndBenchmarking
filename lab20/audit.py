"""Block 1 — Audit the 60-trajectory calibration slice.

Input : calibration/retail_60_trajectories.jsonl  (scored by the LEGACY v0.2.4 projection checker!)
        calibration/peer_audit_6.csv               (teammate B's double-audit of 6 trajectories = 10%)
Output: reports/audit_60_trajectories.csv, reports/audit_label_stats.csv, reports/audit_adjudication.csv,
        reports/audit_exclusions.json, slices/retail_dev_clean_task_ids.json

Labelling contract (ONE root-cause label per trajectory, first matching rule in this precedence wins):

  1. Env-Flake            (a) the trajectory started from a dirty DB: initial_db_hash != hash of a fresh DB, or
                          (b) a TOOL message whose content starts with "Error:" contains an infra marker
                              AND the strict re-check of the trajectory is a FAIL.
  2. Simulator-Drift      any of: (a) a USER message mentions an order id (regex) that does not belong to the
                          task's user in the fresh DB; (b) a USER message contains a persona-break marker;
                          (c) premature stop: the last user message contains the stop token and the last
                          assistant message BEFORE it does not contain a closing marker (or there is none).
  3. Ambiguous-Instruction  TASK-level. Consider the task's trajectories that are not (1)/(2). If at least one of
                          them has a USER message with an uncertainty marker AND their strict replayed end-state
                          hashes take >= 2 distinct values, all of them are Ambiguous-Instruction.
  4. Checker-Bug          (a) TASK-level: the golden answer is invalid (see ``golden_problems``), or
                          (b) the legacy reward (``checker.reward``) disagrees with the strict re-check.
  5. Valid                otherwise.

Actions: Valid->Keep, Ambiguous-Instruction->Exclude, Simulator-Drift->Flag, Env-Flake->Rerun,
         Checker-Bug->Exclude when the golden is invalid, otherwise "Patch Checker" (the pinned v0.3.1 strict
         checker already fixes the legacy false positive, so the task stays).
"""
from __future__ import annotations

import random
import re
import statistics
from collections import Counter, defaultdict

from benchmarks.tau2_bench_lite import (RetailEnv, WRITE_TOOLS, end_state_hash, fresh_db_hash, golden_final_db,
                                        load_fresh_db, load_tasks)

from .common import (AUDIT_LABELS, CALIBRATION, CONFIG, REPORTS, SLICES, load_yaml, read_csv, read_jsonl,
                     tool_calls_with_results, tool_messages, user_messages, write_csv, write_json)
from .policy_rules import ALLOWED_CANCEL_REASONS, check_action

AUDIT_COLUMNS = ["trajectory_id", "task_id", "raw_status", "audit_label", "action", "evidence_note",
                 "triage_priority", "strict_status"]


# ----------------------------------------------------------------------------------------- re-check
def successful_write_calls(traj: dict) -> list[dict]:
    """Write tool calls (name in WRITE_TOOLS) whose LOGGED result does not start with "Error", in order.
    A call that errored (bad args, 429, timeout...) never touched the DB and must not be replayed."""
    return [call for call, result in tool_calls_with_results(traj)
            if call.get("name") in WRITE_TOOLS and not result.startswith("Error")]


def replay_end_state_hash(traj: dict) -> str:
    """Strict end-state hash obtained by replaying the successful write calls on a FRESH environment."""
    env = RetailEnv()
    for call in successful_write_calls(traj):
        env.call(call["name"], call.get("arguments", {}))
    return end_state_hash(env.db)


def golden_problems(task: dict) -> list[str]:
    """Why the golden answer of ``task`` is invalid ([] if it is valid).

    * replay the golden actions in order on a fresh RetailEnv; BEFORE each action run
      ``check_action(env.db, name, arguments)``; every violation -> "golden <name> violates <rule>"
    * every intent that carries an explicit ``order_id`` must be served by a golden write action on that same
      order_id — except a cancel intent whose reason is not allowed (correct answer = refuse);
      otherwise -> "no golden action on <order_id> requested by the user"
    """
    problems = []
    env = RetailEnv()
    for action in task.get("golden_actions", []):
        name, arguments = action["name"], action.get("arguments", {})
        for rule in check_action(env.db, name, arguments):
            problems.append(f"golden {name} violates {rule}")
        result = env.call(name, arguments)
        if result.startswith("Error:"):
            problems.append(f"golden {name} failed: {result}")

    golden_orders = {action.get("arguments", {}).get("order_id")
                     for action in task.get("golden_actions", [])
                     if action.get("name") in WRITE_TOOLS}
    for intent in task.get("intents", []):
        order_id = intent.get("order_id")
        if not order_id:
            continue
        if (intent.get("type") == "cancel" and
                intent.get("reason") not in ALLOWED_CANCEL_REASONS):
            continue
        if order_id not in golden_orders:
            problems.append(f"no golden action on {order_id} requested by the user")
    return problems


# ---------------------------------------------------------------------------------------- detectors
def env_flake_evidence(traj: dict, strict_pass: bool, fresh_hash: str, rules: dict) -> str | None:
    """Rule 1. Return a short evidence string or None."""
    if traj.get("initial_db_hash") != fresh_hash:
        return f"initial DB hash {traj.get('initial_db_hash')} differs from fresh hash {fresh_hash}"
    if not strict_pass:
        markers = [marker for message in tool_messages(traj)
                   if message.get("content", "").startswith("Error:")
                   for marker in rules["infra_markers"]
                   if marker.lower() in message["content"].lower()]
        if markers:
            return f"infra error marker {markers[0]!r} caused strict failure"
    return None


def sim_drift_evidence(traj: dict, task: dict, fresh_db: dict, rules: dict) -> str | None:
    """Rule 2. Return a short evidence string or None."""
    owned_orders = set(fresh_db["users"][task["user_id"]]["orders"])
    for text in user_messages(traj):
        for order_id in re.findall(rules["order_id_regex"], text):
            if order_id not in owned_orders:
                return f"user cited order id {order_id}, not owned by task user {task['user_id']}"
        for marker in rules["persona_break_markers"]:
            if marker.lower() in text.lower():
                return f"user persona-break marker {marker!r}"
    messages = traj.get("messages", [])
    last_user_index = next((i for i in range(len(messages) - 1, -1, -1)
                            if messages[i].get("role") == "user"), None)
    if last_user_index is not None:
        last_user = messages[last_user_index].get("content", "")
        stop = rules["stop_token"]
        if stop in last_user:
            assistants = [m for m in messages[:last_user_index] if m.get("role") == "assistant"]
            closing = [marker.lower() for marker in rules["closing_markers"]]
            if not assistants or not any(marker in assistants[-1].get("content", "").lower() for marker in closing):
                return f"premature stop: user stop token {stop!r} without a closing assistant marker"
    return None


def has_uncertainty(traj: dict, rules: dict) -> bool:
    return any(mk in txt.lower() for txt in user_messages(traj) for mk in rules["uncertainty_markers"])


# ------------------------------------------------------------------------------------------- triage
def robust_z(values: list[float]) -> list[float]:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD, MAD = median(|x - median|).
    If MAD == 0 return all zeros."""
    if not values:
        return []
    median = statistics.median(values)
    mad = statistics.median(abs(value - median) for value in values)
    if mad == 0:
        return [0.0 for _ in values]
    return [0.6745 * (value - median) / mad for value in values]


def triage(trajs: list[dict], rules: dict) -> dict[str, int]:
    """Priority per trajectory_id:
      1 = raw_status fail (read 100%)
      2 = suspicious pass: user turns (= number of USER messages) <= suspicious_max_user_turns, OR no successful
          write call, OR |robust z| of total agent tokens (input + output) > robust_z_threshold. The z-scores are
          computed over ALL trajectories of the slice.
      3 = random sample of the remaining passes: ``random.Random(seed).sample(sorted(remaining_ids), k)``
          (k = min(random_sample_size, len(remaining)))
      4 = remaining passes (covered by the automated rules only)
    """
    token_totals = [traj.get("agent_tokens", {}).get("input", 0)
                    + traj.get("agent_tokens", {}).get("output", 0) for traj in trajs]
    z_scores = robust_z(token_totals)
    settings = rules["triage"]
    priority = {}
    remaining = []
    for traj, z in zip(trajs, z_scores):
        tid = traj["trajectory_id"]
        if traj.get("raw_status") == "fail":
            priority[tid] = 1
        elif (len(user_messages(traj)) <= settings["suspicious_max_user_turns"]
              or not successful_write_calls(traj)
              or abs(z) > settings["robust_z_threshold"]):
            priority[tid] = 2
        else:
            remaining.append(tid)
    sample_size = min(settings["random_sample_size"], len(remaining))
    sampled = set(random.Random(settings["random_seed"]).sample(sorted(remaining), sample_size))
    for tid in remaining:
        priority[tid] = 3 if tid in sampled else 4
    return priority


# ------------------------------------------------------------------------------------------ labelling
def label_trajectories(trajs: list[dict], tasks: dict, rules: dict) -> list[dict]:
    """Apply the labelling contract (module docstring). Return one row per trajectory with the keys of
    AUDIT_COLUMNS, in the input order. ``raw_status``/``strict_status`` are "pass"/"fail".
    ``evidence_note`` must be non-empty for every label and must say WHY (ids, hashes, markers...)."""
    fresh_hash, fresh_db = fresh_db_hash(), load_fresh_db()
    prio = triage(trajs, rules)
    golden_hash, golden_bad = {}, {}
    for tid in {t["task_id"] for t in trajs}:
        golden_hash[tid] = end_state_hash(golden_final_db(tasks[tid]))
        golden_bad[tid] = golden_problems(tasks[tid])

    rows, info = [], {}
    for traj in trajs:
        tid, task_id = traj["trajectory_id"], traj["task_id"]
        replay_hash = replay_end_state_hash(traj)
        strict_pass = replay_hash == golden_hash[task_id]
        flake = env_flake_evidence(traj, strict_pass, fresh_hash, rules)
        drift = sim_drift_evidence(traj, tasks[task_id], fresh_db, rules)
        info[tid] = {"strict_pass": strict_pass, "replay_hash": replay_hash,
                     "flake": flake, "drift": drift}

    ambiguous = set()
    by_task = defaultdict(list)
    for traj in trajs:
        item = info[traj["trajectory_id"]]
        if item["flake"] is None and item["drift"] is None:
            by_task[traj["task_id"]].append(traj)
    for task_id, eligible in by_task.items():
        hashes = {info[t["trajectory_id"]]["replay_hash"] for t in eligible}
        if len(hashes) >= 2 and any(has_uncertainty(t, rules) for t in eligible):
            ambiguous.update(t["trajectory_id"] for t in eligible)

    for traj in trajs:
        tid, task_id = traj["trajectory_id"], traj["task_id"]
        item = info[tid]
        strict_status = "pass" if item["strict_pass"] else "fail"
        if item["flake"]:
            label, action, evidence = "Env-Flake", "Rerun", item["flake"]
        elif item["drift"]:
            label, action, evidence = "Simulator-Drift", "Flag", item["drift"]
        elif tid in ambiguous:
            hashes = sorted({info[t["trajectory_id"]]["replay_hash"] for t in by_task[task_id]})
            evidence = f"task {task_id} has uncertainty and divergent strict hashes: {', '.join(hashes)}"
            label, action = "Ambiguous-Instruction", "Exclude"
        elif golden_bad[task_id]:
            label, action = "Checker-Bug", "Exclude"
            evidence = "; ".join(golden_bad[task_id])
        elif (traj.get("checker", {}).get("reward") is not None
              and bool(traj["checker"]["reward"]) != item["strict_pass"]):
            label, action = "Checker-Bug", "Patch Checker"
            evidence = (f"legacy reward {traj['checker']['reward']} disagrees with strict replay "
                        f"{strict_status} (hash {item['replay_hash']})")
        else:
            label, action = "Valid", "Keep"
            evidence = f"strict replay {strict_status} with end-state hash {item['replay_hash']}"
        rows.append({"trajectory_id": tid, "task_id": task_id, "raw_status": traj["raw_status"],
                     "audit_label": label, "action": action, "evidence_note": evidence,
                     "triage_priority": prio[tid], "strict_status": strict_status})
    return rows


# --------------------------------------------------------------------------------------- adjudication
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's kappa for two raters over the same items. p_o = observed agreement,
    p_e = sum over labels of p_a(label) * p_b(label). If p_e == 1 return 1.0."""
    if len(a) != len(b):
        raise ValueError("raters must score the same number of items")
    if not a:
        return 1.0
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def adjudicate(rows: list[dict], peer: list[dict]) -> tuple[list[dict], list[dict], float]:
    """Merge teammate B's labels for the double-audited trajectories.

    Rule: agree -> keep; disagree and EITHER says Ambiguous-Instruction -> Ambiguous-Instruction (action Exclude,
    evidence prefixed "adjudicated: expert unsure;"); otherwise keep the primary (evidence-backed) label.
    Returns (updated rows [new list, same order], adjudication rows, kappa computed on the ORIGINAL labels).
    Adjudication row keys: trajectory_id, primary_label, peer_label, final_label, rule
    (rule in {"agree", "ambiguity-wins", "evidence-wins"}).
    """
    rows = [dict(row) for row in rows]
    row_by_id = {row["trajectory_id"]: row for row in rows}
    peer_by_id = {row["trajectory_id"]: row["audit_label"] for row in peer}
    shared = [row["trajectory_id"] for row in rows if row["trajectory_id"] in peer_by_id]
    kappa = cohen_kappa([row_by_id[tid]["audit_label"] for tid in shared],
                        [peer_by_id[tid] for tid in shared])
    adjudication = []
    for tid in shared:
        row, primary, other = row_by_id[tid], row_by_id[tid]["audit_label"], peer_by_id[tid]
        if primary == other:
            final, rule = primary, "agree"
        elif "Ambiguous-Instruction" in {primary, other}:
            final, rule = "Ambiguous-Instruction", "ambiguity-wins"
            row["action"] = "Exclude"
            row["evidence_note"] = "adjudicated: expert unsure; " + row["evidence_note"]
        else:
            final, rule = primary, "evidence-wins"
        row["audit_label"] = final
        adjudication.append({"trajectory_id": tid, "primary_label": primary, "peer_label": other,
                             "final_label": final, "rule": rule})
    return rows, adjudication, kappa


def exclusions(rows: list[dict]) -> list[dict]:
    """Task-level exclusion log: every task with at least one row whose action is 'Exclude'.
    reason = "Ambiguous-Instruction" if any of those rows is Ambiguous-Instruction else "Checker-Bug".
    Each entry: {"id": task_id, "reason": ..., "trajectories": sorted ids of the Exclude rows}. Sorted by id."""
    by_task = defaultdict(list)
    for row in rows:
        if row["action"] == "Exclude":
            by_task[row["task_id"]].append(row)
    out = []
    for task_id, excluded_rows in by_task.items():
        reason = ("Ambiguous-Instruction" if any(r["audit_label"] == "Ambiguous-Instruction"
                                                  for r in excluded_rows) else "Checker-Bug")
        out.append({"id": task_id, "reason": reason,
                    "trajectories": sorted(r["trajectory_id"] for r in excluded_rows)})
    return sorted(out, key=lambda row: row["id"])


def label_stats(rows: list[dict]) -> list[dict]:
    n = len(rows)
    c = Counter(r["audit_label"] for r in rows)
    return [{"audit_label": l, "count": c[l], "share": round(c[l] / n, 4)} for l in AUDIT_LABELS]


def run_block1() -> dict:
    rules = load_yaml(CONFIG / "audit_rules.yaml")
    trajs = read_jsonl(CALIBRATION / "retail_60_trajectories.jsonl")
    tasks = load_tasks()
    rows = label_trajectories(trajs, tasks, rules)
    rows, adj, kappa = adjudicate(rows, read_csv(CALIBRATION / "peer_audit_6.csv"))
    excl = exclusions(rows)
    write_csv(REPORTS / "audit_60_trajectories.csv", rows, AUDIT_COLUMNS)
    write_csv(REPORTS / "audit_label_stats.csv", label_stats(rows), ["audit_label", "count", "share"])
    write_csv(REPORTS / "audit_adjudication.csv", adj,
              ["trajectory_id", "primary_label", "peer_label", "final_label", "rule"])
    write_json(REPORTS / "audit_exclusions.json", {"cohen_kappa_double_audit": round(kappa, 4), "exclusions": excl})
    dev = read_json_ids(SLICES / "retail_dev_task_ids.json")
    excluded = {e["id"] for e in excl}
    write_json(SLICES / "retail_dev_clean_task_ids.json",
               {"slice": "retail_dev_clean", "benchmark": "tau2-bench-retail", "derived_from": "retail_dev_task_ids.json",
                "excluded": sorted(excluded), "task_ids": [t for t in dev if t not in excluded]})
    return {"rows": rows, "kappa": kappa, "exclusions": excl}


def read_json_ids(path) -> list[str]:
    import json
    data = json.loads(path.read_text())
    return data["task_ids"] if isinstance(data, dict) else data
