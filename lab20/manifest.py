"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    sprints = sprint_plan.get("sprints", {})
    runs = sum(entry["full_runs"] for entry in sprints.values()) + sprint_plan["regression_runs"]
    raw = round(full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"]), 6)
    return float(Decimal(str(raw)).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    pin_check = json.loads((BENCH_DIR / "PIN.json").read_text())
    from .preflight import verify_pin

    if not verify_pin(BENCH_DIR)["ok"]:
        raise ValueError("benchmark tree does not match benchmarks/tau2_bench_lite/PIN.json")
    checksums = verify_checksums(SLICES / "SHA256SUMS")
    if not checksums.get("retail_dev_task_ids.json"):
        raise ValueError("original retail task-id slice does not match SHA256SUMS")
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError("requirements.lock does not match installed packages: " + "; ".join(lock["mismatches"]))
    harness_pin = verify_harness_pin(HARNESS_DIR)
    if not harness_pin["ok"]:
        raise ValueError("agent_harness does not match its pinned C-M1 release")
    prompt_rel = registry["harnesses"][harness]["system_prompt"]
    prompt_path = ROOT / prompt_rel
    target = registry["targets"][model]
    simulator_entry = registry["simulators"][simulator]
    task_ids_path = SLICES / "retail_dev_task_ids.json"
    task_ids = json.loads(task_ids_path.read_text(encoding="utf-8"))
    task_ids = task_ids["task_ids"] if isinstance(task_ids, dict) else task_ids
    harness_id = harness_commit_sha()
    frozen = frozen_at or datetime.now(ICT).isoformat(timespec="seconds")
    installed = dict(sorted(lock["packages"].items()))

    def rate(value):
        return round(float(value), 4)

    def usd(value):
        return round(float(value), 4)

    def seconds(value):
        return round(float(value), 2)

    return {
        "team_name": team_name,
        "frozen_at": frozen,
        "benchmark": {
            "name": "tau2-bench-retail",
            "repo_commit_sha": pin_check["commit_sha"],
            "tree_sha256": pin_check["tree_sha256"],
            "task_ids_file": "slices/retail_dev_task_ids.json",
            "task_ids_sha256": sha256_file(task_ids_path),
            "total_tasks": len(task_ids),
            "evaluated_tasks": rel["N_tasks"],
            "audit_exclusions": exclusions,
        },
        "harness": {
            "git_commit_sha": harness_id["sha"],
            "sha_source": harness_id["source"],
            "dirty": harness_id["dirty"],
            "release_sha": harness_pin["release_sha"],
            "release_tree_match": harness_pin["ok"],
            "system_prompt_sha256": sha256_file(prompt_path),
        },
        "models": {
            "target_model": target["snapshot"],
            "target_params": target["params"],
            "user_simulator": simulator_entry["snapshot"],
            "simulator_params": simulator_entry["params"],
        },
        "protocol": {
            "harness": harness,
            "simulator": simulator,
            "model": model,
            "k": k,
            "n_trials": n_trials,
            "max_turns": guard["max_turns"],
            "request_timeout_sec": guard["request_timeout_sec"],
            "max_retries": guard["max_retries"],
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"],
                                                               load_yaml(CONFIG / "sprint_plan.yaml")),
        },
        "baseline_metrics": {
            "pass_1": rate(rel["pass_1"]),
            "ci_95_pass_1": [rate(v) for v in rel["pass_1_wilson_ci"]],
            "pass_k": rate(rel["pass_k"]),
            "ci_95_pass_k": [rate(v) for v in rel["pass_k_bootstrap_ci"]],
            "cost_per_solved_task_usd": usd(econ["cost_per_solved_task_usd"]),
            "latency_per_solved_task_sec": seconds(econ["latency_per_solved_task_sec"]),
            "p50_latency_sec": seconds(econ["p50_latency_sec"]),
            "p95_latency_sec": seconds(econ["p95_latency_sec"]),
            "agent_cost_total_usd": usd(econ["agent_cost_total_usd"]),
            "eval_overhead_usd": usd(econ["eval_overhead_usd"]),
            "full_run_cost_usd": usd(econ["full_run_cost_usd"]),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(ROOT / "requirements.lock"),
            "installed_packages": installed,
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []

    def section(name):
        value = m.get(name) if isinstance(m, dict) else None
        if not isinstance(value, dict):
            problems.append(f"missing or invalid {name} section")
            return {}
        return value

    if not isinstance(m, dict):
        return ["manifest must be a mapping"]
    team = m.get("team_name")
    if not isinstance(team, str) or not team.strip() or "<" in team or ">" in team:
        problems.append("team_name is missing or is a template placeholder")
    frozen = m.get("frozen_at")
    try:
        parsed = datetime.fromisoformat(frozen.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            problems.append("frozen_at must include a timezone offset")
    except (AttributeError, TypeError, ValueError):
        problems.append("frozen_at must be valid ISO-8601 with a timezone offset")

    benchmark, harness, models = section("benchmark"), section("harness"), section("models")
    protocol, metrics = section("protocol"), section("baseline_metrics")
    if not SHA1_RE.fullmatch(str(benchmark.get("repo_commit_sha", ""))):
        problems.append("benchmark.repo_commit_sha must be 40 lowercase hex")
    if not SHA1_RE.fullmatch(str(harness.get("git_commit_sha", ""))):
        problems.append("harness.git_commit_sha must be 40 lowercase hex")
    for path, value in (("benchmark.task_ids_sha256", benchmark.get("task_ids_sha256")),
                        ("harness.system_prompt_sha256", harness.get("system_prompt_sha256"))):
        if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
            problems.append(f"{path} must be 64 lowercase hex")
    for key in ("target_model", "user_simulator"):
        value = models.get(key)
        if not isinstance(value, str) or not value.strip() or re.search(r"latest|preview", value, re.I):
            problems.append(f"models.{key} must be a pinned snapshot id")
    k, n = protocol.get("k"), protocol.get("n_trials")
    if (not isinstance(k, int) or isinstance(k, bool) or not isinstance(n, int) or isinstance(n, bool)
            or not 1 <= k <= n):
        problems.append("protocol must have integer 1 <= k <= n_trials")
    cap = protocol.get("hard_budget_cap_usd_n21_n23")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be positive")

    def finite_number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    for key in ("pass_1", "pass_k"):
        value = metrics.get(key)
        if not finite_number(value) or not 0 <= value <= 1:
            problems.append(f"baseline_metrics.{key} must be in [0, 1]")
    ci = metrics.get("ci_95_pass_k")
    pass_k = metrics.get("pass_k")
    if (not isinstance(ci, list) or len(ci) != 2 or not all(finite_number(value) for value in ci)
            or ci[0] > ci[1] or not isinstance(pass_k, (int, float)) or not ci[0] <= pass_k <= ci[1]):
        problems.append("baseline_metrics.ci_95_pass_k must contain pass_k between its bounds")
    for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec",
                "eval_overhead_usd"):
        value = metrics.get(key)
        if not finite_number(value) or value < 0:
            problems.append(f"baseline_metrics.{key} must be non-negative")
    exclusions = benchmark.get("audit_exclusions", [])
    if not isinstance(exclusions, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for index, entry in enumerate(exclusions):
            if (not isinstance(entry, dict) or not entry.get("id")
                    or entry.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"}):
                problems.append(f"benchmark.audit_exclusions[{index}] must have id and a valid reason")
    if harness.get("dirty") is True:
        problems.append("harness.dirty must not be true")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
