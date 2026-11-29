"""Replay the paired Full Union staging admission experiment."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import quantiles

from backend.scripts.reproduce_candidate_contribution import verify
from backend.scripts.reproduce_candidate_coverage import checked_bytes


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "artifacts/evaluations/staging-admission"


def load_observations(protocol):
    pool_bytes = checked_bytes(ROOT / "deployment/staging/rerank-query-pool.json",
                               protocol["query_pool_sha256"])
    query_ids = {str(query_id) for query_id in json.loads(pool_bytes)["query_ids"]}
    packed = checked_bytes(ARCHIVE / "observations.csv.gz", protocol["observations_sha256"])
    limit = protocol["experiment"]["profiles"]["bounded"]
    retry = str(protocol["refusal_gate"]["retry_after_seconds"])
    cases = defaultdict(lambda: defaultdict(list))
    keys = set()
    for raw in csv.DictReader(io.StringIO(gzip.decompress(packed).decode())):
        trial, phase, request_index = raw["trial"], raw["phase"], int(raw["request_index"])
        key = trial, phase, request_index
        if (key in keys or request_index < 0 or phase not in ("measurement", "warmup")
                or raw["query_id"] not in query_ids):
            raise ValueError(f"Invalid query observation: {key}")
        keys.add(key)
        success, rejected, downstream = (int(raw[k]) for k in ("success", "rejected", "downstream_observed"))
        scheduled, dispatched, completed = (float(raw[k]) for k in ("scheduled_ms", "dispatched_ms", "completed_ms"))
        if ({success, rejected, downstream} - {0, 1}
                or not all(map(math.isfinite, (scheduled, dispatched, completed)))
                or not 0 <= scheduled <= dispatched <= completed):
            raise ValueError(f"Invalid HTTP observation: {key}")
        inflight = int(raw["inflight"]) if raw["inflight"] else None
        if trial.startswith("bounded-"):
            if inflight is None or not 1 <= inflight <= limit:
                raise ValueError(f"Invalid bounded admission count: {key}")
        elif inflight is not None or rejected:
            raise ValueError(f"Unexpected baseline admission event: {key}")
        if rejected and (success or raw["status"] != "503" or raw["retry_after"] != retry
                         or downstream or inflight != limit):
            raise ValueError(f"Invalid admission rejection: {key}")
        if success and (raw["status"] != "200" or not downstream
                        or not raw["top10_digest"] or not raw["top10_set_digest"]):
            raise ValueError(f"Missing successful request evidence: {key}")
        cases[trial][phase].append({
            **raw, "request_index": request_index, "success": success, "rejected": rejected,
            "scheduled_ms": scheduled, "completed_ms": completed,
            "http_ms": completed - dispatched, "inflight": inflight,
        })
    return cases


def p95(values):
    if len(values) < 2:
        return values[0] if values else None
    return round(quantiles(values, n=100, method="inclusive")[94], 3)


def summarize_trial(trial, phases, protocol):
    measured = phases["measurement"]
    warmup = phases.get("warmup", [])
    if not measured:
        raise ValueError(f"Missing measurement rows in {trial}")
    all_rows = [*warmup, *measured]
    refused = [row["http_ms"] for row in all_rows if row["rejected"]]
    summary = {
        "requests": len(measured),
        "successes": sum(row["success"] for row in measured),
        "warmup_successes": sum(row["success"] for row in warmup),
        "status_counts": dict(Counter(row["status"] for row in measured)),
        "scheduled_p95_ms": p95([row["completed_ms"] - row["scheduled_ms"] for row in measured]),
        "admission_rejected": len(refused),
        "rejection_http_p95_ms": p95(refused),
        "peak_inflight_admitted": max((row["inflight"] for row in all_rows
                                       if row["inflight"] is not None and not row["rejected"]), default=None),
    }
    if trial.endswith("-steady"):
        cutoff = 1000 * protocol["steady"]["seconds"]
        summary["window_successes"] = sum(row["success"] for row in measured
                                          if row["completed_ms"] < cutoff)
    elif warmup:
        raise ValueError(f"Unexpected warmup in {trial}")
    return summary


def compare_rankings(baseline, bounded):
    totals = {"compared": 0, "exact_order": 0, "exact_set": 0}
    for a, b in zip(baseline, bounded, strict=True):
        if (a["request_index"] != b["request_index"] or a["query_id"] != b["query_id"]
                or abs(a["scheduled_ms"] - b["scheduled_ms"]) > 0.002):
            raise ValueError("Paired trial arrival sequence differs")
        if a["success"] and b["success"]:
            totals["compared"] += 1
            totals["exact_order"] += a["top10_digest"] == b["top10_digest"]
            totals["exact_set"] += a["top10_set_digest"] == b["top10_set_digest"]
    return totals


def summarize(protocol):
    cases = load_observations(protocol)
    trials = {trial: summarize_trial(trial, phases, protocol) for trial, phases in cases.items()}
    histories = {trial: row["successes"] + row["warmup_successes"] for trial, row in trials.items()}
    parity = {}
    for suffix in ("steady", "burst-46-1", "burst-46-2"):
        a, b = cases["baseline-" + suffix], cases["bounded-" + suffix]
        parity[suffix] = compare_rankings(a["measurement"], b["measurement"])
        if suffix == "steady":
            compare_rankings(a["warmup"], b["warmup"])
    return {
        "request_count": sum(len(rows) for phases in cases.values() for rows in phases.values()),
        "trials": trials,
        "rank_parity": parity,
        "history_by_trial": histories,
        "history_total": sum(histories.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the archived admission experiment")
    args = parser.parse_args()
    protocol = json.loads((ARCHIVE / "protocol.json").read_text())
    result = summarize(protocol)
    if args.check:
        reference = json.loads((ARCHIVE / "expected.json").read_text())
        verify(result, reference, path="staging admission")
        print(f"Verified {result['request_count']:,} staging requests across {len(result['trials'])} trials.")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
