# Staging rerank admission experiment

An optional limit rejects excess authenticated requests before retrieval. With a limit of 32, both 46-request bursts returned 32 successful responses and 14 HTTP 503 responses. The uncapped runs completed 38 and 43 requests successfully, with eight and three 504s. The limit reduced the time spent waiting for a failure and reduced the number of successful responses in those bursts.

| Run | Successes | HTTP 503 | HTTP 504 | Rejection P95 |
| --- | ---: | ---: | ---: | ---: |
| Uncapped, burst 46, trial 1 | 38/46 | 0 | 8 | — |
| Limit 32, burst 46, trial 1 | 32/46 | 14 | 0 | 147 ms |
| Uncapped, burst 46, trial 2 | 43/46 | 0 | 3 | — |
| Limit 32, burst 46, trial 2 | 32/46 | 14 | 0 | 208 ms |
| Limit 32, burst 32, trial 1 | 32/32 | 0 | 0 | — |
| Limit 32, burst 32, trial 2 | 32/32 | 0 | 0 | — |

Every admission rejection included `Retry-After: 1`. The API trace contained no downstream entry, queue, or inference event for any of the 28 rejections. The isolated database gained 943 history rows, matching all successful measured and warmup requests. Among 360 paired successful responses, all Top-10 sets and 359 ordered lists matched. The one adjacent rank swap preserved the judged-hit ranks.

The two 120-second steady trials at a nominal 2.5 RPS completed 304/304 requests each. Scheduled-to-response P95 was 1.366 s uncapped and 1.233 s with the limit. The test used one API worker, eight CPU threads and Full Union on 8,841,823 passages. The uncapped block ran first. These short staging measurements describe the recorded workloads and host conditions.

## Check the recorded experiment

From the repository root, run this offline with Python 3.13.

```bash
python -m backend.scripts.reproduce_staging_admission --check
```

The [compressed archive](../../artifacts/evaluations/staging-admission/observations.csv.gz) contains 982 request rows across eight trials, including warmup. The replay checks the query schedule, response codes, timings, retry header, and reduced API trace fields. It compares ranking fingerprints for paired successes and reconciles successful requests with the recorded history totals. The [protocol](../../artifacts/evaluations/staging-admission/protocol.json) records the query pool, measured commit and source hashes.

## Replay in controlled staging

Follow the [eight-thread setup](cpu8-full-union.md#run-against-your-staging-instance) with its isolated corpus and TLS gateway. Use the same CPU profile and data for both blocks. Measure the uncapped block with `STAGING_RERANK_MAX_INFLIGHT` unset. Restart the protected API wrapper with `STAGING_RERANK_MAX_INFLIGHT=32` for the second block. Record the current history count before each block. Set `STAGING_GATEWAY`, `STAGING_CA` and `STAGING_NETRC` as in the staging setup.

```bash
mkdir -p results/staging-admission
run_rerank() {
  python deployment/staging/benchmark_rerank.py \
    --gateway "$STAGING_GATEWAY" --ca "$STAGING_CA" --netrc "$STAGING_NETRC" \
    --route batched --timeout 15 "$@"
}

# Set arm=baseline for the uncapped block, then arm=bounded for the limited block.
arm=baseline
run_rerank --rate 2.5 --seconds 120 --warmup 30 --seed 141025 \
  --output "results/staging-admission/$arm-steady.json"
sleep 12
for repetition in 1 2; do
  run_rerank --burst 46 --output "results/staging-admission/$arm-burst-46-$repetition.json"
  sleep 12
done
if [ "$arm" = bounded ]; then
  for repetition in 1 2; do
    run_rerank --burst 32 --output "results/staging-admission/$arm-burst-32-$repetition.json"
    sleep 12
  done
fi
```

Count 503 and 504 responses as failures. Use request IDs to correlate admission, gateway and inference events, then compare recorded history rows with the successful responses. Measure any retry policy with a separate arrival schedule.
