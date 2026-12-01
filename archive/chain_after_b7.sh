#!/usr/bin/env bash
# 2026-11-22 overnight: when a B7 worker exits, the same instance resumes the main queue (queue.tsv;
# finished people are skipped). Usage: chain_after_b7.sh <b7_pid> <worker_id> <model>
cd "$(dirname "$0")/../.."
while kill -0 "$1" 2>/dev/null; do sleep 60; done
TQDM_DISABLE=1 exec python test_06_batch.py --queue test_06/profiles/queue.tsv --worker-id "$2" --model "$3" \
  >> test_06/profiles/run_main_$2.log 2>&1
