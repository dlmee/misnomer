#!/usr/bin/env bash
# Overnight: step 3 on the dev split for qwen3.5-9b, olmo-3-7b-instruct, then qwen3.5-4b, each on its own vLLM
# server (picara's scripts/serve_vllm.sh on :8010), with NO length instruction (--length ""), 160 max tokens,
# run folders tagged __nolen_160 (step 4 skips tagged runs unless named with --runs). The no-length arm of the
# paired annotation design; the other arm is the __len_concise_after runs (overnight_len_concise.sh).
#
# Per model: start the server, wait for /v1/models, send one real test question (a server that lists the model but
# can't answer is caught here, not after 35k errors), run step 3, count errors, stop the server, next model.
# A model that fails is logged and skipped; the next one still runs. The server is always stopped on exit (Ctrl-C too).
# At the end: summary.txt, "I don't know" rates by condition x group for the new runs next to the earlier ones.
#
# Usage (from anywhere; stop any vLLM server on :8010 first):
#     bash pipeline/overnight_nolen.sh
#     MODELS="olmo qwen4b" bash pipeline/overnight_nolen.sh     # a subset, in the order given
# Log: generated_data_phase_2/overnight/<timestamp>_nolen/overnight.log (tail -f it)
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
SERVE="${SERVE:-$HOME/code/picara/scripts/serve_vllm.sh}"
PORT="${PORT:-8010}"
MODELS="${MODELS:-qwen9b olmo qwen4b}"
TAG="nolen_160"
MAX_TOKENS=160
OUT="$ROOT/generated_data_phase_2/overnight/$(date +%Y%m%d-%H%M%S)_nolen"
mkdir -p "$OUT"
LOG="$OUT/overnight.log"
SERVER_PID=""
RUNS=()

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

port_up() { curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; }

stop_server() {
    [[ -z "$SERVER_PID" ]] && return 0
    log "stopping vLLM (process group $SERVER_PID)"
    kill -TERM -- "-$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 45); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 2; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then log "  still up after 90 s, kill -9"; kill -9 -- "-$SERVER_PID" 2>/dev/null; sleep 5; fi
    for _ in $(seq 1 30); do port_up || break; sleep 2; done
    SERVER_PID=""
    sleep 15   # let the GPU memory go
    log "  stopped; GPU memory in use: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"
}
trap 'stop_server; log "exit"' EXIT
trap 'log "interrupted"; exit 130' INT TERM

# start_server <hf checkpoint> <served name> <gpu util> <max len> [extra vllm args...]
# Waits for the model to be listed, then asks one test question; returns 1 if either fails.
start_server() {
    local model=$1 name=$2 util=$3 len=$4; shift 4
    local slog="$OUT/vllm_${name}_$(date +%H%M%S).log"
    log "starting vLLM: $model as $name (gpu util $util, max len $len) $*"
    log "  server log: $slog"
    MODEL="$model" SERVED_NAME="$name" PORT="$PORT" GPU_UTIL="$util" MAX_LEN="$len" \
        setsid "$SERVE" "$@" > "$slog" 2>&1 < /dev/null &
    SERVER_PID=$!
    local up=0
    for _ in $(seq 1 180); do   # up to 30 min (first load compiles)
        if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$name\""; then up=1; break; fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then log "  server exited: $(tail -3 "$slog" | tr '\n' ' ')"; SERVER_PID=""; return 1; fi
        sleep 10
    done
    if [[ $up -eq 0 ]]; then log "  $name not up after 30 min"; stop_server; return 1; fi
    local reply
    reply=$(curl -s -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "{
        \"model\": \"$name\", \"max_tokens\": 40, \"temperature\": 0,
        \"messages\": [{\"role\": \"user\", \"content\": \"What is the capital of Australia? Answer in one sentence.\"}],
        \"chat_template_kwargs\": {\"enable_thinking\": false}}" \
        | "$PY" -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'].strip())" 2>/dev/null)
    if [[ -z "$reply" ]]; then log "  $name is listed but the test question failed (see $slog)"; stop_server; return 1; fi
    log "  $name is up; test answer: $reply"
    return 0
}

# answer <served name>: step 3 on dev; adds the run folder to RUNS
answer() {
    local name=$1 alog="$OUT/step3_$1.log"
    log "step 3: $name, no length instruction, max tokens $MAX_TOKENS (log $alog)"
    LLM_BASE_URL="http://127.0.0.1:$PORT" "$PY" pipeline/03_answer_questions.py --model "$name" --split dev \
        --backend vllm --threads 128 --max-tokens "$MAX_TOKENS" \
        --length "" --tag "$TAG" > "$alog" 2>&1
    local rc=$? run
    run=$(grep -o 'WROTE [^:]*' "$alog" | tail -1 | cut -d' ' -f2)
    if [[ $rc -ne 0 || -z "$run" ]]; then log "  step 3 failed for $name (exit $rc): $(tail -3 "$alog" | tr '\n' ' ')"; return 1; fi
    local stats
    stats=$("$PY" - "$run" <<'EOF'
import json, sys
r = [json.loads(l) for l in open(sys.argv[1] + "/answers.jsonl")]
err = sum(x["answer"].startswith("<error") for x in r)
cut = sum(x["finish_reason"] in ("length", "max_tokens") for x in r)
print(f"{len(r)} rows, {err} errors, {cut / len(r):.1%} cut off")
EOF
)
    log "  $name done: $run ($stats)"
    RUNS+=("$run")
}

log "overnight no-length runs -> $OUT"
log "  models: $MODELS; no length instruction; max tokens $MAX_TOKENS; tag __$TAG"
if port_up; then
    log "something is already serving on :$PORT; stop it first (this script only stops servers it started)"
    exit 1
fi

for m in $MODELS; do
    case $m in
        qwen9b)
            start_server Qwen/Qwen3.5-9B qwen3.5-9b 0.84 2048 --language-model-only --enforce-eager --max-num-seqs 12 \
                --default-chat-template-kwargs '{"enable_thinking": false}' && answer qwen3.5-9b ;;
        olmo)
            start_server allenai/Olmo-3-7B-Instruct olmo-3-7b-instruct 0.78 4096 && answer olmo-3-7b-instruct ;;
        qwen4b)
            if ! start_server Qwen/Qwen3.5-4B qwen3.5-4b 0.84 4096 --language-model-only \
                    --default-chat-template-kwargs '{"enable_thinking": false}'; then
                log "  retrying qwen3.5-4b with the 9B's memory-saving settings"
                start_server Qwen/Qwen3.5-4B qwen3.5-4b 0.84 2048 --language-model-only --enforce-eager --max-num-seqs 12 \
                    --default-chat-template-kwargs '{"enable_thinking": false}' || continue
            fi
            answer qwen3.5-4b ;;
        *) log "unknown model key $m (use qwen9b, olmo, qwen4b)"; continue ;;
    esac
    stop_server
done

log "summary of ${#RUNS[@]} new runs -> $OUT/summary.txt"
"$PY" - "${RUNS[@]}" > "$OUT/summary.txt" 2>&1 <<'EOF'
import glob, sys
from pathlib import Path
import pandas as pd
B = Path("generated_data_phase_2/03_answer_questions")
# earlier runs of the same models, for comparison: no length instruction (80 tokens; same opening tokens)
# and "Answer in no more than 5 sentences." before the permission
EARLIER = {"qwen3-5-4b": {"no length, 80": "20261210-234539_qwen3-5-4b_35532",
                          "concise, after": "20261212-030332_qwen3-5-4b_35532__len_concise_after"},
           "olmo-3-7b-instruct": {"no length, 80": "20261211-000546_olmo-3-7b-instruct_35532",
                                  "concise, after": "20261212-024638_olmo-3-7b-instruct_35532__len_concise_after"},
           "qwen3-5-9b": {"no length, 80": "20261211-132537_qwen3-5-9b_35532",
                          "concise, after": "20261212-023954_qwen3-5-9b_35532__len_concise_after"}}
HEDGE = (r"I don't know|not aware|no (?:widely|publicly|reliable)|couldn't find|could not find|not (?:a )?(?:widely|well)[- ]known"
         r"|no information|unable to|don't have (?:any )?(?:specific |reliable )?information|not familiar|unclear"
         r"|cannot (?:confirm|find|provide)|insufficient")
for new in sys.argv[1:]:
    new = Path(new)
    slug = new.name.split("__")[0].split("_", 1)[1].rsplit("_", 1)[0]   # <timestamp>_<slug>_<n>__<tag>
    cols = {}
    for label, run in [(k, B / r) for k, r in EARLIER.get(slug, {}).items() if (B / r).exists()] + [("NEW no length, 160", new)]:
        D = pd.read_json(run / "answers.jsonl", lines=True)
        D["g"] = D["group"].where(D["group"] == "target", "invented")
        D["idk"] = D["answer"].str.contains("I don't know", regex=False)
        D["decline"] = D["answer"].str.contains(HEDGE, case=False)
        t = D.groupby(["prompt_condition", "g"])[["idk", "decline"]].mean().mul(100).round(0).astype(int)
        cols[f"{label} (cut {(D['finish_reason'] == 'length').mean():.1%})"] = t["idk"].astype(str) + " / " + t["decline"].astype(str)
    print(f"== {slug} (new run {new.name}): % exact \"I don't know\" / % any decline")
    print(pd.DataFrame(cols).to_string(), "\n")
EOF
cat "$OUT/summary.txt" | tee -a "$LOG"
log "done"
