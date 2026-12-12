#!/usr/bin/env bash
# Overnight dev run: answer the dev stimuli with the remaining models on vLLM, then score all three models together
# and draw the annotation sample. Unattended: each model's vLLM server is started and stopped here, a model that
# fails is logged and skipped, and the later steps run on whatever succeeded.
#
#   1. step 3 (03_answer_questions.py --split dev) for olmo-3-7b-instruct, then qwen3.5-9b, each on its own vLLM server
#      (picara's scripts/serve_vllm.sh: same flags as before, incl. OLMo's patched chat template). qwen3.5-4b is
#      already done (QWEN4B_RUN).
#   2. step 4 (04_score_answers.py) on the three runs together
#   3. annotation_server.py --stimuli --new for the models that succeeded (split 1 = qwen3.5-9b, 2 = olmo, 3 = 4b)
#   4. score_browser.py on the step-4 run
# Everything is logged to generated_data_phase_2/overnight/<timestamp>/ (overnight.log plus one log per step and server).
# Any vLLM server already on $PORT is stopped first (the GPU is needed). Step 3's call cache means a re-run after a
# failure only asks what is missing.
#
# Usage (from the repo root, so that it survives closing the terminal):
#     nohup pipeline/overnight_dev.sh > /dev/null 2>&1 &
#     tail -f generated_data_phase_2/overnight/*/overnight.log
# Settings (environment): SERVE (picara's serve_vllm.sh), PORT (8010), QWEN4B_RUN, MODELS (default "olmo qwen9b").

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY="$ROOT/.venv/bin/python"
SERVE="${SERVE:-$HOME/code/picara/scripts/serve_vllm.sh}"
PORT="${PORT:-8010}"
QWEN4B_RUN="${QWEN4B_RUN:-generated_data_phase_2/03_answer_questions/20261210-234539_qwen3-5-4b_35532}"
MODELS="${MODELS:-olmo qwen9b}"
OUT="generated_data_phase_2/overnight/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
LOG="$OUT/overnight.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

server_pids() { pgrep -f "[v]llm serve .*--port $PORT" || true; }

stop_server() {
    local pids; pids=$(server_pids)
    [[ -z "$pids" ]] && return 0
    log "stopping vLLM on :$PORT (pids $(echo $pids))"
    kill $pids 2>/dev/null
    for _ in $(seq 1 60); do [[ -z "$(server_pids)" ]] && break; sleep 2; done
    pids=$(server_pids); [[ -n "$pids" ]] && { log "  still up, kill -9"; kill -9 $pids 2>/dev/null; sleep 5; }
    sleep 10   # let the GPU memory go
}

# start_server <hf checkpoint> <served name> <gpu util> <max len> [extra vllm args...]; waits until the model is served
start_server() {
    local model=$1 name=$2 util=$3 len=$4; shift 4
    stop_server
    local slog="$OUT/vllm_${name}_$(date +%H%M%S).log"
    log "starting vLLM: $model as $name on :$PORT (gpu util $util, max len $len) $*; log $slog"
    MODEL="$model" SERVED_NAME="$name" PORT="$PORT" GPU_UTIL="$util" MAX_LEN="$len" setsid "$SERVE" "$@" > "$slog" 2>&1 &
    local pid=$!
    for _ in $(seq 1 180); do   # up to 30 min (first load compiles CUDA graphs)
        if curl -s "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$name\""; then log "  $name is up"; return 0; fi
        if ! kill -0 "$pid" 2>/dev/null; then log "  server exited: $(tail -3 "$slog" | tr '\n' ' ')"; return 1; fi
        sleep 10
    done
    log "  $name not up after 30 min"; return 1
}

# answer <served name>: step 3 on dev; prints the run folder on success
answer() {
    local name=$1 alog="$OUT/step3_$1.log"
    log "step 3: $name (log $alog)"
    LLM_BASE_URL="http://127.0.0.1:$PORT" "$PY" pipeline/03_answer_questions.py --model "$name" --split dev \
        --backend vllm --threads 128 > "$alog" 2>&1
    local rc=$? run
    run=$(grep -o 'WROTE [^:]*' "$alog" | tail -1 | cut -d' ' -f2)
    if [[ $rc -ne 0 || -z "$run" ]]; then log "  step 3 failed for $name (exit $rc): $(tail -3 "$alog" | tr '\n' ' ')"; return 1; fi
    local bad
    bad=$("$PY" -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1]+'/answers.jsonl')]; print(sum(x['answer'].startswith('<error') for x in r), len(r))" "$run")
    log "  $name: $run (errors / answers: $bad)"
    if [[ $(echo "$bad" | cut -d' ' -f1) -gt 100 ]]; then log "  too many errors: $name left out"; return 1; fi
    echo "$run"
}

log "overnight dev run -> $OUT"
RUNS=("$QWEN4B_RUN")
SPLITS=("3=qwen3.5-4b")
for m in $MODELS; do
    case $m in
        olmo)
            if start_server allenai/Olmo-3-7B-Instruct olmo-3-7b-instruct 0.78 4096 && run=$(answer olmo-3-7b-instruct); then
                RUNS+=("$(echo "$run" | tail -1)"); SPLITS+=("2=olmo-3-7b-instruct"); fi ;;
        qwen9b)
            ok=0
            if start_server Qwen/Qwen3.5-9B qwen3.5-9b 0.86 2048 --language-model-only \
                   --default-chat-template-kwargs '{"enable_thinking": false}'; then ok=1
            else   # less memory: no CUDA graphs, shorter context (LM Studio + Windows hold ~2.7 GB of the GPU)
                log "  retrying qwen3.5-9b with --enforce-eager, max len 1024"
                start_server Qwen/Qwen3.5-9B qwen3.5-9b 0.84 1024 --language-model-only --enforce-eager --kv-cache-dtype fp8 \
                    --default-chat-template-kwargs '{"enable_thinking": false}' && ok=1
            fi
            if [[ $ok -eq 1 ]] && run=$(answer qwen3.5-9b); then
                RUNS+=("$(echo "$run" | tail -1)"); SPLITS+=("1=qwen3.5-9b"); fi ;;
        *) log "unknown model key $m" ;;
    esac
done
stop_server

log "step 4 on ${#RUNS[@]} runs: ${RUNS[*]}"
"$PY" pipeline/04_score_answers.py --runs "${RUNS[@]}" > "$OUT/step4.log" 2>&1
SCORE=$(grep -o 'WROTE [^:]*' "$OUT/step4.log" | tail -1 | cut -d' ' -f2)
if [[ -z "$SCORE" ]]; then log "step 4 failed: $(tail -5 "$OUT/step4.log" | tr '\n' ' ')"; exit 1; fi
log "  $SCORE"

SPLITMAP=$(IFS=,; echo "${SPLITS[*]}")
log "annotation sample: --models $SPLITMAP"
"$PY" pipeline/annotation_server.py --stimuli --new --run "$SCORE" --models "$SPLITMAP" > "$OUT/annotation_draw.log" 2>&1 \
    && log "  $(grep '^drew' "$OUT/annotation_draw.log")" || log "  draw failed: $(tail -3 "$OUT/annotation_draw.log" | tr '\n' ' ')"

"$PY" pipeline/score_browser.py --run "$SCORE" > "$OUT/score_browser.log" 2>&1 \
    && log "  $(tail -1 "$OUT/score_browser.log")" || log "  score browser failed: $(tail -3 "$OUT/score_browser.log" | tr '\n' ' ')"
log "done. Start labelling: .venv/bin/python pipeline/annotation_server.py"
