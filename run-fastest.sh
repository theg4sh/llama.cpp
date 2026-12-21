#!/usr/bin/env bash
# Single-request CPU presets for the 32-core EPYC 7D12.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
llama="$root/build/bin/llama"
hf_home=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
hub=${LLAMA_CACHE:-${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-$hf_home/hub}}}

usage() {
    cat <<'HELP'
Usage: ./run-fastest.sh [--dry-run] MODEL [serve|cli] [llama arguments...]

  qwen4           Qwen4 35B-A3B Q4_K_M           port 18280
  qwen2.5         Qwen2.5 1.5B Q4_K_M            port 18282
  qwen2.5-short   Qwen2.5 with two draft tokens   port 18283
  gemma           Gemma 4 12B IT QAT Q4_0        port 18284
  glm             GLM-5.3-Flash Q4_K             port 18285

Defaults to a single local text-only server.
Gemma uses the Q4_0 MTP assistant when cached.
GLM uses direct I/O on this host. Use --load-mode auto for automatic loading.
On single-node Linux x86-64, the CPU backend can bind MoE workers to physical cores.
Use GGML_CPU_MOE_AFFINITY=0 or --cpu-strict 0 to opt out.
Automatic binding backs off for 5 seconds under contention. Use GGML_CPU_MOE_AFFINITY=1 to keep binding.
GGML_CPU_REPACK_PAGES=auto|4K|2M|1G selects the page policy for large repacked CPU weights.
The 1G mode needs a HugeTLB pool and falls back to transparent huge pages.
On two or four Linux memory nodes, set GGML_CPU_NUMA_EXPERTS=1 to split Qwen4 or GLM expert rows.
With CPUs on 0-3 and RAM on 1-2, workers on 0-1 use RAM on 1 and workers on 2-3 use RAM on 2.
Under contention, split workers can move within their CPU group during the 5-second backoff.
For custom thread counts, also pass --numa distribute.
On dedicated Linux cores, --poll 100 lets eligible OpenMP graphs spin between operations.
This reduces wakeups and keeps workers busy. Set OMP_WAIT_POLICY=PASSIVE to prefer sleeping.
Use --spec-type none to disable speculation or -c N to change the context size.
qwen2.5-short keeps batched prompts and verifies at most three tokens in a single request.
Use qwen2.5 for long copies or --spec-type none for the serial decoding path.

  ./run-fastest.sh qwen4 --port 8080
  ./run-fastest.sh qwen4 -c 8192 --spec-type hyperword --spec-hyperword-history 4096 --spec-draft-n-max 8
  GGML_CPU_NUMA_EXPERTS=1 numactl --interleave=all ./run-fastest.sh qwen4 --load-mode none
  ./run-fastest.sh qwen2.5 cli -st -p "Explain CPU caches."
HELP
}

snapshot() {
    local repo=$1 file=$2
    if [[ ! -s "$repo/refs/main" ]]; then
        echo "Missing local model reference: $repo/refs/main" >&2
        return 1
    fi
    printf '%s/snapshots/%s/%s' "$repo" "$(<"$repo/refs/main")" "$file"
}

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi

shards=1
threads=32
batch_threads=32
lookup=true
ngram_m=8
assistant=
load_mode=
place_experts=false
case ${1:-} in
    qwen4)
        place_experts=true
        repo="$root/models/Qwen4-35B-A3B"
        if [[ ! -s "$repo/refs/main" ]]; then
            repo="$hub/models--OpenUncensored--Qwen4-35B-A3B-Uncensored-GGUF"
        fi
        model=$(snapshot "$repo" Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf)
        port=18280
        ;;
    qwen2.5|qwen2.5-short)
        model="$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
        threads=16
        batch_threads=28
        port=18282
        if [[ $1 == qwen2.5-short ]]; then
            ngram_m=2
            port=18283
        fi
        ;;
    gemma)
        model=$(snapshot "$hub/models--google--gemma-4-12B-it-qat-q4_0-gguf" gemma-4-12b-it-qat-q4_0.gguf)
        assistant="$hub/models--ggml-org--gemma-4-12B-it-GGUF/snapshots/501d13dba70e3c02b1b12c78fd9e6b08ad413960/mtp-gemma-4-12B-it-Q4_0.gguf"
        threads=16
        port=18284
        ;;
    glm)
        place_experts=true
        model=$(snapshot "$hub/models--ggml-org--GLM-5.3-Flash-GGUF" GLM-5.3-Flash-Q4_K-00001-of-00002.gguf)
        shards=2
        lookup=false
        load_mode=dio
        port=18285
        ;;
    ''|-h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
shift
mode=serve
case ${1:-} in
    cli|serve) mode=$1; shift ;;
esac

args=("$mode" --offline --no-mmproj -ngl 0 -t "$threads" -tb "$batch_threads" -c 2048)
if ! "$dry_run"; then
    for ((i = 1; i <= shards; ++i)); do
        printf -v index '%05d' "$i"
        file=${model/-00001-of-/-$index-of-}
        if [[ ! -r "$file" || ! -s "$file" ]]; then
            echo "Download incomplete or missing local weights: $file" >&2
            exit 1
        fi
    done
fi
args+=(-m "$model")
if ((shards > 1)); then
    args+=(--no-warmup)
fi

if [[ $mode == serve ]]; then
    args+=(--host 127.0.0.1 --port "$port" -np 1)
fi

if [[ -n ${LLAMA_ARG_MODEL:-}${LLAMA_ARG_MODEL_URL:-}${LLAMA_ARG_DOCKER_REPO:-} ||
      -n ${LLAMA_ARG_HF_REPO:-}${LLAMA_ARG_HF_FILE:-} ]]; then
    load_mode=
    assistant=
    place_experts=false
fi
if [[ -n ${LLAMA_ARG_SPEC_DRAFT_MODEL:-}${LLAMA_ARG_SPEC_DRAFT_HF_REPO:-} ]]; then
    assistant=
fi

# --spec-type appends to the list, so an explicit choice replaces our preset here.
for arg in "$@"; do
    arg=${arg//_/-}
    case ${arg%%=*} in
        -C|-Cr|-Cb|-Crb|--cpu-*)
            place_experts=false
            export GGML_CPU_MOE_AFFINITY=0
            ;;
        -t|-tb|--threads|--threads-batch|--numa|-nr|--no-repack) place_experts=false ;;
        --spec-type) lookup=false ;;
        -lm|--load-mode) load_mode= ;;
        -m|--model|-mu|--model-url|-hf|-hfr|--hf-repo|-hff|--hf-file|-dr|--docker-repo)
            load_mode=
            assistant=
            place_experts=false
            ;;
        -md|--model-draft|--spec-draft-model|-hfd|-hfrd|--hf-repo-draft|--spec-draft-hf) assistant= ;;
    esac
done
if "$place_experts" && [[ -z ${LLAMA_ARG_NUMA:-}${LLAMA_ARG_THREADS:-}${LLAMA_ARG_REPACK:-}${OMP_PLACES:-}${OMP_PROC_BIND:-}${GOMP_CPU_AFFINITY:-} ]]; then
    if [[ ${GGML_CPU_NUMA_EXPERTS:-} == 1 && -r /sys/devices/system/node/has_memory && -r /sys/devices/system/node/online ]]; then
        online=$(</sys/devices/system/node/online)
        memory=$(</sys/devices/system/node/has_memory)
        case "$online/$memory" in
            0-1/0-1|0-3/0-3|0-3/1-2) args+=(--numa distribute) ;;
        esac
    fi
fi
if [[ -n $load_mode && -z ${LLAMA_ARG_LOAD_MODE:-} ]]; then
    args+=(--load-mode "$load_mode")
fi
if "$lookup" && [[ -z ${LLAMA_ARG_SPEC_TYPE:-} ]]; then
    spec=ngram-map-k
    ngram_n=4
    # Ignore partial downloads of the pinned assistant.
    if [[ -f $assistant && -r $assistant && $(stat -Lc %s -- "$assistant") == 253708960 ]]; then
        spec+=,draft-mtp
        ngram_n=6
        # With the current token, both draft lengths fill groups of four rows.
        ngram_m=15
        args+=(--fit off --spec-draft-model "$assistant" -td 8 -tbd 8 --spec-draft-n-max 3)
    fi
    args+=(--spec-type "$spec" --spec-ngram-map-k-size-n "$ngram_n" --spec-ngram-map-k-size-m "$ngram_m" --spec-ngram-map-k-min-hits 1)
fi

if "$dry_run"; then
    if [[ -n ${GGML_CPU_MOE_AFFINITY:-} ]]; then
        printf 'GGML_CPU_MOE_AFFINITY=%q ' "$GGML_CPU_MOE_AFFINITY"
    fi
    if [[ -n ${GGML_CPU_NUMA_EXPERTS:-} ]]; then
        printf 'GGML_CPU_NUMA_EXPERTS=%q ' "$GGML_CPU_NUMA_EXPERTS"
    fi
    if [[ -n ${GGML_CPU_REPACK_PAGES:-} ]]; then
        printf 'GGML_CPU_REPACK_PAGES=%q ' "$GGML_CPU_REPACK_PAGES"
    fi
    printf '%q' "$llama"
    printf ' %q' "${args[@]}" "$@"
    printf '\n'
    exit 0
fi
exec "$llama" "${args[@]}" "$@"
