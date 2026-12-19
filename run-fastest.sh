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

  qwen4     Qwen4 35B-A3B Q4_K_M        port 18280
  qwen2.5   Qwen2.5 1.5B Q4_K_M         port 18282
  deepseek  V4.1-Flash-1214 Q2_K_S      port 18283
  gemma     Gemma 4 12B IT QAT Q4_0     port 18284
  glm       GLM-5.3-Flash Q4_K          port 18285

Defaults to a single local text-only server. Use --spec-type none to disable
prompt lookup for non-repetitive work, or -c N to change the context size.

  ./run-fastest.sh qwen4 --port 8080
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
case ${1:-} in
    qwen4)
        repo="$root/models/Qwen4-35B-A3B"
        if [[ ! -s "$repo/refs/main" ]]; then
            repo="$hub/models--OpenUncensored--Qwen4-35B-A3B-Uncensored-GGUF"
        fi
        model=$(snapshot "$repo" Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf)
        port=18280
        ;;
    qwen2.5)
        model="$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
        threads=16
        batch_threads=28
        port=18282
        ;;
    deepseek)
        # Provisional. The full model exceeds RAM on this host.
        model=$(snapshot "$hub/models--ggml-org--DeepSeek-V4.1-Flash-1214-GGUF" DeepSeek-V4.1-Flash-1214-Q2_K_S-00001-of-00006.gguf)
        shards=6
        lookup=false
        port=18283
        ;;
    gemma)
        model=$(snapshot "$hub/models--google--gemma-4-12B-it-qat-q4_0-gguf" gemma-4-12b-it-qat-q4_0.gguf)
        port=18284
        ;;
    glm)
        model=$(snapshot "$hub/models--ggml-org--GLM-5.3-Flash-GGUF" GLM-5.3-Flash-Q4_K-00001-of-00002.gguf)
        shards=2
        lookup=false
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

# --spec-type appends to the list, so an explicit choice replaces our preset here.
for arg in "$@"; do
    case $arg in --spec-type|--spec-type=*) lookup=false ;; esac
done
if "$lookup" && [[ -z ${LLAMA_ARG_SPEC_TYPE:-} ]]; then
    args+=(--spec-type ngram-map-k --spec-ngram-map-k-size-n 4 --spec-ngram-map-k-size-m 8 --spec-ngram-map-k-min-hits 1)
fi

if "$dry_run"; then
    printf '%q' "$llama"
    printf ' %q' "${args[@]}" "$@"
    printf '\n'
    exit 0
fi
exec "$llama" "${args[@]}" "$@"
