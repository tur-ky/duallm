#!/bin/bash
# Runs llama-server (or llama-cli) on a GGUF with DualLLM's optimized flags, on this machine's GPUs.
#
#   run-llama-optimized.sh [--raw] [--cli] [--dry-run] MODEL.gguf [llama.cpp arguments...]
#
#   --raw      no optimizations: only the model, port, context size and your own arguments
#   --cli      run llama-cli instead of llama-server
#   --dry-run  print the command and stop
#
# Placement: the first GPU with room for the whole model, else all GPUs, else (MoE models) experts in
# RAM with a VRAM cache, else llama.cpp's own --fit. Your own arguments go last and win.
# Environment: LLAMA_BIN_DIR, CTX (default 65536), PORT (default 8085).

set -euo pipefail

raw=false; cli=false; dry_run=false
while [ $# -gt 0 ]; do
    case "$1" in
        --raw) raw=true ;;
        --cli) cli=true ;;
        --dry-run) dry_run=true ;;
        *) break ;;
    esac
    shift
done
[ $# -gt 0 ] || { sed -n '2,14p' "$0"; exit 2; }
model="$1"; shift
[ -f "$model" ] || { echo "no such model: $model" >&2; exit 1; }

bin_dir="${LLAMA_BIN_DIR:-$HOME/llama.cpp/build-dual/bin}"
ctx="${CTX:-65536}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # same GPU numbers as nvidia-smi

# Reads a uint32 from the GGUF metadata: key text, 4-byte type, then the value. 0 when absent.
header_uint() {
    local file="$1" key="$2" offset
    offset="$(head -c 1048576 "$file" | grep -aobF -- "$key" | head -1 | cut -d: -f1 || true)"
    if [ -z "$offset" ]; then echo 0; return; fi
    od -An -tu4 -j $((offset + ${#key} + 4)) -N4 "$file" | tr -d ' '
}

if $cli; then
    command=("$bin_dir/llama-cli" --model "$model" --ctx-size "$ctx")
else
    command=("$bin_dir/llama-server" --model "$model" --ctx-size "$ctx" --host 127.0.0.1 --port "${PORT:-8085}")
fi

if $raw; then
    echo "raw: llama.cpp defaults, no optimizations"
else
    # Estimate for KV cache and compute buffers: 1.5 GiB plus 1.5 GiB per 64k tokens of context.
    needed=$(( $(stat -Lc %s "$model") / 1048576 + 1536 + 1536 * ctx / 65536 ))
    mapfile -t free < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    total=0; single=""; all=""
    for i in "${!free[@]}"; do
        total=$(( total + free[i] ))
        all="${all:+$all,}CUDA$i"
        if [ -z "$single" ] && [ "$needed" -le "${free[i]}" ]; then single="CUDA$i"; fi
    done

    uses_moe_cache=false
    if [ -n "$single" ]; then
        where="$single"
        command+=(--n-gpu-layers 999 --device "$single")
    elif [ "$needed" -le "$total" ]; then
        # Verified on a dual-GPU PCIe host: -sm tensor gives ~2x prefill and ~1.46x decode over -sm layer.
        where="all GPUs (tensor split)"
        command+=(--n-gpu-layers 999 --device "$all" --split-mode tensor --tensor-split "$(IFS=,; echo "${free[*]}")")
    elif [ "$(header_uint "$model" .expert_count)" -gt 0 ]; then
        uses_moe_cache=true
        where="all GPUs, experts in RAM with a VRAM cache"
        command+=(--n-gpu-layers 999 --device "$all" --cpu-moe --moe-cache-mib $(( total * 50 / 100 )) --moe-cache-cpu-share 0.0)
    else
        where="all GPUs, llama.cpp decides how many layers fit"
        command+=(--device "$all")
    fi
    command+=(--flash-attn on --cache-type-k q8_0 --cache-type-v q4_0 --ubatch-size 1024)
    $cli || command+=(--parallel 1 --cache-reuse 256 --ctx-checkpoints 16 --jinja --metrics)

    # Repeated --spec-type values add up instead of replacing each other, so leave it to the caller's.
    if [[ " $* " != *" --spec-type "* ]]; then
        spec=()
        if ! $uses_moe_cache && [ "$(header_uint "$model" .nextn_predict_layers)" -gt 0 ]; then
            spec=(--spec-type draft-mtp)
        elif ! $uses_moe_cache; then
            width="$(header_uint "$model" .embedding_length)"
            for draft in "$(dirname "$model")"/mtp-*.gguf; do
                [ -f "$draft" ] || continue
                if [ "$(header_uint "$draft" .embedding_length_out)" = "$width" ]; then
                    spec=(--spec-type draft-mtp --model-draft "$draft")
                    break
                fi
            done
        fi
        if [ "${#spec[@]}" -eq 0 ]; then
            spec=(--spec-type ngram-mod)
        fi
        command+=("${spec[@]}")
    fi
    echo "optimized: $where (needs about $needed MiB, $total MiB free)"
fi
command+=("$@")

printf '%q ' "${command[@]}"; echo
$dry_run || exec "${command[@]}"
