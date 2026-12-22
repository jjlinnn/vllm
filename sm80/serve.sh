#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

usage() {
    echo 'Usage: MODEL=/path/to/checkpoint bash sm80/serve.sh [stock|mqa|compact|mhc|marlin|full] [--print]' >&2
    exit 2
}

[[ $# -le 2 && ( $# -lt 2 || $2 == --print ) ]] || usage
mode=${1:-stock}
case "$mode" in
    stock) ops='' ;;
    mqa|compact|mhc|marlin) ops="\"$mode\"" ;;
    full) ops='"compact","mqa","mhc","marlin"' ;;
    *) usage ;;
esac

: "${MODEL:?Set MODEL to a local DeepSeek-V4.1-Flash-1214 checkpoint}"
args=(
    serve "$MODEL" --host 127.0.0.1 --port "${PORT:-18005}" --served-model-name ds41
    --tensor-parallel-size 8 --distributed-executor-backend mp --dtype bfloat16
    --max-model-len 1048576 --max-num-seqs 8
    --enable-chunked-prefill --max-num-batched-tokens 4096
    --gpu-memory-utilization 0.85 --engram-config '{"cpu_offload":true}'
    --no-enable-prefix-caching
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8],"prefill_cudagraph_capture_token_sizes":[]}'
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":false,"enable_adaptive_verification":false}'
    --attention-config '{"indexer_sparse_logits":false}'
    --tokenizer-mode deepseek_v41 --enable-auto-tool-choice
    --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
)
if [[ -n "$ops" ]]; then
    args+=(--additional-config "{\"sm80_prefill\":[$ops]}")
fi
if [[ ${2:-} == --print ]]; then
    export LC_ALL=C
    printf '%q ' vllm "${args[@]}"
    printf '\n'
    exit 0
fi
if [[ ! -f "$MODEL/config.json" ]]; then
    echo 'MODEL must contain config.json' >&2
    exit 2
fi
exec vllm "${args[@]}"
