#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_PATH:?set MODEL_PATH to the pinned FLUX.2-klein-4B snapshot}"
: "${SGLANG_TREE:?set SGLANG_TREE to the checkout to test}"
export PYTHONPATH="$SGLANG_TREE/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ORDINAL:-0}"
exec sglang serve \
  --backend sglang --model-path "$MODEL_PATH" --model-id black-forest-labs/FLUX.2-klein-4B \
  --num-gpus 1 --host 127.0.0.1 --port "${PORT:-30000}" --output-path '' \
  --dit-layerwise-offload false --dit-cpu-offload false \
  --text-encoder-cpu-offload false --vae-cpu-offload false \
  --enable-breakable-cuda-graph true --warmup-resolutions 1024x1024 512x512 \
  --bcg-text-buckets 512
