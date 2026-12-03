#!/usr/bin/env bash
set -euo pipefail
model=meituan-longcat/LongCat-Image
revision=d2ea50b79a930074c37b9b97ce45e3b2ea8cf4d8
snapshot=$(hf download "$model" --revision "$revision")
# Retain the family directory name used by the native pipeline registry.
mkdir -p ./models
ln -sfnT "$snapshot" ./models/LongCat-Image
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export SGLANG_PROFILE_RECORD_SHAPES=1 SGLANG_PROFILE_WITH_STACK=1
export SGLANG_DIFFUSION_TORCH_PROFILER_DIR="${SGLANG_DIFFUSION_TORCH_PROFILER_DIR:-$PWD/profiles}"
exec sglang serve --model-type diffusion --backend sglang --model-path "$PWD/models/LongCat-Image" \
  --model-id "$model" --host 127.0.0.1 --port 14030 --num-gpus 1 --tp-size 1 --ulysses-degree 1 \
  --disable-conditioning-cache --output-path "" --performance-mode manual --enable-torch-compile false \
  --enable-breakable-cuda-graph false --text-encoder-cpu-offload false --image-encoder-cpu-offload false \
  --vae-cpu-offload false --dit-cpu-offload false --dit-layerwise-offload false
