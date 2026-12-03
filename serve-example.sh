#!/usr/bin/env bash
set -euo pipefail
model=HiDream-ai/HiDream-O1-Image
revision=0b0901d99f200389e138c61946af1185f5f49a13
snapshot=$(hf download "$model" --revision "$revision")
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export SGLANG_TORCH_PROFILER_DIR=${SGLANG_TORCH_PROFILER_DIR:-"$PWD/profiles"}
export SGLANG_PROFILE_WITH_STACK=1 SGLANG_PROFILE_RECORD_SHAPES=1
cpu_set=${B200_CPUSET:-120-143}
exec taskset -c "$cpu_set" sglang serve --model-type diffusion --backend sglang --model-path "$snapshot" --model-id "$model" \
  --pipeline-class-name HiDreamO1ImagePipeline --host 127.0.0.1 --port 14031 \
  --num-gpus 1 --tp-size 1 --disable-conditioning-cache --output-path "" \
  --performance-mode manual --enable-torch-compile false --enable-breakable-cuda-graph false \
  --dit-layerwise-offload false --dit-cpu-offload false --warmup-resolutions 2048x2048 \
  --bcg-text-buckets 11 25 124 \
  --warmup-sampling-params '{"guidance_scale":5.0,"negative_prompt":" ","quality":"lossless"}'
