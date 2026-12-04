#!/usr/bin/env bash
set -euo pipefail
role=${1:?use eager, b1, b2, high, or mixed}
: "${MODEL_PATH:?point MODEL_PATH at the e7b7dc27 pinned Klein-4B snapshot}"
common=(serve --model-path "$MODEL_PATH" --model-id black-forest-labs/FLUX.2-klein-4B --backend sglang --host 127.0.0.1 --port 19711 --scheduler-port 20322 --output-path '' --num-gpus 1 --cfg-parallel-size 1 --tp-size 1 --sp-degree 1 --ulysses-degree 1 --ring-degree 1 --dit-layerwise-offload false --dit-cpu-offload false --text-encoder-cpu-offload false --vae-cpu-offload false)
if [[ $role == eager ]];then
  exec sglang "${common[@]}" --enable-breakable-cuda-graph false --enable-torch-compile false
fi
quality=lossless
batch=1
case "$role" in
  b1|mixed) ;;
  b2) batch=2 ;;
  high) quality=high ;;
  *) exit 2 ;;
esac
warm=$(printf '{"quality":"%s","num_outputs_per_prompt":%d,"num_inference_steps":4,"guidance_scale":1.0}' "$quality" "$batch")
flags=(--enable-breakable-cuda-graph true --warmup-mode server --warmup-resolutions 512x512 --bcg-text-buckets 512 --warmup-steps 4 --warmup-sampling-params "$warm")
if [[ $role == mixed ]];then
  flags+=(--bcg-extra-warmup-sampling-params '{"quality":"lossless","num_outputs_per_prompt":2}' '{"quality":"high","num_outputs_per_prompt":1}')
fi
exec sglang "${common[@]}" "${flags[@]}"
