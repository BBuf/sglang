#!/usr/bin/env bash
set -euo pipefail
: "${WEIGHTS:?path to Efficient-Large-Model/SANA-Video_2B_480p_diffusers snapshot db5f398b13ca086d09a50ce156c20527773841b1}"
: "${CHECKOUT:?path to the exact SGLang main or PR head worktree}"
: "${SHA:?full commit of CHECKOUT}"
: "${OUTPUT:?new tmpfs work directory for this server}"
: "${CUDA_VISIBLE_DEVICES:?one physical B200 index}"
[[ $(git -C "$CHECKOUT" rev-parse HEAD) == "$SHA" ]]
git -C "$CHECKOUT" diff --quiet HEAD -- python/sglang
mkdir -p "$OUTPUT"
export PYTHONPATH="$CHECKOUT/python" CUDA_DEVICE_ORDER=PCI_BUS_ID
flags=(--enable-torch-compile false)
case "${MODE:-eager}" in
   eager) flags+=(--enable-breakable-cuda-graph false) ;;
   graph) flags+=(--enable-breakable-cuda-graph true --bcg-text-buckets 300 --warmup-mode server --warmup-resolutions 832x480 --warmup-num-frames 81 --warmup-sampling-params '{"quality":"lossless","guidance_scale":6.0,"negative_prompt":"blurry, low quality, temporal artifacts"}') ;;
   *) exit 2 ;;
esac
if [[ -n ${PROFILE_KEY_FILE:-} ]]; then
    [[ -s $PROFILE_KEY_FILE && ${MODE:-eager} == eager ]]
    flags+=(--admin-api-key "$(< "$PROFILE_KEY_FILE")")
    export SGLANG_TORCH_PROFILER_DIR="$OUTPUT/profiler"
fi
exec sglang serve --model-path "$WEIGHTS" --model-id Efficient-Large-Model/SANA-Video_2B_480p_diffusers --backend sglang --host 127.0.0.1 --port 37400 --scheduler-port 38011 --master-port 37903 --output-path "$OUTPUT" --num-gpus 1 --cfg-parallel-size 1 --tp-size 1 --sp-degree 1 --ulysses-degree 1 --ring-degree 1 --dit-layerwise-offload false --dit-cpu-offload false --text-encoder-cpu-offload false --vae-cpu-offload false "${flags[@]}"
