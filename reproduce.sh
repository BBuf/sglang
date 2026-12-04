#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_PATH:?local revision db6f6b58c2eb8ea930a557297daee773d705ad75 of kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers}"
: "${RUN_DIR:?empty directory for this single visit}"
: "${CUDA_VISIBLE_DEVICES:?one exclusive B200}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd)
mkdir -p "$RUN_DIR/inputs" "$RUN_DIR/returned"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export K6_HTTP_SCRATCH
K6_HTTP_SCRATCH=$(mktemp -d -p /dev/shm vsr-serving.XXXXXXXX)
export K6_POLL_SECONDS=0.005
unset K6_STAGE_JSON
export K6_SR_INPUT=${K6_SR_INPUT:-384x256}
case "$K6_SR_INPUT" in 384x256|768x512);; *) exit 2;; esac
case "${K6_EXTENTS:-9,33}" in
  9,33) extents=(9 33);;
  9) extents=(9);;
  33) extents=(33);;
  *) echo "K6_EXTENTS must be 9,33, 9 or 33" >&2; exit 2;;
esac
port=${PORT:-30821}
endpoint="http://127.0.0.1:$port"
if [[ "$K6_SR_INPUT" == 384x256 ]]; then
  (cd "$P/inputs" && sha256sum -c SHA256SUMS)
fi
for frames in "${extents[@]}"; do
  if [[ "$K6_SR_INPUT" == 384x256 ]]; then
    cp "$P/inputs/a-$frames.mp4" "$P/inputs/b-$frames.mp4" "$RUN_DIR/inputs/"
  else
    python "$P/replay.py" fixtures "$RUN_DIR/inputs" --frames "$frames"
  fi
done
sglang serve --model-path "$MODEL_PATH" --model-id kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers \
  --backend sglang --num-gpus 1 --master-port "${MASTER_PORT:-28411}" --scheduler-port "${SCHEDULER_PORT:-28412}" \
  --host 127.0.0.1 --port "$port" --output-path "$RUN_DIR/media" --attention-backend fa \
  --component-residency all=resident --enable-torch-compile false --enable-breakable-cuda-graph false \
  --warmup-mode server --warmup-resolutions 384x256 --warmup-num-frames 9 --warmup-steps 4 \
  --warmup-sampling-params '{"quality":"lossless","sr_resolution_scale":2,"sr_tiles_batch_size":1,"sr_tile_min_overlap":0.2,"num_inference_steps":4}' \
  > "$RUN_DIR/service.log" 2>&1 &
pid=$!
cleanup() {
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  rmdir "$K6_HTTP_SCRATCH" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0;i<600;i++)); do
  if curl -fsS "$endpoint/health" >/dev/null 2>&1; then break; fi
  kill -0 "$pid"
  sleep 1
done
curl -fsS "$endpoint/health" >/dev/null
for frames in "${extents[@]}"; do
  python "$P/replay.py" request --endpoint "$endpoint" --video "$RUN_DIR/inputs/a-$frames.mp4" --steps 4 \
    --prompt 'Restore the video.' --out "$RUN_DIR/warm-$frames"
  mkdir "$RUN_DIR/returned/$frames"
  for entry in 00-a 01-b 02-b 03-a; do
    case "$entry" in 00-a|02-b) prompt='Restore the video.';; *) prompt='Restore this source video while preserving its colors, timing, fine details, motion, framing and original soundtrack.';; esac
    python "$P/replay.py" request --endpoint "$endpoint" --video "$RUN_DIR/inputs/${entry:3:1}-$frames.mp4" \
      --steps 4 --prompt "$prompt" --out "$RUN_DIR/returned/$frames/$entry"
  done
done
python "$P/replay.py" request --endpoint "$endpoint" --video "$P/media/teapot-9/input.mp4" \
  --steps 4 --prompt 'Restore the video.' --out "$RUN_DIR/teapot-example"
if [[ -s "$RUN_DIR/inputs/b-33.mp4" ]]; then
  python "$P/replay.py" request --endpoint "$endpoint" --video "$RUN_DIR/inputs/b-33.mp4" \
    --steps 4 --prompt 'Restore without altering the motion.' --out "$RUN_DIR/source-b-33-example"
fi
