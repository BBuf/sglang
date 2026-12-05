#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_PATH:?local revision db6f6b58c2eb8ea930a557297daee773d705ad75 of kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers}"
: "${RUN_DIR:?empty directory for this single visit}"
: "${CUDA_VISIBLE_DEVICES:?one exclusive B200}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
P=$(cd "$(dirname "$0")" && pwd)
if [[ -e "$RUN_DIR" ]]; then echo "RUN_DIR must be new" >&2; exit 2; fi
mkdir -p "$RUN_DIR"
RUN_DIR=$(cd "$RUN_DIR" && pwd)
mkdir -p "$RUN_DIR/inputs" "$RUN_DIR/returned"
: "${SGLANG_SRC:?absolute path to the measured SGLang checkout}"
: "${EXPECTED_HEAD:?full source commit for this visit}"
git -C "$SGLANG_SRC" diff --quiet HEAD --
[[ "$(git -C "$SGLANG_SRC" rev-parse HEAD)" == "$EXPECTED_HEAD" ]]
case "$EXPECTED_HEAD" in 3bf0295dc495862fadf1954e1dae5b6d81735c3c|0286299fe1690a486954932616e74e29cf4dd8c3|715d4bb4e0da5e0af135db81b0c10dee20f80970) ;; *) echo "Unmeasured source" >&2; exit 2;; esac
export PYTHONPATH="$(cd "$SGLANG_SRC/python" && pwd)"
unset PYTHONHOME K6_STAGE_JSON B200_BCG_AUDIT_DIR B200_BCG_AUDIT_PROBES K6_RAW_DIGESTS K6_AFF_PROOF SGLANG_CACHE_DIT_ENABLED
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 FLASHINFER_DISABLE_VERSION_CHECK=1
python - "$EXPECTED_HEAD" <<'PYMETA'
import importlib.util, json, os, sys
from pathlib import Path
source = Path(os.environ["PYTHONPATH"]).resolve()
origin = Path(importlib.util.find_spec("sglang").origin).resolve()
assert origin.is_relative_to(source), (source, origin)
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) == 12, f"Pin this script with taskset to 12 GPU-local allowed CPUs; got {cpus}"
print(json.dumps({"source": sys.argv[1], "imported": str(origin), "cpu_affinity": cpus}))
PYMETA
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export K6_HTTP_SCRATCH
K6_HTTP_SCRATCH=$(mktemp -d -p /dev/shm vsr-serving.XXXXXXXX)
export K6_POLL_SECONDS=0.005
: "${K6_COMPILER_CACHE:?an isolated writable directory shared by measured services}"
mkdir -p "$K6_COMPILER_CACHE"
K6_COMPILER_CACHE=$(cd "$K6_COMPILER_CACHE" && pwd)
export SGLANG_DIFFUSION_CACHE_ROOT="$K6_COMPILER_CACHE"
export TORCHINDUCTOR_CACHE_DIR="$K6_COMPILER_CACHE/torch_compile_cache/inductor" TRITON_CACHE_DIR="$K6_COMPILER_CACHE/torch_compile_cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4 MAX_JOBS=4 TORCH_LOGS=recompiles
unset K6_STAGE_JSON
export K6_SR_INPUT=384x256
case "${K6_EXTENTS:-9,33}" in
  9,33) extents=(9 33);;
  9) extents=(9);;
  33) extents=(9 33);;
  *) echo "K6_EXTENTS must be 9,33, 9 or 33" >&2; exit 2;;
esac
port=${PORT:-30821}
endpoint="http://127.0.0.1:$port"
(cd "$P/inputs" && sha256sum -c SHA256SUMS)
for frames in "${extents[@]}"; do
  cp "$P/inputs/a-$frames.mp4" "$P/inputs/b-$frames.mp4" "$RUN_DIR/inputs/"
done
# Use the same Python interpreter and checkout as the serving console entry point.
gpu_name=$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=name --format=csv,noheader)
[[ "$gpu_name" == *B200* ]]
if curl -fsS --max-time 2 "$endpoint/health" >/dev/null 2>&1; then echo "Port is already serving" >&2; exit 2; fi
start_ns=$(date +%s%N)
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,memory.used,utilization.gpu,clocks.current.sm --format=csv -lms 100 > "$RUN_DIR/nvml.csv" &
sampler_pid=$!
setsid python -c 'from sglang.cli.main import main; main()' serve --model-path "$MODEL_PATH" --model-id kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers \
  --backend sglang --num-gpus 1 --master-port "${MASTER_PORT:-28411}" --scheduler-port "${SCHEDULER_PORT:-28412}" \
  --host 127.0.0.1 --port "$port" --output-path "$RUN_DIR/media" \
  --component-residency all=resident --enable-torch-compile true --enable-breakable-cuda-graph false \
  --warmup-mode server --warmup-resolutions 384x256 --warmup-num-frames 9 --warmup-steps 4 \
  --warmup-sampling-params "$(python -c 'import json,sys;print(json.dumps(dict(quality="lossless",sr_resolution_scale=2,sr_tiles_batch_size=1,sr_tile_min_overlap=.2,num_inference_steps=4,video_path=sys.argv[1])))' "$P/inputs/a-9.mp4")" \
  > "$RUN_DIR/service.log" 2>&1 &
pid=$!
cleanup() {
  kill -TERM -- "-$pid" 2>/dev/null || true
  kill "$sampler_pid" 2>/dev/null || true
  wait "$sampler_pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  rmdir "$K6_HTTP_SCRATCH" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0;i<900;i++)); do
  if curl -fsS "$endpoint/health" >/dev/null 2>&1; then break; fi
  kill -0 "$pid"
  sleep 1
done
curl -fsS "$endpoint/health" >/dev/null
end_ns=$(date +%s%N)
python -c 'import json,sys; print(json.dumps({"startup_s":(int(sys.argv[2])-int(sys.argv[1]))/1e9}))' "$start_ns" "$end_ns" > "$RUN_DIR/startup.json"
grep -F -- "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR=$TRITON_CACHE_DIR" "$RUN_DIR/service.log" >/dev/null
grep -F -- "dynamic_cudnn_sdpa attention backend" "$RUN_DIR/service.log" >/dev/null
if [[ "${K6_VISIT:-clock}" == outputs ]]; then
  # The original four-step functional sequence has a different HTTP history from the time series.
  export K6_POLL_SECONDS=.05
  for row in 0:9:a 1:9:b 2:33:a 3:33:b 4:9:a; do
    IFS=: read -r pos frames clip <<< "$row"
    prompt='Restore the video.'
    if [[ "$clip" == b ]]; then
      prompt='Restore this source video while preserving its colors, timing, fine details, motion, framing and original soundtrack.'
    fi
    python "$P/replay.py" request --endpoint "$endpoint" --video "$P/inputs/$clip-$frames.mp4" --steps 4 \
      --prompt "$prompt" --out "$RUN_DIR/full-$pos-$frames-$clip"
  done
  exit 0
fi
[[ "${K6_VISIT:-clock}" == clock ]]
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
