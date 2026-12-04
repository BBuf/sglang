#!/usr/bin/env bash
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
role=${1:?use eager, generation-only, edit-only, dual, or before-cleanup}
SGLANG_TREE=${SGLANG_TREE:?set this to the checkout for this role}
MODEL_PATH=${MODEL_PATH:?set this to the frozen FLUX.2-klein-4B checkpoint}
port=${PORT:-19938};mask=${CPU_MASK:-60-71}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU_ORDINAL:-0}
export PYTHONPATH="$SGLANG_TREE/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 FLASHINFER_DISABLE_VERSION_CHECK=1
case "$role" in
 eager|generation-only|edit-only) key=main;;
 dual) key=head;;
 before-cleanup) key=pre;;
 *) exit 2;;
esac
sha=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$D/registration.json" "$key")
[[ $(git -C "$SGLANG_TREE" rev-parse HEAD) = "$sha" ]]
git -C "$SGLANG_TREE" diff --quiet HEAD -- python/sglang
python -c 'import pathlib,sglang,sys;assert pathlib.Path(sglang.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve()/"python")' "$SGLANG_TREE"
opts=(--backend sglang --host 127.0.0.1 --port "$port" --scheduler-port "$((port+611))" --model-id black-forest-labs/FLUX.2-klein-4B --model-path "$MODEL_PATH" --output-path '' --num-gpus 1 --cfg-parallel-size 1 --tp-size 1 --sp-degree 1 --ulysses-degree 1 --ring-degree 1 --dit-layerwise-offload false --dit-cpu-offload false --text-encoder-cpu-offload false --vae-cpu-offload false)
if [[ $role == eager ]];then
 opts+=(--enable-breakable-cuda-graph false --enable-torch-compile false)
else
 profile() {
   python - "$D" "$1" <<'PYCONFIG'
import json,sys
from pathlib import Path
d=Path(sys.argv[1]);reg=json.loads((d/'registration.json').read_text());edit=sys.argv[2]=='edit'
cfg=dict(height=512,width=512,quality='lossless',num_outputs_per_prompt=1,num_inference_steps=4,guidance_scale=1.0,seed=1234,generator_device='cpu',prompt=reg['prompts']['edit_short' if edit else 'gen_short'])
if edit:cfg['image_path']=[str(d/'inputs/a.png')]
print(json.dumps(cfg))
PYCONFIG
 }
 primary=gen;if [[ $role == edit-only ]];then primary=edit;fi
 opts+=(--enable-breakable-cuda-graph true --warmup-mode server --warmup-resolutions 512x512 --bcg-text-buckets 512 --warmup-steps 4 --warmup-sampling-params "$(profile "$primary")")
 if [[ $role == dual || $role == before-cleanup ]];then opts+=(--bcg-extra-warmup-sampling-params "$(profile edit)");fi
fi
exec taskset -c "$mask" sglang serve "${opts[@]}"
