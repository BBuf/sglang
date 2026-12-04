# Kandinsky 6 VSR CPU video writer pixel conversion

This directory contains reproducible SGLang serving evidence for cpu video writer pixel conversion. The native Euler super-resolution requests submit 384×256, 24 fps source clips and return 768×512 video with audio.

| Revision | SGLang commit |
| --- | --- |
| main | `3bf0295dc495862fadf1954e1dae5b6d81735c3c` |
| before cleanup | `97f2b70273ad89f81db6dd68f2049051fea33d62` |
| final head | `0f1bf9b6c46a0b2127fc3ddf074d926f79c37d88` |

## Reproduce a visit

Use the checkpoint `kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers` at revision `db6f6b58c2eb8ea930a557297daee773d705ad75`, an exclusive NVIDIA B200 and its NUMA-local CPU cores. The measured environment uses PyTorch 2.14.1+cu130. Start with a new output directory for each fresh service. Give the checkout for that service precedence on `PYTHONPATH`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$CHECKOUT/python" MODEL_PATH="$WEIGHTS" \
    RUN_DIR="$EVIDENCE/visit-01" taskset -c "$LOCAL_CPUS" bash reproduce.sh
```

The server warms 9 frames at the registered tile shape. The client first sends a complete 9-frame warm request, then four measured requests in A/B/B/A clip order. It repeats the sequence at 33 frames in the same service. Seed 42, scale 2, tile batch 1, overlap 0.2, four Euler steps, eager execution and resident components are fixed. `K6_EXTENTS=9` selects a single-extent run. HTTP wall time starts before request submission and ends after the MP4 has been written to a local tmpfs file. Each request folder also includes the submission, job completion, stream metadata, input/output hashes and its real MP4.

The `inputs` directory contains the exact four source videos shared by all service visits, with their SHA-256 digests. A is a synthetic test pattern with a 440 Hz audio tone. B uses color bars and a 660 Hz tone. To regenerate equivalent input signals with a local FFmpeg build, run `python replay.py fixtures generated --frames 9` and repeat at 33 frames. The service accepts the alternating prompts. This restoration model conditions on the source video. Compare baseline and final renders with the bundled verifier.

```bash
python compare_media.py "$MAIN/returned/9/00-a/generated.mp4" \
    "$FINAL/returned/9/00-a/generated.mp4" --out compare-9.json
python compare_media.py "$MAIN/returned/33/01-b/generated.mp4" \
    "$FINAL/returned/33/01-b/generated.mp4" --out compare-33.json
```


The dated samples in `observations` record exact request IDs, worker and HTTP timings, cleanup controls and warmed rank-profile attribution. The two timelines under `media` use the matching first, middle and final frames of the actual main and head outputs. The two individual MP4 files are the original HTTP response bodies. The H.264 side-by-side comparison re-encodes the panels and keeps the original main audio.
