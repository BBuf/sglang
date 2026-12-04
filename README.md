# Kandinsky 6 video super-resolution

Reuse conditioning at each decoder resolution. The native SGLang service takes an uploaded or local input video and doubles its spatial dimensions with the Euler checkpoint. The benchmark sends individual 384×256 videos at 24 fps and saves the generated 768×512 MP4, including audio.

| Role | SGLang commit |
| --- | --- |
| Main | `3bf0295dc495862fadf1954e1dae5b6d81735c3c` |
| Before cleanup | `ec46dd20e63767d5c0883543c4eb7c57ce91e273` |
| Final | `be3b822c0ccfb09d7706811d3663a724cc3c5d68` |

## Reproduce a visit

Use the checkpoint `kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers` at revision `db6f6b58c2eb8ea930a557297daee773d705ad75`, an exclusive NVIDIA B200 and its NUMA-local CPU cores. The measured environment uses PyTorch 2.14.1+cu130. Start with a new output directory for each fresh service. Give the checkout for that service precedence on `PYTHONPATH`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$CHECKOUT/python" MODEL_PATH="$WEIGHTS" \
    RUN_DIR="$EVIDENCE/visit-01" taskset -c "$LOCAL_CPUS" bash reproduce.sh
```

The server warms 9 frames at the registered tile shape. The client first sends a complete 9-frame warm request, then four measured requests in A/B/B/A clip order. It repeats the sequence at 33 frames in the same service. Seed 42, scale 2, tile batch 1, overlap 0.2, four Euler steps, eager execution and resident components are fixed. `K6_EXTENTS=9` selects the original single-extent screening protocol. HTTP wall time starts before request submission and ends after the MP4 has been written to a local tmpfs file. Each request folder also includes the submission, job completion, stream metadata, input/output hashes and its real MP4.

The `inputs` directory contains the exact four source videos shared by all service visits, with their SHA-256 digests. A is a synthetic test pattern with a 440 Hz audio tone. B uses color bars and a 660 Hz tone. To regenerate equivalent input signals with a local FFmpeg build, run `python replay.py fixtures generated --frames 9` and repeat at 33 frames. The service accepts the alternating prompts in the requests; this video restoration model conditions on source video. Compare baseline and final renders with the bundled verifier.

```bash
python compare_media.py "$MAIN/returned/9/00-a/generated.mp4" \
    "$FINAL/returned/9/00-a/generated.mp4" --out compare-9.json
python compare_media.py "$MAIN/returned/33/01-b/generated.mp4" \
    "$FINAL/returned/33/01-b/generated.mp4" --out compare-33.json
```

## Native serving examples

The reproducible teapot animation is bundled as `media/teapot-9/input.mp4`. The 33-frame example uses source B from the fixture generator. Both examples run after the measurement block. Each `media/*/outputs/timeline.json` records frame numbers, display times and original native output hashes. Within each side-by-side image and video the left is main and the right is final. The side-by-side video carries the original soundtrack. These media files belong with the benchmark evidence.
