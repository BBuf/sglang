# SenseNova-U1.5 high-quality image generation

This client measures sequential, single-image HTTP requests to an existing native SGLang server. It requires Python 3.10+, requests and Pillow. It never starts, changes or stops the server. Use a dedicated machine and the same idle GPU, CPU allocation, software versions, shared model cache and output filesystem throughout. Run both revisions with the same BF16 model and default attention and precision settings.

Use a local snapshot of **sensenova/SenseNova-U1.5-8B-MoT** at `9feeeab8a2792514d109cd34589342a2cc1d4ab2`. Check out the baseline `9759145300115c5da65c24d0e8b9f43afbf5c413` or the exact PR commit listed in the benchmark table. Run from that checkout in its activated SGLang environment. Set `MODEL` to the snapshot directory and `GPU` to the index of the same verified idle device for all visits. Ensure `sglang` and Python use that checkout. Keep FlashInfer version checks enabled, as in the pinned checkout. Retain the server log and record the software versions, GPU, startup time and sampled peak memory separately.

| Experiment | A | B |
| --- | --- | --- |
| Graph gain on the PR | PR commit, `eager` | Same PR commit, `paired` |
| Same flags across revisions | Baseline, `main-warm` | PR commit, `paired` |

Use separate runs for the two experiments. The baseline accepts the graph flag and runs the server warmup but has no high-quality capture. Treat it as a warmed eager control. In `paired` mode, positive and negative CFG branches share work within one generation step. There is still just one output and one request at a time.

## Run one visit

In the first terminal, choose `MODE`, a fresh `LOG` and an idle GPU. Recheck the GPU before and after each launch. The following example uses the PR checkout. Both graph modes get the same short prompt and warmup JSON. The server uses all 50 steps for BCG even with `--warmup-steps 3`. Keep the full warmup settings.

~~~bash
set -euo pipefail
MODE=paired
PORT=30000
LOG=visit.log
test ! -e "$LOG"
export PYTHONPATH="$PWD/python"
helper=python/sglang/multimodal_gen/.claude/skills/sglang-diffusion-benchmark-profile/scripts/diffusion_skill_env.py
python "$helper" check-write-access
python "$helper" print-idle-gpus --count 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 SGLANG_DIFFUSION_SYNC_STAGE_PROFILING=0
unset FLASHINFER_DISABLE_VERSION_CHECK
case "$MODE" in
    eager) graph=false; warmup=off; extra=(--enable-batching-metrics) ;;
    paired|main-warm)
        graph=true
        warmup=server
        extra=(--enable-batching-metrics --warmup-resolutions 512x512 --warmup-steps 3 --warmup-sampling-params
               '{"num_inference_steps": 50, "quality": "high", "prompt": "A red ceramic teapot on a blue linen tablecloth.", "guidance_scale": 4.0, "seed": 1729, "num_outputs_per_prompt": 1}')
        ;;
    *) exit 2 ;;
esac
sglang serve --model-type diffusion --model-path "$MODEL" \
  --model-id sensenova/SenseNova-U1.5-8B-MoT --pipeline-class-name SenseNovaU1Pipeline \
  --backend sglang --num-gpus 1 --component-residency all=resident \
  --tp-size 1 --ulysses-degree 1 --ring-degree 1 --enable-cfg-parallel false \
  --warmup-mode "$warmup" --enable-torch-compile false \
  --enable-breakable-cuda-graph "$graph" --output-path "" \
  --batching-mode opt-in --batching-max-size 1 --batching-delay-ms 0 \
  "${extra[@]}" --host 127.0.0.1 --port "$PORT" \
  > "$LOG" 2>&1
~~~

Wait for `/health` to return 200. In a second terminal in the same checkout, supply the matching mode, port and log. Use a new directory for every launch. The revision is a caller-supplied label. Confirm it against the server checkout. Stop the server after each visit.

~~~bash
python high.py visit smoke --mode paired --revision "$(git rev-parse HEAD)" --log visit.log --port 30000
~~~

## Compare launches

For each experiment start **ten fresh servers**, one at a time. Use `AA ABBA BAAB` in that order. Begin with two A visits. After those two visits, the first command below reports the observed noise. Pass all ten directories in chronological order for the full comparison. The standalone paired example above is separate from this sequence.

~~~bash
python high.py compare v01 v02
python high.py compare v01 v02 v03 v04 v05 v06 v07 v08 v09 v10
~~~

- Each visit sends short, long, short, long, short, long with one new HTTP session per POST. The first two requests prime the server. Keep their outputs and exclude them from steady timing. Both prompts use 512×512, 50 steps, CFG 4, CUDA seed 1729, high quality and PNG compression level 0.
- Timings are in seconds. HTTP ends when the response body arrives. Saved latency includes JSON parsing, base64 decoding and the PNG write. Pixel checks and log reads follow the write. Throughput divides steady image count by the sum of per-visit spans from first steady send through last write, including client work between requests. Percentiles use linear interpolation at `(n−1)q`.
- Exclude AA from the performance comparison. The noise bound is the largest absolute AA difference in saved sums divided by the smaller sum, across all measured images and each prompt separately. Gain is `1 − sum(B)/sum(A)` and speedup is `sum(A)/sum(B)`. The timing screen requires at least 1.5% pooled saved gain. Pooled and both block gains must exceed noise. Both prompts and all four adjacent pairs must improve.
- The client checks native server logs, the expected warmup capture signature and repeated PNG and RGB hashes. A warmup capture alone cannot establish serving replay. Use an independent instrumented run to match per-step graph launches and live CFG branches to real requests. Keep synchronized stage measurements and profiling out of these timings. Compare matching images across revisions and against a fixed reference, including mean and worst-case quality metrics and visual review. For the RGB screen, check SSIM ≥ 0.95, PSNR ≥ 28 dB and mean absolute error ≤ 8 on every matched image. A positive timing screen alone does not establish image quality or replay.

