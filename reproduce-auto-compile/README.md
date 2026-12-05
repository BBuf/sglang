# Reproduce Kandinsky 6 VSR on one B200

The output reference, before-cleanup and final source SHAs are `3bf0295dc495862fadf1954e1dae5b6d81735c3c`, `0286299fe1690a486954932616e74e29cf4dd8c3` and `715d4bb4e0da5e0af135db81b0c10dee20f80970`. The final commit has the before-cleanup commit as its parent. Obtain all three trees from the PR branch (or its GitHub pull ref). Keep the evidence directory separate from these checkouts.

Use an NVIDIA B200 with SM100, Linux, an SGLang CUDA 13 diffusion environment, Python 3.12, Git, Hugging Face CLI, curl, GNU coreutils, Linux util-linux (taskset/setsid), FFmpeg and ffprobe with H.264 and AAC support. The measured shared image used driver 580.173.02 and PyTorch 2.14.1+cu130; see `environment.json` for the recorded distribution versions. The `_diffusers_version` field in model_index.json describes the checkpoint export. An SGLang environment can be installed from `python/[diffusion]` in the chosen source tree using a CUDA-compatible PyTorch wheel. Install the dependencies once before timing.

Download the exact weights and verify them once before any startup or latency measurements. The nine listed files include all three learned-weight components and all six configs.

```sh
hf download kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers --revision db6f6b58c2eb8ea930a557297daee773d705ad75 --local-dir /data/k6
(cd /data/k6 && sha256sum --check /absolute/path/to/this/package/model-SHA256SUMS)
```

Choose an otherwise idle GPU with its 12 local permitted CPU cores from `nvidia-smi topo -m` and the container cpuset. The measured run used physical ordinal 1 with PCI bus ordering and CPUs 48–59; substitute the equivalent on your machine. The output, client and server share a host (input videos are passed using an absolute local path). Warmup consumes real captionless clip A, nine frames and four steps, through the native SGLang warmup sampling JSON. The server omits the attention-backend override for automatic selection. On the measured B200 the model selected dynamic cuDNN SDPA, used torch.compile, and disabled BCG. Use one persistent writable compile cache for all source trees/visits. In the original run SGLang redirected a temporary client path to its persistent default compile-cache root; the script sets a persistent root explicitly and verifies the effective worker log. The reported readiness includes native warmup and the state of a shared cache; cold compilation on another machine may take longer.

```sh
export MODEL_PATH=/data/k6 CUDA_VISIBLE_DEVICES=1 SGLANG_SRC=/path/to/checked-out/sglang
export EXPECTED_HEAD=$(git -C "$SGLANG_SRC" rev-parse HEAD)
export K6_COMPILER_CACHE=/persistent/benchmark/k6-compile
RUN_DIR=/data/results/new-clock K6_EXTENTS=9,33 taskset -c 48-59 ./reproduce.sh
RUN_DIR=/data/results/new-outputs K6_VISIT=outputs taskset -c 48-59 ./reproduce.sh
```

The clock sequence is 9A warm, then 9A/B/B/A, followed by 33A warm and 33A/B/B/A. The timed prompts alternate short/long independently of clip identity. `K6_EXTENTS=33` retains the 9-frame prefix; score the four timed 33-frame requests. `K6_EXTENTS=9` ends after five requests. The public samples use a separate non-timing sequence (9A, 9B, 33A, 33B, 9A). Its first 9A and fourth request, 33B, supply the two potential video panels. Use the same position when comparing output SHA, decoded frames, PCM or timestamps.

Each request record contains the monotonic elapsed milliseconds from before POST /v1/videos through job status completion, GET /content and writing all returned MP4 bytes to CPU tmpfs. Polling uses 5 ms in the clock and 50 ms for the video examples. Hashing, copying from tmpfs to permanent output and ffprobe follow the timed boundary. The main, pre and final sequences use a fresh server each time. Calibration order is main/main, pre/pre, head/head, then main/pre/head, head/pre/main, pre/head/main, main/head/pre. Keep the recorded startup and the per-shape warm visits separate from the timed requests. The public measurements file contains each original service in chronological order, with its source SHA, startup, warm request and four client latencies per extent. To run the whole 18-service cohort, set `MAIN_SRC`, `PRE_SRC`, `HEAD_SRC` and a new `RESULTS_ROOT`, then invoke `taskset -c 48-59 ./run-series.sh` with the same GPU, weights and cache environment as above.
