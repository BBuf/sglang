# SenseNova-U1.5 prefix graphs in SGLang

`prefix.py` starts a fresh local SGLang server, sends six sequential HTTP requests, saves the PNGs and stops that server. Run one visit at a time. Each group uses ten visits on the same idle GPU. The four primary groups require only the baseline and PR checkouts.

## Setup

Use two clean Git checkouts and a local BF16 snapshot of **sensenova/SenseNova-U1.5-8B-MoT**. Verify these revisions before starting.

| Variable | Revision |
| --- | --- |
| `MAIN_DIR` | `9759145300115c5da65c24d0e8b9f43afbf5c413` |
| `HEAD_DIR` | `e4ddaea4940cb359096c9e0ec562d9a09049cf2a` |
| `MODEL` | `9feeeab8a2792514d109cd34589342a2cc1d4ab2` |

Use Linux, Python 3.10+ and one activated SGLang environment with `sglang` beside its Python executable. Reference versions were PyTorch 2.15.0+cu134, Transformers 5.19.0, Triton 3.9.0, FlashInfer 0.7.6.post1, requests 2.34.2, Pillow 11.3.0 and nvidia-ml-py 13.620.70. Keep FlashInfer version checks enabled. Use the same model directory, compiler caches, CPU affinity and output filesystem throughout. The reference setup used one NVIDIA RTX PRO 6000 Blackwell Server Edition with 96 GB, 32 logical CPUs and four OpenMP threads.

Choose a dedicated GPU whose physical index agrees across CUDA PCI order, NVML and `nvidia-smi`. The script expects zero used MiB and zero utilization from `nvidia-smi`, no compute users before or after a visit, and a visible server and worker during requests. Use a shared PID namespace with access to their Linux process information. Keep port 34721 free or specify the same `--port` on every visit. Disable external profiling and avoid other client traffic.

## Experiments

| Group | A | B | Purpose |
| --- | --- | --- | --- |
| `baseline` | Main SL | PR SL | Same graph settings across revisions |
| `net` | PR off | PR SL | Graph gain on the PR |
| `eager` | Main off | PR off | Eager control |
| `default` | Main S | PR S | Uncaptured long prefix control |
| `pre` | Main SL | Prototype SL | Optional original implementation |
| `clean` | Prototype SL | PR SL | Optional cleanup control |

**SL** enables breakable CUDA graphs and warms both exact prompts, short first and long via `--bcg-extra-warmup-sampling-params`. **S** uses the short warmup only. Both pass `--warmup-steps 3` and full warmup JSON specifying 50 steps. The server must log 50 steps for each warmup. **Off** disables graphs and server warmup. All three use the same client primes. The server uses `SenseNovaU1Pipeline`, all components resident, default precision and attention settings, one GPU, no compilation and no CFG parallelism.

## Run

Set the paths and idle GPU index in Bash. Run from the directory containing `prefix.py`. A single `--visit 1` starts and stops the first server. The loop below runs all ten visits per group in **AA ABBA BAAB** order. Use a fresh results directory and preserve failed visits separately. The script refuses to overwrite an existing visit.

~~~bash
set -euo pipefail
export MAIN_DIR="$PWD/main" HEAD_DIR="$PWD/pr" MODEL="$PWD/model"
GPU=0
RESULTS="$PWD/results"
run_group() {
    local group="$1" i
    for i in 1 2 3 4 5 6 7 8 9 10; do
        python prefix.py "$group" "$RESULTS" --gpu "$GPU" --visit "$i"
        if [[ "$i" == 2 ]]; then
            python prefix.py "$group" "$RESULTS" --aa > "$RESULTS/$group/aa.json"
        fi
    done
    python prefix.py "$group" "$RESULTS" --compare > "$RESULTS/$group/comparison.json"
}
for group in baseline net eager default; do
    run_group "$group"
done
~~~

For the two optional groups, set `PRE_DIR` to a clean checkout of `248f770a8eece5545f74fafd5f80003226ddada5`. Alternatively, use a separate clean baseline checkout and apply the supplied prototype patch there. The client checks both changed runtime file hashes in the patch case. Skip both groups if neither source is available.

~~~bash
export PRE_DIR="$PWD/prototype"
# Only for the separate baseline checkout with the prototype patch
# git -C "$PRE_DIR" apply --check "$PATCH"
# git -C "$PRE_DIR" apply "$PATCH"
run_group pre
run_group clean
~~~

## Measurements

- Each visit sends short, long, short, long, short, long to `/v1/images/generations` with a fresh HTTP session per request. Prompt strings, warmup JSON and all launch flags are in `prefix.py`. Each request asks for one 512×512 lossless PNG at compression level 0, 50 steps, CFG 4 and CUDA seed 1729. Dynamic batching is disabled. Keep both prime images and exclude their latencies from steady measurements.
- HTTP time ends when the full response arrives. Saved time also includes JSON parsing, base64 decoding and writing the PNG without an explicit disk flush. Hash and pixel checks follow the write. Throughput divides steady image count by the sum of visit durations from third request send to sixth PNG write, including client work between requests. Times are in seconds. Percentiles use linear interpolation at `(n−1)q`.
- Startup to liveness and health, rounded server warmup times and client primes are reported separately. A background thread samples NVML memory about every 100 ms and compute PIDs every other sample. Peak bytes include driver reservations and give a sampled lower bound. Inspect `launch.json`, `server.log`, request and response records, `memory.json` and `out/` within each numbered visit.
- AA measures noise separately. Use the largest absolute difference between saved-time sums divided by the smaller sum, across pooled, short and long requests. The remaining eight visits provide 16 steady observations per arm. Gain is `1 − sum(B)/sum(A)` and speedup is `sum(A)/sum(B)`. The gain screen requires ≥1.5% pooled saved gain, pooled and both block gains above AA noise, and positive gains on each prompt and all four adjacent A/B pairs. Eager and cleanup check for regressions within AA noise. The S-only group is a control. Read `criteria` and `timing_screen` in each comparison. A successful command means the input records passed validation.
- The comparison rechecks exact PNG and decoded RGB hashes for each prompt across every visit. The baseline graph covers 43 denoising segments. The PR adds single-segment prefix graphs for lengths 263 and 9, plus 332 with SL. S-only warmup on the PR should log a one-time signature miss on the first long prime. The log alone cannot establish per-request replay counts. Use a separate instrumented run for replay, new text at matched lengths and stage timings. Keep these diagnostics out of the timed sequence.
