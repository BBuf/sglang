# Reproduce the MOSS-Image FFN comparison

Use one dedicated NVIDIA GPU on Linux and the same Python 3.12.16 SGLang environment for every run. Install `requests`, `Pillow` and `nvidia-ml-py` alongside SGLang. Keep `sglang` next to the active Python executable. Run from the directory containing [mff.py](mff.py). Use clean checkouts and a verified local BF16 snapshot.

| Variable | Revision |
| --- | --- |
| `MAIN_DIR` | `9759145300115c5da65c24d0e8b9f43afbf5c413` |
| `HEAD_DIR` | `bd3b505b3c721fed81bfc76c54cdeb229198ded9` |
| `MODEL` | **OpenMOSS-Team/MOSS-Image-Base** at `85975793d8b3d432f1b6e27f352abaa4c2a4c0d3` |

| Group | A | B |
| --- | --- | --- |
| `baseline` | Main eager | PR eager |
| `strong` | Main with both graph warmups | PR eager |
| `pre` | Main eager | Prototype eager |
| `clean` | Prototype eager | PR eager |

## Run any one group

Use an idle GPU with matching CUDA PCI, NVML and `nvidia-smi` indices. The idle checks require zero used MiB, zero GPU utilization and no compute processes. Allow access to the server and worker PIDs. Keep CPU affinity, caches, local disk and GPU fixed. The reference setup used an RTX PRO 6000 Blackwell Server Edition, 32 logical CPUs and four OpenMP threads. Leave port 34721 free.

~~~bash
set -euo pipefail
export MAIN_DIR="$PWD/main" HEAD_DIR="$PWD/pr" MODEL="$PWD/model"
group=baseline
results="$PWD/results"
gpu=0
for i in {1..10}; do
    python mff.py "$group" "$results" --gpu "$gpu" --visit "$i"
    if [[ $i == 2 ]]; then
        python mff.py "$group" "$results" --aa > "$results/$group/aa.json"
    fi
done
python mff.py "$group" "$results" --compare > "$results/$group/comparison.json"
~~~

Choose `strong` for the graph control. For `pre` or `clean`, also export `PRE_DIR` pointing to the exact prototype checkout. Alternatively, use a separate checkout at `MAIN` and apply the prototype patch before the loop.

~~~bash
export PRE_DIR="$PWD/prototype" PRE_PATCH="$PWD/prototype.patch"
git -C "$PRE_DIR" apply --check "$PRE_PATCH"
git -C "$PRE_DIR" apply "$PRE_PATCH"
~~~

The client verifies the [prototype patch](prototype.patch) and all three changed files. Patch SHA-256 is `f9c0cd2299b0811e665de8803ff21216163aebe840e99a496545e1aeb2201efc`. It refuses to overwrite visits. Use a fresh results directory for another trial.

## Read the results

Each visit starts a fresh server with all components resident. One HTTP session sends three primes (short, long, short), then three short/long pairs. Each request uses 512×512, 50 steps, CFG 3, CPU seed 1729, default layer skipping, an empty negative prompt and one lossless PNG at compression level 0. Eager runs disable server warmup. The graph control uses text bucket 256, `--warmup-steps 3` and two 50-step warmup payloads. Its long warmup replaces both occurrences of “brass” with “silver”. The measured prompts are identical across arms. The log check verifies four captures. Replay requires separate instrumentation.

- The first two visits (AA) estimate noise from the largest relative difference in saved-time sums overall and per prompt, using the smaller sum as denominator. ABBA and BAAB provide 24 measured requests per arm.
- HTTP time runs from the POST to receipt of the full response. Saved time also covers JSON parsing, base64 decoding and writing the PNG without a disk flush. Image checks follow the write. Throughput spans the first measured send through the last write in each visit. See mean, p50 and p95 in seconds, startup, primes, warmup and sampled whole-visit peak GPU bytes in the JSON.
- Gain is `1 − sum(B)/sum(A)`. Require ≥1.5% overall, gains above AA noise overall and in both blocks, and positive gains for each adjacent pair and prompt. Cleanup permits regressions up to AA noise overall and per prompt.
- All 90 PNG and decoded RGB hashes must match the main references, including primes. Hardware or software changes can affect exact hashes. Check `accuracy`, `criteria` and `eligible_screen`. Exit 2 after a JSON report means a screen failed. Keep the original logs and files. A cross-visit mismatch stops comparison at the first differing image.
