# Reproduce Cosmos3 Nano Sim-Auto serving with SGLang

Use one dedicated GB300 and the same Linux host, Python environment, CPU affinity and local disk for all visits. Keep the SGLang defaults for guardrails and fused Q/K normalization with RoPE. Disable external profilers and tracing. The workload uses BF16, FlashAttention-4, resident components, one GPU, TP 1, Ulysses 1 and no compilation. Each visit starts a fresh process with eight OpenMP threads. The reference CPU affinity covers 70 logical CPUs.

Use the local snapshot of `nvidia/Cosmos3-Nano-Sim-Auto` at revision `c08cb0d15eeb09629bf1b8721fbb601cde38627c`. The launcher verifies the 34 runtime files before each start. Use SGLang main at `66b325374820e6c51d29c2c3287b9f0705c5e92e` and the exact PR commit you want to test. Both builds must report their real commit in the native performance dump. You need Python 3.10+, `requests`, `taskset`, FFmpeg with libx264 and ffprobe.

## Prepare the input

Generate the synthetic camera control once. It tests repeatability of this serving path and does not measure driving realism.

```bash
ffmpeg -hide_banner -loglevel error -nostdin -n \
  -f lavfi -i 'testsrc2=size=832x480:rate=30' -frames:v 49 \
  -c:v libx264 -threads 1 -crf 18 -pix_fmt yuv420p \
  -fflags +bitexact -flags:v +bitexact -map_metadata -1 control-testsrc2.mp4
python3 repro.py control ./control-testsrc2.mp4
```

The expected MP4 SHA-256 is `6c63d0294fa329e2bb0e75d6cbd8e9069cfe55573cbaffb3f407e9d03a2d4cd2`. FFmpeg 9.0.2 with x264 core 165 r3222 b35605a reproduced it byte for byte. The control check also validates all 49 frame timestamps and the ordered list of decoded frame hashes. A different encoder or muxer may change the bytes. Use the matching build or supply the original clip with the expected digest. The script rejects a different MP4 even if all decoded frames match.

## Set up the visits

Set `DEVICE_UUID` to one physical GPU UUID, `PR_COMMIT` to the 40-character PR SHA and `PORT` to a free localhost port. Reserve the same port plus 200 and plus 400. Use a new run directory and a local model directory. Both terminals must see the same files and CPU mask. Keep all generated logs, metadata and local paths private.

```bash
export CUDA_VISIBLE_DEVICES="$DEVICE_UUID"
python3 repro.py init ./run --model ./Cosmos3-Nano-Sim-Auto \
  --control ./control-testsrc2.mp4 --head "$PR_COMMIT" --port "$PORT"
python3 repro.py plan
```

The plan lists the visit name, SGLang source, graph flag and HTTP request count. Use the indicated source in the server terminal, for example by setting `PYTHONPATH` to its `python` directory. Keep the interpreter and dependencies fixed. The client reads stage dumps to check the serving SHA and request ID.

## Start one server

In the server terminal, set `SLOT` to the visit name. Start with `reference` on main. The first command previews the exact CLI. The second launches it in the foreground and redirects output to `./run/$SLOT/server.log`.

```bash
SLOT=reference
python3 repro.py serve ./run "$SLOT"
python3 repro.py serve ./run "$SLOT" --run
```

The server performs its own warmup using the short prompt, one camera, 832×480, 49 frames, 30 fps, four steps, guidance 1 and CPU seed 1101. Let warmup finish before starting the client. The serving log must show FlashAttention-4. With the graph flag enabled, the pinned main logs that it captured no graph and runs eagerly. The PR build must log exactly one capture for the 390-token signature during warmup. The log check recognizes the pinned configuration advisory. It rejects unexpected graph messages. A capture log alone cannot establish replay for every timed request.

## Send requests and save videos

Use the same visit name in the second terminal. The first command prints the payloads. The second sends requests to localhost, one at a time.

```bash
SLOT=reference
python3 repro.py client ./run "$SLOT"
python3 repro.py client ./run "$SLOT" --send
```

The client alternates the two literal prompts in `PROMPTS`, starting short. Each request repeats its caption in the front wide camera view, uses the same control, an empty `wsm` object, one output, lossless quality, compression 64 and the ultrafast x264 preset. Resolution, frame count, fps, steps, guidance and seed match server warmup.

Each request starts its monotonic clock immediately before `POST /v1/videos`. The client polls `GET /v1/videos/{id}` with a 5 ms sleep and fetches `GET /v1/videos/{id}/content`. The HTTP interval ends when the full response body arrives. The saved interval ends after writing and closing a new MP4 file, without `fsync`. Both include polling. The client writes receipts and hashes the files after the request loop.

After the client finishes, stop the foreground server and wait for it to release the GPU. Repeat the two-terminal procedure for each new slot in plan order. Start a fresh run directory if a visit fails. Keep the failed run separately.

## Check quality before timing

Run these four visits first. The graph column specifies the requested flag.

| Slot | SGLang source | Graph | HTTP requests |
| --- | --- | --- | --- |
| `reference` | main | off | short, long, short |
| `q-main` | main | on | 6 alternating |
| `q-head` | PR | on | 6 alternating |
| `q-eager` | PR | off | 6 alternating |

```bash
python3 repro.py quality ./run
```

All quality requests include stage dumps. The check requires distinct short and long reference videos and identical short repeats. It compares each downloaded MP4 byte for byte with its server file, then compares all 49 ordered decoded frame hashes against the matching reference. It checks dimensions and presentation timestamps as well. The request specifies lossless quality. The video job's generic quality metadata may say `standard`, so the decoded frames are the regression check.

## Time and score each comparison separately

Run the 11 `final-*` visits to compare main with the PR using the **same graph flag enabled**. For a separate comparison, run the 11 `bcg-*` visits on the **same PR commit**, with the graph flag off for A and on for B. Both groups use the same procedure and separate noise estimates.

| Order within one group | Purpose |
| --- | --- |
| 00–02, A A A | Estimate variability of that group's baseline |
| 03–06, A B B A | First paired comparison |
| 07–10, A B B A | Second paired comparison |

Every timed server receives 12 discarded warmup requests followed by 24 steady requests. Only the first discarded request includes a stage dump. The steady window contains 12 short and 12 long prompts. No FFmpeg checks run inside the timed loop. After all 11 visits for a group, run its score command.

```bash
python3 repro.py score ./run final
python3 repro.py score ./run bcg
```

Each score rechecks the quality reference and every warmup and steady video. For each latency endpoint it computes per-visit p50 and p95 by linear interpolation. Noise is the range of the first three A medians divided by their median, in percent. In each ABBA block, A and B are the medians of their respective two visit p50s. Reduction is `100 × (A − B) / A`. Both blocks must exceed the corresponding noise for both endpoints. The same-commit graph comparison also requires at least 1.5% reduction for each of those four checks.

The summary separates medians across visits from percentiles pooled across the 96 steady requests per arm in the two ABBA blocks. Per-visit throughput uses 24 requests divided by the time from the first steady POST to the last steady file close. Frame throughput is 49 times request throughput. The script prints aggregate JSON and exits with status 1 on a failed performance threshold. It provides a serving comparison and frame regression check. Use a separate instrumented run for replay attribution or graph memory and capture costs.
