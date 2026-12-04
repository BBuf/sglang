# Reproduce the SANA-Video attention output measurements

Use a resident SANA-Video-2B checkpoint at `db5f398b13ca086d09a50ce156c20527773841b1` and three SGLang checkouts. Frozen main is `3bf0295dc495862fadf1954e1dae5b6d81735c3c`, pre-cleanup is `d56dce99a6419cf927ccd932c1011e38c4c2bce5` and final is `c0d910ca3759cfd1763ddd5f8de9e50613675fd6`. One physical B200 receives one request at a time. Bind server and client to the same twelve local cores across every visit. Preserve the full complete-output HTTP boundary, local weights and prompt text. Record the exact Python, PyTorch, Triton, CUDA, cuDNN and driver versions from the machine used for the run.

Set `WEIGHTS`, `CUDA_VISIBLE_DEVICES`, `CHECKOUT`, `SHA` and `OUTPUT` to the local checkpoint, one numeric GPU ordinal, the intended checkout and a fresh tmpfs directory. Run the server in one terminal. For the original graph repeat with `MODE=graph` and a fresh process and output directory.

```bash
export MODE=eager
bash launch.sh
```

After `/health` returns successfully, run the client against the printed loopback endpoint in a second terminal. It sends two warmup requests and four measured short/long HTTP submissions. Each saves one H.264 file with all 81 frames at 16 fps. Keep each fresh visit's files and the first and last opposite-order differences.

```bash
python3 sana_video_client.py --label main-a1 --out /dev/shm/sana-client-main-a1
```

Collect main A/A before measuring. Use fresh main, provisional and final services in forward and reverse order. Recheck the final head against original eager and graph with identical output and CPU settings. Track complete-response p50/p95, total clips per wall second, each physical peak and cold startup separately. The attention output writes the rounded product directly into a BF16 destination in both eager and graph capture.

Record traces in separate visits. Set `PROFILE_KEY_FILE` to a local file holding the admin key and `MODE` to the desired eager or graph arm before starting `launch.sh`. See `profile_two_steps.py --help` for the endpoint, key and output arguments. Submit a genuine 832×480×81 two-step request to retain the same device tensor volumes. Use one rank-zero trace per mode. The analyzer requires actual CUDA graph launches and matching nonzero device graph IDs in graph traces, and counts all 80 matched target-layer sections. A short profile does not contribute a timing sample. For the attention trace, the analyzer also checks the correlation between the device nodes of every section and its unique host launch.

```bash
python3 -m pip install ijson==3.6.0
python3 analyze_cupti.py --main-eager /path/to/stock-eager.trace.json.gz --clean-eager /path/to/final-eager.trace.json.gz --main-graph /path/to/stock-graph.trace.json.gz --clean-graph /path/to/final-graph.trace.json.gz --out trace-summary.json
```

Compare each output with a frozen main return for the same registered prompt. The paired videos show genuine stock and final clips. Their panels use timestamps 0, 2.5 and 5 seconds from frames 0, 40 and 80, respectively.
