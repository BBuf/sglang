# Inspecting the real replay for each endpoint

Extract the SGLang reproducer next to this archive. Export `REPRO_DIR`, `SGLANG_TREE`, `MODEL_PATH` and a new `TRACE_DIR` for each role. Choose a temporary profiler key in `PROFILE_KEY` and use the same value in the local client shell. Bind the server to loopback.

```bash
bash diagnose.sh dual
```

In a second shell, send the actual workload and profile each endpoint individually after startup.

```bash
python profile_requests.py "$REPRO_DIR" "$TRACE_DIR/client"
```

The rank JSONL ties each real scheduler request ID to its worker PID and step number. `graph_replayed` records the actual indices passed to PyTorch CUDA graph replay. Each four-step matching request on this model visits 26 captured segments per step and 25 eager callbacks between the segments. For each traced route count the CPU `user_annotation` ranges named `Klein/cuda_segment/` and `Klein/eager_break/`. Check that each segment encloses one `cudaGraphLaunch` on the same process and thread. The GPU timeline mirrors these annotations. Requests with `eager_fallback` and reason `signature_miss` use eager execution for those DiT steps. Use fresh uninstrumented services for end-to-end clocks.
