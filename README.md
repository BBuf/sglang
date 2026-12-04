# FLUX.2 Klein mixed generation and editing

Use a single B200, one resident SGLang server and the pinned BF16 checkpoint from `black-forest-labs/FLUX.2-klein-4B`. The checkpoint and SGLang revisions are in `registration.json`. Each request produces one 512×512 PNG using four steps, guidance 1 and CPU generator seed 1234. The eight-request sequence fixes two generation prompts, two edit prompts and two actual PNG references. Generation uses JSON. Editing uses multipart uploads.

Point `SGLANG_TREE` to a clean checkout of the revision for each role. Install the repository's diffusion runtime in the active environment. Set `MODEL_PATH` to the pinned checkpoint on local storage. The measurements used one physical GPU and twelve NUMA-local CPU cores. Set `GPU_ORDINAL` and `CPU_MASK` for the same physical GPU and CPU budget on each visit.

```bash
export SGLANG_TREE=/path/to/sglang
export MODEL_PATH=/models/FLUX.2-klein-4B
export GPU_ORDINAL=0 CPU_MASK=60-71
bash serve.sh generation-only
```

After the service reports healthy, send one warm cycle and two timed cycles from another shell.

```bash
bash replay.sh visit-01
```

Stop that server before starting the next visit. The eager screen uses five fresh visits in the order `eager, eager, dual, dual, eager`. Both fixed controls exercise the entire eight-request workload in one resident server. Use `generation-only` or `edit-only` on main and `dual` on the final head. The cleanup control uses `before-cleanup` with its own checkout. Each client clock starts as the prepared POST is sent and stops after the decoded PNG is written to tmpfs. Output hashes and request IDs stay in the per-phase JSONL files.

The full-cycle time is the sum of the eight per-request end-to-end latencies. Each service contributes the median of two cycles. The A/A noise is the absolute relative gap between fresh same-role services. The two directional improvements use the adjacent opposite-role visits. The combined improvement uses the geometric mean of their candidate-to-control latency ratios.
