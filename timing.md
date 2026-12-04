## Speed Tests

Frozen SGLang main was `3bf0295dc495862fadf1954e1dae5b6d81735c3c` and the measured final commit was `e5f376070e39bd60671fdcbe0ef2aa2bc94ca0af`.

One NVIDIA B200 served the native SANA-Video-2B checkpoint at `db5f398b13ca086d09a50ce156c20527773841b1`. Each request generated an 832 × 480 H.264 video with all 81 frames at 16 fps, 50 steps, guidance 6, CPU seed 1234, BF16 resident DiT and no offload. One synchronous client polled every 50 ms. End-to-end timing includes receipt and writing of the complete clip to tmpfs. Worker denoise timing comes from the native denoising stage log. Each of eight freshly started services issued two warmup requests followed by four alternating short/long measurements.

| SGLang eager | Measured clips | HTTP p50 ms | HTTP p95 ms | Denoise p50 ms | Denoise p95 ms | Clips/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main A/A | 8 | 22988.50 | 23010.47 | 21441.15 | 21463.19 | 0.04350 | 24977 |
| Main | 8 | 22992.45 | 23023.96 | 21453.20 | 21461.01 | 0.04347 | 24977 |
| Final | 8 | 22769.25 | 22806.28 | 21248.60 | 21254.33 | 0.04390 | 24977 |

Two main A/A launches yielded -0.029% signed median latency reduction and 0.159% p95 absolute change. Source order after A/A was main, pre, final, final, pre and main. The eight matched main/final requests reduced median E2E by 0.953% (8/8 positive). Median reductions in the two opposite-order service pairs were 0.993% and 0.953%. The separate before/after cleanup control had a signed median reduction of +0.046%.

| SGLang eager | Startup and readiness s by visit | First warmup E2E s | Second warmup E2E s |
|---|---|---|---|
| Main A/A | 28.07 / 27.58 | 22.99 / 23.07 | 23.02 / 23.05 |
| Main | 28.09 / 28.08 | 23.06 / 23.00 | 23.04 / 23.05 |
| Final | 28.09 / 28.08 | 22.82 / 22.84 | 22.83 / 22.85 |

Profiling and graph-replay observations use separate service visits.

## Accuracy Tests

The three real short/long/short clips matched all 243 decoded RGB frames and presentation timestamps on the same physical B200. All three complete candidate H.264 files matched SGLang main byte for byte. Every clip from the eight uninstrumented timing visits also matched its frozen short/long H.264 SHA256.
