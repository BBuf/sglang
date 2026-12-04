### Existing Breakable CUDA Graph control

A/A used two fresh main graph services. The following four service visits ran main graph, final eager, final eager and main graph. The geometry, complete H.264 HTTP boundary, two warm requests and four alternating timed requests per visit matched the eager series.

| SGLang | Clips | HTTP p50 ms | p95 ms | Denoise p50 ms | Clips/s | Peak MiB | Startup by visit, s |
|---|---:|---:|---:|---:|---:|---:|---|
| Graph A/A | 8 | 22937.72 | 22948.88 | 17696.50 | 0.04359 | 28527 | 50.23 / 50.73 |
| Main graph | 8 | 22923.22 | 22939.59 | 17696.40 | 0.04363 | 28527 | 50.73 / 50.22 |
| Final eager | 8 | 22774.79 | 22829.70 | 21240.55 | 0.04388 | 24977 | 28.11 / 28.10 |

Matched final eager latency reduction relative to the existing main graph was +0.513%. The two opposite-order pairs were +0.482% and +0.591%. Graph A/A had a signed median of -0.020% and a p95 absolute change of 0.232%. All 24 timed and 12 warmup H.264s matched the reference.

On this workload the final eager service also completed sooner than the existing native graph baseline. The graph row comes from frozen main; the first-block handoff is selected only in eager mode.
