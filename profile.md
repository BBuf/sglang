### Kernel profile

Two independent serving visits captured the same 832 × 480 × 81 clip with two denoising steps. Each row counts real eager CUDA launches from an unmodified native Torch profiler. The request latency measurements use separate uninstrumented visits.

| SGLang eager | FP32 K/V products | FP32 context products | K/V CUDA ms | Context CUDA ms |
|---|---:|---:|---:|---:|
| Main | 80 | 80 | 67.73 | 37.23 |
| Final | 78 | 78 | 66.09 | 36.34 |

The observed matrix layouts were [20,112,32760] × [20,32760,112] and [20,112,112] × [20,112,32760]. The remaining blocks use the same SM100 CUTLASS FP32 kernels.

The native Python model scopes identify all four B1 branch calls and all 20 transformer blocks in each trace. CUDA launch correlations between block zero entry and its text cross-attention give the following device work. The positive branches still have 24 launches. The two negative branches each retain one timestep-modulation kernel.

| Branch in request order | Main launches | Final launches | Main device sum, ms | Final device sum, ms |
|---|---:|---:|---:|---:|
| Step 1, positive | 24 | 24 | 4.310 | 4.314 |
| Step 1, negative | 24 | 1 | 4.390 | 0.002 |
| Step 2, positive | 24 | 24 | 4.394 | 4.351 |
| Step 2, negative | 24 | 1 | 4.446 | 0.002 |
