# SenseNova generation graph on RTX PRO 6000

SGLang main `b39770b1a55fc4a6cb2730fe7012d432f250c71c` and PR head `e9f0413818b43a1e69dc4db3f4f44864c50fbe63`. A1 and A2 use main eager, B1 and B2 use the PR graph, and E uses PR eager. All visits used the same physical GPU and resident weights. Each client sent three warm requests and eight measured requests alternating the two archived prompts. The HTTP lifecycle check ran on an independent graph server after timing.

| Visit | Mean HTTP ms | p50 ms | p95 ms | Generation stage ms | Images/s | Peak allocated MiB | Ready s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 7415.831 | 7418.218 | 7433.762 | 7366.490 | 0.135 | 34097.540 | 77.112 |
| B1 | 6611.038 | 6611.054 | 6616.779 | 6504.531 | 0.151 | 34131.560 | 47.090 |
| B2 | 6624.666 | 6622.969 | 6640.308 | 6518.825 | 0.151 | 34131.560 | 44.084 |
| A2 | 7447.269 | 7442.807 | 7479.198 | 7396.896 | 0.134 | 34097.540 | 34.052 |
| E | 7473.921 | 7470.215 | 7490.609 | 7425.201 | 0.134 | 34097.540 | 34.054 |

The generation stage includes work inside the SenseNova stage in addition to its decoder. Each visit matched every baseline PNG. The long-prompt image also matched after the admin HTTP endpoints moved the model to CPU and back. The JSON files contain each request, including the three warm requests and per-stage and memory metrics. See the PR for server flags.
