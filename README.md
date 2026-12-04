# FLUX.2-klein-4B on one NVIDIA B200

The media directory contains lossless PNGs returned by the SGLang image-generation endpoint at 512 and 1024 pixels square. The main and head files came from separate processes. The media hash manifest binds each file to its commit and its decoded RGB checksum.

- Main 3bf0295dc495862fadf1954e1dae5b6d81735c3c
- Pre-cleanup 680dcd13962c8dbefae3e93694b4db1993960516
- Head 3d5460b5f4586c543c3c117fb64573258cb86cab
- Checkpoint black-forest-labs/FLUX.2-klein-4B revision e7b7dc27f91deacad38e78976d1f2b499d76a294
- PyTorch 2.14.1+cu130, Triton 3.8.0, FlashInfer 0.7.5.post1, Diffusers 0.37.0, Transformers 5.19.0, SGLang Kernel 0.4.11, NVIDIA driver 580.173.02

## Reproduce one service visit

Install SGLang from the revision under test in the same CUDA 13 environment. Set MODEL_PATH to the pinned Diffusers-format checkpoint and SGLANG_TREE to that revision's checkout. Use the same physical GPU for every visit. The server selects one device and binds the endpoint to loopback.

    bash serve.sh

From another terminal use fresh output directories on the same tmpfs. Each process alternates the two prompts in prompts.json. Timing begins before opening the HTTP POST and ends after the response body has been read, parsed and base64-decoded, and the PNG written. Hashing is outside this interval. The experiment uses one request at a time and four denoising steps at CFG 1 with CPU seed 1234.

    for side in 1024 512; do
      for block in warm one two; do
        python replay.py --size "$side" --requests 12 --out "/dev/shm/visit-$side-$block"
      done
    done

Stop the server after the visit, select the next checkout, restart, and use a new prefix for its output directory. In the run ledger, A denotes main and B denotes head for the speed comparison. For the cleanup comparison A denotes pre-cleanup and B denotes head. Within each visit the two blocks after warmup contribute timings. The main A/A rows use the same software and device. Compute paired speedups from adjacent opposite-version visit medians. The CSV retains every timed request.

The diagnostic run was separate. The worker-side observer correlated API response IDs with the DiT runner, recorded each admitted warmup signature, and intercepted each successful torch.cuda.CUDAGraph.replay in execution order. The per-request results and the count of calls to the selected cuDNN implementation inside capture appear under observations. Stage timing used separate requests with perf_dump_path enabled. Performance counters exclude diagnostic and profiler traffic.
