# Reproduce SANA-Video on one NVIDIA B200

Check out each SGLang commit and install its dependencies. Use the registered checkpoint at revision `db5f398b13ca086d09a50ce156c20527773841b1` of `Efficient-Large-Model/SANA-Video_2B_480p_diffusers`. The SANA pipeline uses BF16 in the DiT and text encoder and FP32 for its latent state and VAE decoder. All recorded arms kept the cuDNN TF32 setting enabled and applied no component precision overrides. The server and client both run with CPU affinity local to the same B200, with no concurrent work. Set CHECKOUT, SHA, WEIGHTS, OUTPUT and CUDA_VISIBLE_DEVICES to the chosen local paths and card index. OUTPUT and the client output directory must be fresh tmpfs directories.

- Frozen main `3bf0295dc495862fadf1954e1dae5b6d81735c3c`
- Pre-cleanup `49092368d48efa1f31fc12efaf6b47dcc62774bd`
- Final `e787d09b0cafa99f84a9c8a9611f1d02c0c0e9ee`

```bash
MODE=eager bash launch.sh
# From a separate shell after /health is ready
python3 sana_video_client.py --label trial --out /dev/shm/sana-trial
```

Restart the service on the same card for every visit. Repeat using MODE=graph. Use the fresh-service sequence and per-service startup and memory records in sglang-measurements.json. Each untreated A/A pair is separate from opposite main/final service orders. Compare short to short and long to long in matching within-service positions. The client writes the raw wall-clock measurements and response video SHA per request. Run CUPTI in an independent visit using PROFILE_KEY_FILE and profile_two_steps.py. The two-step request preserves the full video geometry. The profile receives no timing credit.

video-sources.json links both displayed pairs to the actual SGLang source SHA, exact request payload and job ID. The display MP4 is a lossless side-by-side encoding. Both crops were independently decoded and checked against all 81 RGB and YUV frames on each original side. The PNG preserves the original frame pixels at indices 0, 40 and 80.
