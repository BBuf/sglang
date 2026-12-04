# SANA-Video serving reproduction

Use one idle NVIDIA B200. Keep the CUDA software image, NVML GPU UUID, CPU affinity, weight files, and tmpfs filesystem constant across source commits. The checkpoint is Efficient-Large-Model/SANA-Video_2B_480p_diffusers at db5f398b13ca086d09a50ce156c20527773841b1. A standard Hugging Face download of this exact revision suffices. Install SGLang's diffusion dependencies and select the corresponding worktree for each service. The program performs full clip downloads and records the final timestamp after writing the MP4 to tmpfs. Polling uses the same 50 ms cadence for every visit. All active jobs use the single resident DiT/text encoder/VAE.

```sh
export CUDA_VISIBLE_DEVICES=1 CHECKOUT=/path/to/sglang WEIGHTS=/path/to/SANA-Video_2B_480p_diffusers
export SHA=$(git -C "$CHECKOUT" rev-parse HEAD)
export OUTPUT=/dev/shm/sana-serve-A1 MODE=eager
taskset -c 48-59 bash launch.sh >A1-server.log 2>&1
```

Start the client in another shell once the local service health endpoint responds. Each visit issues two warmup requests, then four timed requests alternating the short and long prompts. The raw outputs permit checking all pixels, presentation timestamps, and the entire encoded stream independently.

```sh
taskset -c 48-59 python3 sana_video_client.py --label A1 --out /dev/shm/sana-client-A1
ffprobe -v error -count_frames -show_streams -of json /dev/shm/sana-client-A1/A1-timing-0.mp4
ffmpeg -v error -i /dev/shm/sana-client-A1/A1-timing-0.mp4 -map 0:v:0 -pix_fmt rgb24 -f framehash -hash SHA256 A1-framehash.txt
```

Stop the whole service and wait for the GPU to be idle before the next source visit. Use two independent main launches for the noise control, followed by main, pre-cleanup, final, final, pre-cleanup and main. Each source sees the identical two warmup and four timed clips. Retain native DenoisingStage and startup logs and sample NVML memory outside request code. Keep any profile collection in separate service visits. Existing BCG comparisons require the same explicit graph and warmup controls on each side.

## Kernel profile

Run the trace in two separate fresh eager services, one at main and one at the final PR head. Give each service the same private, local admin credential. Keep this diagnostic outside the 50-step timing sequence. It warms the complete geometry with a two-step clip, starts the native CUDA+CPU profiler, generates another two-step clip, and stops the profiler.

```sh
umask 077
export PROFILE_KEY_FILE=/dev/shm/sana-local-profiler-key
python3 -c 'import secrets; print(secrets.token_hex(24))' >"$PROFILE_KEY_FILE"
# Start launch.sh in a separate shell, with PROFILE_KEY_FILE, SHA, CHECKOUT and MODE=eager set.
taskset -c 48-59 python3 profile_two_steps.py --key-file "$PROFILE_KEY_FILE" --label main --out /dev/shm/sana-profile-main
# Stop the entire main service, start the final service, then repeat.
taskset -c 48-59 python3 profile_two_steps.py --key-file "$PROFILE_KEY_FILE" --label final --out /dev/shm/sana-profile-final
python3 summarize_trace.py --main "$(find /dev/shm/sana-profile-main/trace -name '*-rank-0.trace.json.gz')" --clean "$(find /dev/shm/sana-profile-final/trace -name '*-rank-0.trace.json.gz')" --out trace-evidence.json
```
