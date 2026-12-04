# Reproduce the diffusion warmup profile comparison

Install SGLang at the revision under test and download `black-forest-labs/FLUX.2-klein-4B` at `e7b7dc27f91deacad38e78976d1f2b499d76a294`. Use the same physical B200, 12 local CPU cores, checkpoint, torch and CUDA installation for every visit. The two scripts use loopback and save the original output PNGs.

```bash
export MODEL_PATH=/path/to/pinned/FLUX.2-klein-4B
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
taskset -c 60-71 bash server.sh high
# After the server reports ready, in a second terminal on the same host
taskset -c 60-71 python3 replay.py /dev/shm/visit-01
```

Start a fresh server for each entry in `observations/clock-plan.json`. Use `eager`, `b1`, `b2` or `high` on main. For the pre-cleanup and head visits use `mixed` on the named source revision. Finish and stop the previous server before each new visit. Adjust CPU affinity to the local host. The client takes optional warm and measured cycle counts, where one cycle has six HTTP requests and eight images. The clock spans the HTTP POST through receipt, base64 decode and completed PNG write. Hashing and numerical comparison run outside this interval.

`observations/requests.csv` contains every warm and timed HTTP return, per-item digest and quality check. `paired-statistics.json` retains all individual contrasts, bootstrap intervals, cleanup pairs and A/A noise. The CSV distinguishes per-prompt and pooled cases. `denoising.csv` contains the ordered stage logs joined to the serial request stream. The CUPTI files describe six further diagnostic HTTP calls per revision. CPU launch correlations are scoped to their actual enclosing marker; unmatched graph device nodes remain separate. The three startup captures on head and the unprepared spatial-shape control are recorded in the graph observations. The high tier and BF16 lossless use separate graph runners. This test uses no quantization.

Within `media/`, left and right are complete main and final-head images separated by an eight-pixel gutter. `videos/` contains original SANA-Video service responses, first/middle/last contact sheets and lossless side-by-side encodes. All 81 frames in each half have been checked against the decoded original, including PTS. `playback/` contains smaller H.264 display encodes of those same pairs. The video timings were not benchmarked.
