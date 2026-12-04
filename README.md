# Kandinsky 6 video super-resolution on one NVIDIA B200

The SGLang server accepts a source video, generates its enlarged frames, muxes the audio and returns an MP4 through the asynchronous video API. This experiment uses BF16, lossless quality, four Euler evaluations, FA4, scale 2, tile batch 1 and seed 42. All components remain resident. Torch compilation and breakable CUDA graphs are disabled for every timing. The worker and client share twelve cores on the NUMA node of the selected GPU.

## Reproduce a service visit

Install SGLang at the commit being tested, together with FFmpeg, in the CUDA 13 environment. Download the public checkpoint and run the following commands in the evidence directory on the serving host.

~~~bash
hf download kandinskylab/Kandinsky-6.0-VSR-5s-Diffusers \
  --revision db6f6b58c2eb8ea930a557297daee773d705ad75 --local-dir ./vsr-weights
MODEL_PATH="$PWD/vsr-weights" RUN_DIR="$PWD/visit-01" CUDA_VISIBLE_DEVICES=0 \
  taskset -c 48-59 bash reproduce.sh
~~~

Replace the CPU list with an available NUMA-local list such as `48-59`. Use a fresh output directory for each visit. Alternate checkouts across fresh service starts. Each visit performs a server warmup at nine frames. It measures nine frames first, then 33 frames. At each extent, one complete untimed HTTP request precedes four serial requests in A/B/B/A clip order. The two clips have distinct pictures and sounds. Prompt strings alternate. The SR model uses the input clip as conditioning. Wall time starts before POST and ends after polling every 5 ms, downloading the completed content and writing it to the client-owned tmpfs. Media inspection and the second copy into the durable archive happen after the timer.

~~~bash
python compare_media.py visit-main/returned/9/00-a/generated.mp4 \
  visit-head/returned/9/00-a/generated.mp4 --out paired-rgb-and-pcm.json
~~~

The two video service environments use identical Python dependencies, clocks policy, codec options, input files and output dimensions. The profiler, raw tensor hashing and unit tests run in separate processes from timings. After the measured requests, the script sends the included 33-frame teapot input through the same server. Its output is saved as `teapot-example/generated.mp4`. The source video was made from a generated still. The main and head panels are actual SGLang VSR responses.
