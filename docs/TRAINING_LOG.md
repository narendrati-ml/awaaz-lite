# Training log

The run took place on 25 November 2026 on a cloud VM (8 vCPUs, 31 GB RAM, one 24 GB NVIDIA L4)
that was shared with other training jobs and services. Most of the problems below came from that
sharing, and the fixes are built into `scripts/pipeline.sh`.

| Time (UTC) | Event |
|---|---|
| 07:00–10:59 | Feature extraction, 6 parallel shards. About 2.9 s of CPU per clip. |
| 10:59–11:11 | Forced alignment of all splits: 12,804 / 131 / 131 clips accepted. |
| 11:11 | Fine-tuning starts from the converted release weights. |
| 11:23 | Training killed by the out-of-memory killer at step ~1,060 (see 1). Resumed from step 1,000. |
| ~11:29–12:00 | The VM stopped responding under memory pressure and was rebooted (see 1). |
| 14:42–14:48 | Restarted with `--no-preload` under a 7 GB memory cap; killed by the cap (see 2). |
| 18:38 | Restarted with the cache fix. RAM flat at about 1.8 GB. |
| 18:55 | GPU out of memory when the adversarial phase began at step 2,000 (see 3). |
| 18:58 | Branched from the step-2,000 checkpoint with half-size batches. 4.6 GB of GPU memory. |
| 20:00 | One more GPU out-of-memory while other jobs peaked; resumed automatically from step 6,336. |
| 23:50 | Step 30,000 reached; samples exported for every kept checkpoint. |

## Problems and fixes

1. **Training loaded all features into RAM.** tiny-voca's trainer preloads the whole feature set
   (11 GB for LJSpeech) before the first step. Together with the other jobs this exhausted the
   machine's 31 GB, and the automatic resume loaded it again. Fix: `--no-preload`, and run training
   under a hard memory cap (`systemd-run --user -p MemoryMax=7G -p MemorySwapMax=0`), so a leak kills
   only the training job and not the machine.
2. **`--no-preload` only delays the cache.** Features are still cached in memory as they are first
   read, so RAM climbs back to 11 GB over the first pass. A 2.5-minute test did not catch this.
   Fix: `patches/train-no-preload-cache.patch` disables the training-set cache under
   `--no-preload`. Each step then reads its features from disk, which cost about half the speed.
3. **The adversarial phase needs more GPU memory.** With 9,000-frame batches the discriminators
   pushed the trainer above 7.4 GB, more than the shared GPU had free. Fix: 4,500-frame batches
   from step 2,000, as a branched run (`--init-from` the step-2,000 checkpoint, since a recipe
   change cannot `--resume`), and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
4. **Parallel feature extraction crashed with segmentation faults.** Several processes compiled
   librosa's numba functions at once and corrupted the shared compile cache. Fix: delete librosa's
   `*.nbi`/`*.nbc` cache files and start the shards a minute apart. Also set
   `OMP_NUM_THREADS=1` (and the MKL, OpenBLAS and numba equivalents), because unrestricted
   threading made 6 shards slower than one.
5. **Environment.** A virtualenv with `--system-site-packages` picked up a conda base whose
   flash-attn and torchaudio builds did not match its torch, which broke `transformers`. Fix: an
   isolated virtualenv with torch and torchaudio 2.7.1 (CUDA 12.6).

## Measured resource use

| Stage | RAM | GPU memory |
|---|---:|---:|
| Training, steps 0–2,000, preloaded | 12 GB | 3.5 GB |
| Training, steps 2,000–30,000, `--no-preload` + patch | about 2 GB | 4.6 GB |
| Inference on CPU | about 530 MB | — |
