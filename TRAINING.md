# Training UAVDet on the shared GPU server

One command does everything: checks the machine, picks free GPUs, builds the
virtualenv, installs dependencies, compiles the Mamba CUDA kernel, runs the
unit tests, downloads and converts VisDrone, and starts DDP training.

```bash
cd UAVDet
python3 launch_train.py --dataset dota1.0 --num-gpus 4 --background   # DOTA v1.0
python3 launch_train.py --dataset visdrone --num-gpus 4 --background  # VisDrone (default)
tail -f logs/launch_*.log                                             # watch it
```

Run `python3 launch_train.py --num-gpus 4 --dry-run` first to see which GPUs it
would pick without installing anything.

## What it decides for you

| Thing | Default | Change with |
|---|---|---|
| GPUs | the N least-busy GPUs with no processes, ≤1500 MiB used, ≤10 % util | `--num-gpus`, `--gpus 1,3,5,7`, `--max-mem-used`, `--max-util`, `--wait-for-gpus 60` |
| Batch | 8 per GPU (VisDrone) or 4 per GPU (DOTA, 1024 px), gradient accumulation chosen so the effective batch stays 64 (same as the reported results) | `--batch-size`, `--effective-batch` |
| DataLoader workers | from the CPU count (2–10 per GPU) | `--workers` |
| Dataset | VisDrone | `--dataset visdrone` or `--dataset dota1.0` |
| Config | `uavdet_fast_multigpu_visdrone.py` / `uavdet_fast_multigpu_dota.py` in `configs/uavdet/` | `--config` |
| Virtualenv | reuses a working one (`$VIRTUAL_ENV`, `./.venv`, `./venv`, `../venv`), else creates `./.venv` | `--venv` |
| Raw data | `~/datasets/VisDrone` → `data/coco/`, or `~/datasets/DOTAv1` → tiles → `data/dota1.0/` (downloaded if missing) | `--data-dir` |
| Notifications | ntfy.sh topic `UAVDET-TRAIN-2026` | `--ntfy-topic`, `--ntfy-server`, `--no-notify` |

Resume after a stop: `python3 launch_train.py --num-gpus 4 --resume --background`.

## Phone notifications

Install the ntfy app and subscribe to `UAVDET-TRAIN-2026`. You get:

* one message when training starts (dataset, GPUs, batch, epochs)
* **one message per finished epoch**: status and % done, train loss, the
  validation mAP / mAP50 / mAP_small (new or most recent), best so far, ETA and
  the expected finish time, and the GPUs in use
* automatic retries (out of memory, DataLoader crash)
* no output for 45 minutes (likely NCCL hang or full disk), high priority
* setup failure or crash, with the last error line, high priority
* finished, with the best mAP and where the checkpoints are

* sanity-check pictures at iterations 10, 25, 50, 100, 200, 400, 700 and
  1000: predictions on the same 4 val images (panels: ground truth, LoG prior,
  predictions, error map, Mamba route), with precision/recall in the text.
  Full-size PNGs are in `<work_dir>/sanity_vis/`. Early on, expect almost no
  confident boxes; by iteration 1000 you should see boxes landing on objects.

Validation (COCO mAP) runs after every epoch, so every epoch message has a
fresh score. Use `--epoch-priority low` to make the per-epoch messages silent.

## Speed settings in the fast config

Same model, optimizer, LR schedule, augmentation and effective batch as
`uavdet_a6000_2gpu_visdrone.py`. Only throughput settings change:

* DataLoader workers on (the A6000 config had `num_workers=0`, which leaves
  the GPUs waiting on Mosaic/MixUp decoding)
* `cudnn_benchmark=True` (inputs are always 640×640)
* log every 50 iterations instead of every iteration
* validate every epoch (fast: VisDrone val is 548 images)
* the visualisation hook runs only 8 times in the first 1000 iterations
  instead of every 50 iterations
* AMP (fp16) and SyncBN as before; torchrun `--standalone` so other jobs on the
  server don't clash on ports; `CUDA_DEVICE_ORDER=PCI_BUS_ID` so GPU ids match
  `nvidia-smi`

The launcher stops if the `selective_scan` CUDA kernel can't be compiled,
because the PyTorch fallback is many times slower. `--allow-scan-fallback`
overrides that.

## DOTA v1.0 details

* Downloaded from a GitHub mirror of DOTA v1.0 (~2 GB). The unlabeled test
  split is skipped.
* Images are cut into 1024×1024 tiles with 200 px overlap (standard DOTA
  single-scale protocol). Oriented boxes become horizontal boxes; an object is
  kept in a tile if ≥70 % of its box is inside. "Difficult" objects are marked
  as ignore.
* 15 classes, 1024 px training, vertical + horizontal flips, 100 epochs
  (pipeline switch at 90), 4 images per GPU with effective batch 64.
* Reported mAP is COCO-style on the val tiles, not the official DOTA server
  metric.
