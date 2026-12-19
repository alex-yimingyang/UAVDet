#!/usr/bin/env python3
"""
UAVDet one-shot training launcher
=================================

One command, from a fresh clone on a shared Linux GPU server to a running
multi-GPU training job:

    python3 launch_train.py --num-gpus 4                # foreground
    python3 launch_train.py --num-gpus 4 --background   # survives SSH logout

What it does, in order (each step is skipped when already satisfied):

  1. Pre-flight checks: Linux, nvidia-smi, driver, GPU compute capability,
     disk space, a Python that PyTorch 2.1 supports, nvcc for the Mamba kernel.
  2. Picks the N least-busy *free* GPUs from nvidia-smi (no other processes,
     low memory use, low utilisation). Can wait for GPUs with --wait-for-gpus.
  3. Reuses a working virtualenv, or creates one at ./.venv.
  4. Installs PyTorch 2.1.2 (CUDA 11.8 or 12.1, picked from nvcc/driver),
     mmengine, mmcv 2.1.0 (prebuilt wheel when possible) and the rest.
  5. Compiles the selective_scan CUDA kernel (the PyTorch fallback is many
     times slower, so the launcher refuses to train without it unless you pass
     --allow-scan-fallback).
  6. Runs the V1 unit tests.
  7. Finds VisDrone-DET 2019 on disk, or downloads it, converts it to COCO
     json and links it into data/coco/.
  8. Launches DDP training with torchrun on the chosen GPUs (AMP, tuned
     DataLoader workers, cudnn.benchmark, free master port), supervises it,
     retries on OOM / DataLoader-worker crashes with --resume, and sends a
     small number of ntfy push notifications.

Datasets: --dataset visdrone (default) or --dataset dota1.0. DOTA v1.0 is
downloaded, cut into 1024 px tiles with 200 px overlap, converted to
horizontal-box COCO json, and trained with configs/uavdet/uavdet_fast_multigpu_dota.py.

Notifications (topic UAVDET-TRAIN-2026 on ntfy.sh by default): one message per
finished epoch (status, train loss, this epoch's val mAP, best mAP, ETA),
sanity-check prediction images at iters 10/25/50/100/200/400/700/1000, started,
automatic retries, a stall (no output for 45 min), crashes/setup failures, and
the finish.

This file only uses the Python standard library so it can run before the
virtualenv exists.
"""

import argparse
import collections
import datetime as _dt
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
DATASETS = {
    "visdrone": dict(
        label="VisDrone",
        config="configs/uavdet/uavdet_fast_multigpu_visdrone.py",
        data_dir="~/datasets/VisDrone",
        coco_root="data/coco",
        splits={"train": ("train2017", "annotations/instances_train2017.json"),
                "val": ("val2017", "annotations/instances_val2017.json")},
        batch_size=8,
        disk_gb=15),
    "dota1.0": dict(
        label="DOTA",
        config="configs/uavdet/uavdet_fast_multigpu_dota.py",
        data_dir="~/datasets/DOTAv1",
        coco_root="data/dota1.0",
        splits={"train": ("train", "annotations/instances_train.json"),
                "val": ("val", "annotations/instances_val.json")},
        batch_size=4,  # 1024 px inputs
        disk_gb=30),
}
LABEL = "UAVDet"
EFFECTIVE_BATCH = 64  # what the published V1 runs used (8/GPU x 2 GPUs x accum 4)

TORCH_VERSION = "2.1.2"
TORCHVISION_VERSION = "0.16.2"
MMCV_VERSION = "2.1.0"

VISDRONE_URLS = {
    # Mirror of the official VisDrone2019-DET release, hosted on GitHub.
    "train": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-train.zip",
    "val": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip",
    "test": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}
VISDRONE_DIRNAMES = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val",
                     "test": "VisDrone2019-DET-test-dev"}
COCO_SPLITS = {"train": "train2017", "val": "val2017", "test": "test2017"}
DOTA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/DOTAv1.zip"  # mirror of DOTA v1.0
DOTA_CLASSES = ["plane", "ship", "storage-tank", "baseball-diamond", "tennis-court", "basketball-court",
                "ground-track-field", "harbor", "bridge", "large-vehicle", "small-vehicle", "helicopter",
                "roundabout", "soccer-ball-field", "swimming-pool"]
VISDRONE_CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
                    "tricycle", "awning-tricycle", "bus", "motor"]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────
class LaunchError(RuntimeError):
    """A failure with a message that tells the user what to do."""


def log(msg=""):
    print(f"[launch {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def header(step, total, title):
    print(f"\n{'=' * 78}\n  Step {step}/{total}: {title}\n{'=' * 78}", flush=True)


def run(cmd, check=True, capture=False, env=None, cwd=None, timeout=None):
    """Run a command, streaming output unless capture=True."""
    if capture:
        res = subprocess.run(cmd, text=True, capture_output=True, env=env, cwd=cwd, timeout=timeout)
    else:
        res = subprocess.run(cmd, text=True, env=env, cwd=cwd, timeout=timeout)
    if check and res.returncode != 0:
        extra = ""
        if capture:
            extra = "\n" + "\n".join((res.stdout + res.stderr).strip().splitlines()[-25:])
        raise LaunchError(f"Command failed ({res.returncode}): {' '.join(map(str, cmd))}{extra}")
    return res


def human_duration(seconds):
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def cpu_budget():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 8


# ─────────────────────────────────────────────────────────────────────────────
# ntfy notifications (sparse on purpose)
# ─────────────────────────────────────────────────────────────────────────────
class Notifier:
    PRIORITY = {"min": 1, "low": 2, "default": 3, "high": 4, "urgent": 5}

    def __init__(self, server, topic, enabled=True, host_tag=None):
        self.url = f"{server.rstrip('/')}/{topic}" if topic else None
        self.enabled = enabled and bool(self.url)
        self.host = host_tag or socket.gethostname()

    def send_file(self, title, message, path, priority="default", tags=()):
        """Message with an image attachment (falls back to text if the file is missing)."""
        if not self.enabled:
            return
        if not os.path.isfile(path) or os.path.getsize(path) > 14 * 1024 * 1024:
            return self.send(title, message, priority, tags)
        with open(path, "rb") as f:
            data = f.read()
        req = urllib.request.Request(self.url, data=data, method="PUT")
        req.add_header("Title", f"[{self.host}] {title}".encode("ascii", "replace").decode("ascii"))
        req.add_header("Message", message.encode("ascii", "replace").decode("ascii").replace("\n", " "))
        req.add_header("Filename", os.path.basename(path))
        req.add_header("Priority", str(self.PRIORITY.get(priority, 3)))
        if tags:
            req.add_header("Tags", ",".join(tags))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001
            log(f"(ntfy) image not sent ({e}); sending text only")
            self.send(title, message, priority, tags)

    def send(self, title, body, priority="default", tags=()):
        """Never raises: a notification problem must not kill a training run."""
        if not self.enabled:
            return
        # HTTP headers must be latin-1: keep the title plain ASCII, emoji go in Tags.
        safe_title = f"[{self.host}] {title}".encode("ascii", "replace").decode("ascii")
        req = urllib.request.Request(self.url, data=body.encode("utf-8"), method="POST")
        req.add_header("Title", safe_title)
        req.add_header("Priority", str(self.PRIORITY.get(priority, 3)))
        if tags:
            req.add_header("Tags", ",".join(tags))
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except Exception as e:  # noqa: BLE001
            log(f"(ntfy) notification not sent: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: pre-flight
# ─────────────────────────────────────────────────────────────────────────────
def nvidia_smi_query(fields, kind="gpu"):
    flag = "--query-gpu" if kind == "gpu" else "--query-compute-apps"
    res = run(["nvidia-smi", f"{flag}={','.join(fields)}", "--format=csv,noheader,nounits"],
              capture=True, check=False, timeout=60)
    if res.returncode != 0:
        return None
    rows = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            rows.append(dict(zip(fields, parts)))
    return rows


def parse_version(text):
    m = re.search(r"(\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def find_nvcc():
    cands = []
    if os.environ.get("CUDA_HOME"):
        cands.append(os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc"))
    w = shutil.which("nvcc")
    if w:
        cands.append(w)
    cands += sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True)
    cands += sorted(glob.glob("/opt/cuda*/bin/nvcc"), reverse=True)
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            res = run([c, "--version"], capture=True, check=False)
            m = re.search(r"release (\d+)\.(\d+)", res.stdout)
            if m:
                return {"path": c, "home": os.path.dirname(os.path.dirname(os.path.realpath(c))),
                        "version": (int(m.group(1)), int(m.group(2)))}
    return None


def nvcc_candidates_for(major):
    """All nvcc installs with a given CUDA major version (torch needs a match)."""
    out = []
    for c in sorted(glob.glob("/usr/local/cuda*/bin/nvcc"), reverse=True) + \
            sorted(glob.glob("/opt/cuda*/bin/nvcc"), reverse=True):
        res = run([c, "--version"], capture=True, check=False)
        m = re.search(r"release (\d+)\.(\d+)", res.stdout)
        if m and int(m.group(1)) == major:
            out.append({"path": c, "home": os.path.dirname(os.path.dirname(os.path.realpath(c))),
                        "version": (int(m.group(1)), int(m.group(2)))})
    return out


def python_candidates():
    """Pythons PyTorch 2.1 supports (3.8-3.11), best first."""
    seen, found = set(), []
    names = ["python3.10", "python3.11", "python3.9", "python3.8", "python3"]
    for n in names:
        p = shutil.which(n)
        if not p or os.path.realpath(p) in seen:
            continue
        seen.add(os.path.realpath(p))
        res = run([p, "-c", "import sys,venv;print('%d.%d'%sys.version_info[:2])"], capture=True, check=False)
        if res.returncode == 0:
            v = parse_version(res.stdout)
            if v and (3, 8) <= v <= (3, 11):
                found.append((p, v))
    return found


def preflight(args, state):
    if not sys.platform.startswith("linux"):
        raise LaunchError("This launcher targets the Linux GPU server (it found %s)." % sys.platform)
    if not shutil.which("nvidia-smi"):
        raise LaunchError("nvidia-smi not found. Run this on the GPU server with NVIDIA drivers installed.")

    gpus = nvidia_smi_query(["index", "name", "memory.total", "driver_version", "compute_cap"])
    if gpus is None:
        gpus = nvidia_smi_query(["index", "name", "memory.total", "driver_version"])
    if not gpus:
        raise LaunchError("nvidia-smi returned no GPUs.")
    state["gpu_names"] = {g["index"]: g["name"] for g in gpus}
    driver = parse_version(gpus[0]["driver_version"])
    state["driver"] = driver
    log(f"{len(gpus)} GPUs visible, driver {gpus[0]['driver_version']}: "
        f"{', '.join(sorted(set(g['name'] for g in gpus)))}")

    caps = [parse_version(g.get("compute_cap", "")) for g in gpus if g.get("compute_cap")]
    if caps and max(caps) >= (10, 0):
        raise LaunchError(
            "These GPUs are Blackwell (compute capability >= 10.0). PyTorch 2.1 / mmcv 2.1 and the "
            "selective_scan build flags in this repo do not support them yet. Tell Claude which GPUs "
            "the server has and the launcher will get a newer-stack profile.")
    if caps and min(caps) < (7, 0):
        log("WARNING: some GPUs are older than Volta (sm_70); the Mamba kernel is only built for "
            "sm_70/80/90 so those GPUs will be skipped by the kernel build.")

    if args.num_gpus > len(gpus):
        raise LaunchError(f"--num-gpus {args.num_gpus} but the server only has {len(gpus)} GPUs.")

    # CUDA flavour for the PyTorch wheels: must match nvcc's major version so the
    # selective_scan kernel can be compiled against it.
    nvcc = find_nvcc()
    cu = None
    if nvcc:
        log(f"nvcc {nvcc['version'][0]}.{nvcc['version'][1]} at {nvcc['path']}")
        if nvcc["version"][0] >= 12:
            cu = "cu121"
        elif nvcc["version"] >= (11, 8):
            cu = "cu118"
        else:
            log("nvcc is older than 11.8; looking for a newer CUDA toolkit...")
            newer = nvcc_candidates_for(12) or [c for c in nvcc_candidates_for(11) if c["version"] >= (11, 8)]
            if newer:
                nvcc = newer[0]
                cu = "cu121" if nvcc["version"][0] >= 12 else "cu118"
            else:
                nvcc = None
    if cu is None:
        if driver and driver >= (530, 0):
            cu = "cu121"
        elif driver and driver >= (520, 0):
            cu = "cu118"
        else:
            raise LaunchError(f"NVIDIA driver {driver} is too old for PyTorch 2.1 (need >= 520).")
    if cu == "cu121" and driver and driver < (530, 0):
        cu = "cu118"
    state["cu"] = cu
    state["nvcc"] = nvcc
    if not nvcc:
        log("WARNING: no CUDA toolkit (nvcc) found. The fast selective_scan kernel cannot be compiled "
            "unless a working one is already installed in the venv.")

    free_gb = shutil.disk_usage(REPO).free / 1e9
    log(f"Free disk next to the repo: {free_gb:.0f} GB")
    need = DATASETS[args.dataset]["disk_gb"]
    if free_gb < need and not os.path.exists(os.path.join(REPO, DATASETS[args.dataset]["coco_root"])):
        raise LaunchError(f"Only {free_gb:.1f} GB free. {DATASETS[args.dataset]['label']} needs ~{need} GB "
                          f"(venv ~7 GB, dataset, tiles, checkpoints).")

    for tool in ("gcc", "g++"):
        if not shutil.which(tool):
            log(f"WARNING: {tool} not found; compiling the CUDA kernel will fail.")

    for p in ["configs", "mmdet", "tools/train.py", "selective_scan", args.config]:
        if not os.path.exists(os.path.join(REPO, p)):
            raise LaunchError(f"Missing {p} — run launch_train.py from the UAVDet repo root.")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: GPU selection
# ─────────────────────────────────────────────────────────────────────────────
def gpu_snapshot(samples=3, interval=1.0):
    """Returns per-GPU stats; utilisation is the max over a few samples."""
    stats = {}
    for i in range(samples):
        rows = nvidia_smi_query(["index", "uuid", "memory.used", "memory.total", "utilization.gpu"])
        if rows is None:
            raise LaunchError("nvidia-smi query failed.")
        for r in rows:
            idx = int(r["index"])
            util = int(r["utilization.gpu"]) if r["utilization.gpu"].isdigit() else 100
            mem = int(float(r["memory.used"])) if r["memory.used"].replace(".", "").isdigit() else 10 ** 9
            s = stats.setdefault(idx, {"index": idx, "uuid": r["uuid"], "mem_used": 0,
                                       "mem_total": int(float(r["memory.total"])), "util": 0, "procs": 0})
            s["util"] = max(s["util"], util)
            s["mem_used"] = max(s["mem_used"], mem)
        if i < samples - 1:
            time.sleep(interval)
    apps = nvidia_smi_query(["gpu_uuid", "pid", "used_memory"], kind="apps") or []
    by_uuid = {s["uuid"]: s for s in stats.values()}
    for a in apps:
        if a["gpu_uuid"] in by_uuid:
            by_uuid[a["gpu_uuid"]]["procs"] += 1
    return sorted(stats.values(), key=lambda s: s["index"])


def pick_gpus(args):
    allowed = None
    if args.gpus:
        allowed = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    deadline = time.time() + args.wait_for_gpus * 60
    announced_wait = False
    while True:
        snap = gpu_snapshot()
        if allowed is not None:
            snap = [s for s in snap if s["index"] in allowed]
        free = [s for s in snap
                if s["procs"] == 0 and s["mem_used"] <= args.max_mem_used and s["util"] <= args.max_util]
        free.sort(key=lambda s: (s["mem_used"], s["util"], s["index"]))
        table = "\n".join(
            f"    GPU {s['index']}: {s['mem_used']:>6}/{s['mem_total']} MiB, util {s['util']:>3}%, "
            f"{s['procs']} proc(s){'  <- free' if s in free else ''}" for s in snap)
        if len(free) >= args.num_gpus:
            chosen = sorted(s["index"] for s in free[:args.num_gpus])
            log("GPU status:\n" + table)
            return chosen, table
        if time.time() >= deadline:
            raise LaunchError(
                f"Only {len(free)} free GPU(s), need {args.num_gpus}.\n{table}\n"
                f"Use --wait-for-gpus MINUTES to wait, lower --num-gpus, or relax "
                f"--max-mem-used / --max-util.")
        if not announced_wait:
            log(f"Only {len(free)} free GPU(s); waiting up to {args.wait_for_gpus} min for {args.num_gpus}...\n"
                + table)
            announced_wait = True
        time.sleep(60)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3-5: virtualenv, dependencies, CUDA kernel
# ─────────────────────────────────────────────────────────────────────────────
PROBE = r"""
import json, sys
out = {"python": "%d.%d" % sys.version_info[:2]}
def tryver(name, attr="__version__"):
    try:
        mod = __import__(name)
        out[name] = getattr(mod, attr, "ok")
    except Exception as e:
        out[name] = None
        out[name + "_err"] = str(e)[:300]
for m in ["torch", "torchvision", "mmengine", "mmcv", "numpy", "cv2", "einops", "timm",
          "pycocotools", "scipy", "shapely", "terminaltables", "ninja", "packaging", "six",
          "matplotlib", "tqdm", "PIL", "tensorboard"]:
    tryver(m)
try:
    import torch
    out["cuda_ok"] = bool(torch.cuda.is_available())
    out["torch_cuda"] = torch.version.cuda
except Exception:
    out["cuda_ok"] = False
try:
    import mmcv.ops  # noqa
    from mmcv.ops import nms  # noqa
    import mmcv._ext  # noqa
    out["mmcv_ops"] = True
except Exception as e:
    out["mmcv_ops"] = False
    out["mmcv_ops_err"] = str(e)[:300]
try:
    import selective_scan_cuda_core  # noqa
    out["scan_kernel"] = True
except Exception as e:
    out["scan_kernel"] = False
    out["scan_kernel_err"] = str(e)[:300]
print("PROBE_JSON:" + json.dumps(out))
"""


def probe_env(py, env):
    res = run([py, "-c", PROBE], capture=True, check=False, env=env, cwd="/")
    for line in res.stdout.splitlines():
        if line.startswith("PROBE_JSON:"):
            return json.loads(line[len("PROBE_JSON:"):])
    return {}


def venv_python(venv):
    return os.path.join(venv, "bin", "python")


def setup_venv(args, state):
    cands = []
    if args.venv:
        cands.append(os.path.abspath(os.path.expanduser(args.venv)))
    else:
        if os.environ.get("VIRTUAL_ENV"):
            cands.append(os.environ["VIRTUAL_ENV"])
        cands += [os.path.join(REPO, ".venv"), os.path.join(REPO, "venv"),
                  os.path.abspath(os.path.join(REPO, "..", "venv"))]
    for c in cands:
        py = venv_python(c)
        if os.path.exists(py):
            info = probe_env(py, os.environ.copy())
            if info.get("torch") and info.get("cuda_ok") and info.get("mmcv") and info.get("mmengine"):
                log(f"Reusing working virtualenv {c} (torch {info['torch']}, mmcv {info['mmcv']}).")
                state["venv"] = c
                return
            if c == (os.path.abspath(os.path.expanduser(args.venv)) if args.venv else os.path.join(REPO, ".venv")):
                log(f"Virtualenv {c} exists but is incomplete; will finish installing into it.")
                state["venv"] = c
                return
            log(f"Skipping {c}: torch/mmcv/CUDA not usable there.")

    target = os.path.abspath(os.path.expanduser(args.venv)) if args.venv else os.path.join(REPO, ".venv")
    pys = python_candidates()
    if pys:
        py, v = pys[0]
        log(f"Creating virtualenv at {target} with {py} (Python {v[0]}.{v[1]})")
        res = run([py, "-m", "venv", target], check=False, capture=True)
        if res.returncode != 0:
            raise LaunchError(
                f"python -m venv failed:\n{res.stderr.strip()}\n"
                f"On Ubuntu: sudo apt install python{v[0]}.{v[1]}-venv  (or install 'uv' and re-run).")
    elif shutil.which("uv"):
        log(f"No system Python 3.8-3.11 found; creating {target} with uv (Python 3.10)")
        run(["uv", "venv", "--seed", "--python", "3.10", target])
    else:
        raise LaunchError(
            "PyTorch 2.1 needs Python 3.8-3.11 and none was found. Install one (e.g. "
            "'sudo apt install python3.10-venv') or install uv: "
            "curl -LsSf https://astral.sh/uv/install.sh | sh")
    state["venv"] = target
    run([venv_python(target), "-m", "pip", "install", "-q", "--upgrade", "pip", "setuptools<70", "wheel"])


def pip(state, *pkgs, extra=(), check=True):
    cmd = [venv_python(state["venv"]), "-m", "pip", "install", "--disable-pip-version-check",
           "--progress-bar", "off"] + list(extra) + list(pkgs)
    log("pip install " + " ".join(list(extra) + list(pkgs)))
    return run(cmd, check=check, env=build_env(state))


def build_env(state):
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = state["venv"]
    env["PATH"] = os.path.join(state["venv"], "bin") + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONHOME", None)
    nvcc = state.get("nvcc")
    if nvcc:
        env["CUDA_HOME"] = nvcc["home"]
        env["PATH"] = os.path.join(nvcc["home"], "bin") + os.pathsep + env["PATH"]
        env["LD_LIBRARY_PATH"] = os.path.join(nvcc["home"], "lib64") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["MAX_JOBS"] = str(min(cpu_budget(), 16))
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    return env


def install_deps(args, state):
    py = venv_python(state["venv"])
    env = build_env(state)
    info = probe_env(py, env)
    cu = state["cu"]

    if not (info.get("torch") and info.get("cuda_ok")):
        pip(state, f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}",
            extra=["--index-url", f"https://download.pytorch.org/whl/{cu}"])
        info = probe_env(py, env)
        if not info.get("cuda_ok"):
            raise LaunchError(f"PyTorch installed but CUDA is not usable: {info.get('torch_err', '')}")
    log(f"torch {info['torch']} (CUDA {info.get('torch_cuda')})")

    # (import name, pip requirement). Only what is missing gets installed, so a working
    # existing venv is left alone.
    base = [("einops", "einops"), ("timm", "timm"), ("pycocotools", "pycocotools"), ("scipy", "scipy"),
            ("shapely", "shapely"), ("terminaltables", "terminaltables"), ("six", "six"),
            ("matplotlib", "matplotlib"), ("tqdm", "tqdm"), ("ninja", "ninja"), ("packaging", "packaging"),
            ("PIL", "pillow"), ("mmengine", "mmengine>=0.10.3,<1.0.0"), ("tensorboard", "tensorboard")]
    missing = [spec for mod, spec in base if info.get(mod) is None]
    # torch 2.1 wheels are built against numpy 1.x
    if info["torch"].startswith("2.1") and (info.get("numpy") is None or info["numpy"].startswith("2")):
        missing.append("numpy<2")
    if missing:
        pip(state, *sorted(set(missing)))

    info = probe_env(py, env)
    if not info.get("mmcv") or not info.get("mmcv_ops"):
        torch_mm = ".".join(info["torch"].split("+")[0].split(".")[:2])
        index = f"https://download.openmmlab.com/mmcv/dist/{cu}/torch{torch_mm}/index.html"
        ok = pip(state, f"mmcv=={MMCV_VERSION}", extra=["-f", index, "--only-binary", "mmcv"],
                 check=False).returncode == 0
        info = probe_env(py, env)
        if not (ok and info.get("mmcv_ops")):
            log("No prebuilt mmcv wheel available; building mmcv with CUDA ops from source "
                "(one-time, 10-30 min)...")
            env2 = build_env(state)
            env2.update({"MMCV_WITH_OPS": "1", "FORCE_CUDA": "1"})
            run([py, "-m", "pip", "install", "--no-build-isolation", f"mmcv=={MMCV_VERSION}"],
                env=env2, check=False)
            info = probe_env(py, env)
        if not info.get("mmcv_ops"):
            log("WARNING: mmcv CUDA ops unavailable; falling back to mmcv-lite. tools/train.py has a "
                "torchvision NMS fallback, but validation will be slower.")
            pip(state, f"mmcv-lite=={MMCV_VERSION}", check=False)
            info = probe_env(py, env)
            if not info.get("mmcv"):
                raise LaunchError("Could not install mmcv: " + info.get("mmcv_err", ""))
    log(f"mmcv {info['mmcv']} (CUDA ops: {'yes' if info.get('mmcv_ops') else 'NO'}), "
        f"mmengine {info.get('mmengine')}")

    # opencv-python (pulled in by mmcv) needs libGL, which headless servers often lack.
    if info.get("cv2") is None:
        log("cv2 failed to import (" + info.get("cv2_err", "")[:120] + "); switching to opencv-python-headless")
        run([py, "-m", "pip", "uninstall", "-y", "opencv-python"], check=False, env=env)
        pip(state, "opencv-python-headless<4.11")
        info = probe_env(py, env)
        if info.get("cv2") is None:
            raise LaunchError("OpenCV still fails to import: " + info.get("cv2_err", ""))
    state["mmcv_ops"] = bool(info.get("mmcv_ops"))


def build_scan_kernel(args, state):
    py = venv_python(state["venv"])
    env = build_env(state)
    info = probe_env(py, env)
    if info.get("scan_kernel"):
        log("selective_scan CUDA kernel already built.")
        state["scan_kernel"] = True
        return
    torch_cuda_major = int(str(info.get("torch_cuda") or "0").split(".")[0])
    nvcc = state.get("nvcc")
    if nvcc and nvcc["version"][0] != torch_cuda_major:
        alt = nvcc_candidates_for(torch_cuda_major)
        if alt:
            state["nvcc"] = nvcc = alt[0]
            env = build_env(state)
        else:
            nvcc = None
            log(f"No CUDA {torch_cuda_major}.x toolkit found to match torch's CUDA {info.get('torch_cuda')}.")
    if nvcc:
        log(f"Compiling selective_scan with {nvcc['path']} (one-time, ~5-15 min)...")
        res = run([py, "-m", "pip", "install", "--no-build-isolation", "-v", "."],
                  cwd=os.path.join(REPO, "selective_scan"), env=env, check=False, capture=True)
        if res.returncode != 0:
            tail = "\n".join((res.stdout + res.stderr).splitlines()[-30:])
            log("selective_scan build failed:\n" + tail)
        info = probe_env(py, env)
    state["scan_kernel"] = bool(info.get("scan_kernel"))
    if not state["scan_kernel"]:
        msg = ("The selective_scan CUDA kernel is not available, so the Mamba blocks would run the "
               "pure-PyTorch reference scan, which is many times slower. Fix: install a CUDA "
               f"{torch_cuda_major}.x toolkit (nvcc) and re-run, or set CUDA_HOME to it.")
        if args.allow_scan_fallback:
            log("WARNING: " + msg + " Continuing because --allow-scan-fallback was given.")
        else:
            raise LaunchError(msg + " To train anyway (slow), add --allow-scan-fallback.")


def run_unit_tests(args, state):
    test = os.path.join(REPO, "tests", "test_v1_modules.py")
    if not os.path.exists(test):
        log("tests/test_v1_modules.py not found; skipping.")
        return
    env = build_env(state)
    env["CUDA_VISIBLE_DEVICES"] = ""  # keep the tests off the GPUs other people are using
    res = run([venv_python(state["venv"]), test], env=env, cwd=REPO, check=False, capture=True, timeout=1800)
    tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-15:])
    if res.returncode != 0:
        raise LaunchError("UAVDet V1 unit tests failed:\n" + tail)
    log("V1 unit tests passed.\n" + tail)


# ─────────────────────────────────────────────────────────────────────────────
# Step 7: dataset
# ─────────────────────────────────────────────────────────────────────────────
def coco_ready(root, splits=None):
    splits = splits or DATASETS["visdrone"]["splits"]
    for img_sub, ann_sub in splits.values():
        ann, img = os.path.join(root, ann_sub), os.path.join(root, img_sub)
        if not (os.path.isfile(ann) and os.path.isdir(img) and os.listdir(img)):
            return False
    return True


def find_visdrone_split(root, split):
    """Return (images_dir, annotations_dir) for a raw VisDrone split under root, if present."""
    for base in (os.path.join(root, VISDRONE_DIRNAMES[split]), os.path.join(root, split)):
        imgs, anns = os.path.join(base, "images"), os.path.join(base, "annotations")
        if os.path.isdir(imgs) and os.path.isdir(anns):
            return imgs, anns
    return None


def download(url, dest):
    tmp = dest + ".part"
    log(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done, last = 0, time.time()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 10:
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                log(f"  {done / 1e6:.0f} MB{pct}")
                last = time.time()
    if total and done != total:
        raise LaunchError(f"Download of {url} was truncated ({done}/{total} bytes).")
    os.replace(tmp, dest)


def prepare_dataset(args, state):
    if args.dataset == "dota1.0":
        return prepare_dota(args, state)
    coco_root = os.path.join(REPO, "data", "coco")
    if coco_ready(coco_root) and not args.rebuild_annotations:
        log(f"Dataset already prepared at {coco_root}")
        return
    raw_root = os.path.abspath(os.path.expanduser(args.data_dir))
    os.makedirs(raw_root, exist_ok=True)

    for split in ("train", "val", "test"):
        if find_visdrone_split(raw_root, split):
            continue
        if split == "test" and args.skip_test_split:
            continue
        zpath = os.path.join(raw_root, os.path.basename(VISDRONE_URLS[split]))
        if not (os.path.exists(zpath) and zipfile.is_zipfile(zpath)):
            download(VISDRONE_URLS[split], zpath)
        log(f"Extracting {os.path.basename(zpath)}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_root)
        if not find_visdrone_split(raw_root, split):
            raise LaunchError(f"Extracted {zpath} but could not find images/ and annotations/ for {split}.")
        if not args.keep_zips:
            os.remove(zpath)

    os.makedirs(os.path.join(coco_root, "annotations"), exist_ok=True)
    py = venv_python(state["venv"])
    for split in ("train", "val", "test"):
        found = find_visdrone_split(raw_root, split)
        if not found:
            continue
        imgs, anns = found
        link = os.path.join(coco_root, COCO_SPLITS[split])
        if os.path.islink(link) and os.path.realpath(link) != os.path.realpath(imgs):
            os.remove(link)
        if not os.path.exists(link):
            os.symlink(imgs, link)
        out = os.path.join(coco_root, "annotations", f"instances_{COCO_SPLITS[split]}.json")
        if not os.path.exists(out) or args.rebuild_annotations:
            # Uses the venv's Pillow to read image sizes.
            run([py, os.path.abspath(__file__), "_convert", imgs, anns, out], env=build_env(state))
    if not coco_ready(coco_root):
        raise LaunchError(f"Dataset preparation finished but {coco_root} is still incomplete.")
    log(f"Dataset ready at {coco_root} (images symlinked from {raw_root})")


def convert_visdrone_to_coco(img_dir, ann_dir, out_json):
    """VisDrone-DET txt -> COCO json. Same rules as setup_uavdet_server.py so results stay
    comparable: classes 1-10 kept, 0 (ignored regions) and 11 (others) dropped."""
    from PIL import Image  # only available inside the venv
    images, annotations, ann_id = [], [], 1
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png")))
    for img_id, fn in enumerate(files, start=1):
        with Image.open(os.path.join(img_dir, fn)) as im:
            w_img, h_img = im.size
        images.append({"id": img_id, "file_name": fn, "width": w_img, "height": h_img})
        txt = os.path.join(ann_dir, os.path.splitext(fn)[0] + ".txt")
        if not os.path.exists(txt):
            continue
        with open(txt, encoding="utf-8") as f:
            for line in f:
                p = line.strip().rstrip(",").split(",")
                if len(p) < 6:
                    continue
                try:
                    x, y, w, h = map(float, p[:4])
                    cat = int(p[5])
                except ValueError:
                    continue
                if 1 <= cat <= 10 and w > 0 and h > 0:
                    annotations.append({"id": ann_id, "image_id": img_id, "category_id": cat,
                                        "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0, "ignore": 0})
                    ann_id += 1
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(VISDRONE_CLASSES)]
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": cats}, f)
    os.replace(out_json + ".tmp", out_json)
    print(f"[convert] {out_json}: {len(images)} images, {len(annotations)} boxes", flush=True)


# ── DOTA v1.0 ────────────────────────────────────────────────────────────────
def find_dota_split(raw_root, split):
    """Return (images_dir, original_labels_dir) for a DOTA split, if present."""
    for base in (os.path.join(raw_root, "DOTAv1"), raw_root):
        imgs = os.path.join(base, "images", split)
        for lab in ("labelTxt", f"{split}_original"):
            lbl = os.path.join(base, "labels", lab) if lab != "labelTxt" else os.path.join(base, split, "labelTxt")
            if os.path.isdir(imgs) and os.path.isdir(lbl):
                return imgs, lbl
        # Official layout: <split>/images + <split>/labelTxt
        imgs2, lbl2 = os.path.join(base, split, "images"), os.path.join(base, split, "labelTxt")
        if os.path.isdir(imgs2) and os.path.isdir(lbl2):
            return imgs2, lbl2
    return None


def prepare_dota(args, state):
    info = DATASETS["dota1.0"]
    coco_root = os.path.join(REPO, info["coco_root"])
    if coco_ready(coco_root, info["splits"]) and not args.rebuild_annotations:
        log(f"DOTA tiles already prepared at {coco_root}")
        return
    raw_root = os.path.abspath(os.path.expanduser(args.data_dir))
    os.makedirs(raw_root, exist_ok=True)
    if not (find_dota_split(raw_root, "train") and find_dota_split(raw_root, "val")):
        zpath = os.path.join(raw_root, "DOTAv1.zip")
        if not (os.path.exists(zpath) and zipfile.is_zipfile(zpath)):
            download(DOTA_URL, zpath)
        log("Extracting DOTAv1.zip (~2 GB)...")
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if "/images/test/" not in m]  # test has no labels
            z.extractall(raw_root, members)
        if not args.keep_zips:
            os.remove(zpath)
    tiles_root = os.path.join(raw_root, f"tiles_{args.dota_tile}_gap{args.dota_gap}")
    os.makedirs(os.path.join(tiles_root, "annotations"), exist_ok=True)
    py = venv_python(state["venv"])
    for split in ("train", "val"):
        found = find_dota_split(raw_root, split)
        if not found:
            raise LaunchError(f"Could not find DOTA {split} images/labels under {raw_root}.")
        out_json = os.path.join(tiles_root, "annotations", f"instances_{split}.json")
        if os.path.exists(out_json) and not args.rebuild_annotations:
            continue
        log(f"Cutting DOTA {split} into {args.dota_tile}px tiles (overlap {args.dota_gap}px)...")
        run([py, os.path.abspath(__file__), "_split_dota", found[0], found[1],
             os.path.join(tiles_root, split), out_json, str(args.dota_tile), str(args.dota_gap),
             "1" if split == "val" else "0"], env=build_env(state))
    if os.path.islink(coco_root) or os.path.exists(coco_root):
        if os.path.islink(coco_root):
            os.remove(coco_root)
        else:
            raise LaunchError(f"{coco_root} exists and is not a symlink; move it away and re-run.")
    os.makedirs(os.path.dirname(coco_root), exist_ok=True)
    os.symlink(tiles_root, coco_root)
    if not coco_ready(coco_root, info["splits"]):
        raise LaunchError(f"DOTA preparation finished but {coco_root} is incomplete.")
    log(f"DOTA ready at {coco_root} -> {tiles_root}")


def _tile_one(job):
    img_path, lbl_path, out_dir, tile, gap, keep_empty = job
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    objs = []
    if os.path.exists(lbl_path):
        with open(lbl_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.split()
                if len(p) < 9 or p[8] not in DOTA_CLASSES:
                    continue  # header lines (imagesource:, gsd:) and unknown classes
                try:
                    xy = list(map(float, p[:8]))
                except ValueError:
                    continue
                xs, ys = xy[0::2], xy[1::2]
                difficult = len(p) > 9 and p[9].strip() == "1"
                objs.append((min(xs), min(ys), max(xs), max(ys), DOTA_CLASSES.index(p[8]) + 1, difficult))
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        stride = tile - gap

        def starts(n):
            if n <= tile:
                return [0]
            s = list(range(0, n - tile + 1, stride))
            if s[-1] + tile < n:
                s.append(n - tile)
            return s

        stem = os.path.splitext(os.path.basename(img_path))[0]
        results = []
        for y0 in starts(H):
            for x0 in starts(W):
                x1, y1 = min(x0 + tile, W), min(y0 + tile, H)
                anns = []
                for bx0, by0, bx1, by1, cat, diff in objs:
                    area = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
                    ix0, iy0, ix1, iy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
                    iw, ih = ix1 - ix0, iy1 - iy0
                    if iw < 2 or ih < 2 or area <= 0 or iw * ih / area < 0.7:
                        continue
                    anns.append(([ix0 - x0, iy0 - y0, iw, ih], cat, diff))
                if not anns and not keep_empty:
                    continue
                name = f"{stem}__{x0}__{y0}.jpg"
                im.crop((x0, y0, x1, y1)).save(os.path.join(out_dir, name), quality=95)
                results.append((name, x1 - x0, y1 - y0, anns))
    return results


def split_dota(img_dir, lbl_dir, out_dir, out_json, tile, gap, keep_empty):
    import multiprocessing as mp
    tile, gap, keep_empty = int(tile), int(gap), keep_empty == "1"
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for fn in sorted(os.listdir(img_dir)):
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".bmp")):
            stem = os.path.splitext(fn)[0]
            jobs.append((os.path.join(img_dir, fn), os.path.join(lbl_dir, stem + ".txt"),
                         out_dir, tile, gap, keep_empty))
    images, annotations, ann_id = [], [], 1
    t0 = time.time()
    with mp.Pool(max(1, min(cpu_budget(), 16))) as pool:
        for k, res in enumerate(pool.imap(_tile_one, jobs, chunksize=4), start=1):
            for name, w, h, anns in res:
                img_id = len(images) + 1
                images.append({"id": img_id, "file_name": name, "width": w, "height": h})
                for box, cat, diff in anns:
                    annotations.append({"id": ann_id, "image_id": img_id, "category_id": cat, "bbox": box,
                                        "area": box[2] * box[3], "iscrowd": int(diff), "ignore": int(diff)})
                    ann_id += 1
            if k % 100 == 0:
                print(f"[split] {k}/{len(jobs)} images, {len(images)} tiles, {time.time() - t0:.0f}s", flush=True)
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(DOTA_CLASSES)]
    with open(out_json + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations, "categories": cats}, f)
    os.replace(out_json + ".tmp", out_json)
    print(f"[split] {out_json}: {len(jobs)} images -> {len(images)} tiles, {len(annotations)} boxes", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 8: training + supervision
# ─────────────────────────────────────────────────────────────────────────────
RE_TRAIN = re.compile(r"Epoch\(train\)\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\]")
RE_ETA = re.compile(r"eta:\s*((?:\d+ days?, )?\d+:\d{2}:\d{2})")
RE_VAL_MAP = re.compile(r"Epoch\(val\)\s*\[(\d+)\].*?coco/bbox_mAP:\s*([0-9.]+)")
RE_VAL_MAP50 = re.compile(r"coco/bbox_mAP_50:\s*([0-9.]+)")
RE_VAL_MAPS = re.compile(r"coco/bbox_mAP_s:\s*([0-9.]+)")
RE_LOSS = re.compile(r"\bloss:\s*([0-9.]+)")
OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "[UAVDET_OOM_DETECTED]", "[UAVDET_OOM_RETRY]")
WORKER_MARKERS = ("DataLoader worker (pid", "Bus error", "unable to write to file </torch_",
                  "Too many open files", "No space left on device", "ConnectionResetError")


def read_max_epochs(state, config, cfg_options):
    code = ("import sys;from mmengine.config import Config;c=Config.fromfile(sys.argv[1]);"
            "o=[a for a in sys.argv[2:]];"
            "from mmengine.config import DictAction;import argparse;"
            "p=argparse.ArgumentParser();p.add_argument('--o',nargs='+',action=DictAction);"
            "c.merge_from_dict(p.parse_args(['--o']+o).o if o else {});"
            "print('MAXEP', c.train_cfg.get('max_epochs', 0)); print('WD', c.get('work_dir',''))")
    res = run([venv_python(state["venv"]), "-c", code, config] + cfg_options, capture=True, check=False,
              env=build_env(state), cwd=REPO)
    ep, wd = 0, ""
    for line in res.stdout.splitlines():
        if line.startswith("MAXEP"):
            ep = int(line.split()[1])
        elif line.startswith("WD"):
            wd = line[3:].strip()
    return ep, wd


RE_SANITY = re.compile(r"\[Validation Output @ Iter (\d+) \(Epoch (\d+)\)\]")
RE_SANITY_DET = re.compile(r"Detections\s*:\s*GT Objects=(\d+).*?Preds\(>=[0-9.]+\)=(\d+)")
RE_SANITY_PR = re.compile(r"Precision=([0-9.]+)%, Recall=([0-9.]+)%")
RE_SANITY_CONF = re.compile(r"Confidence\s*:\s*max=([0-9.]+)")
RE_SANITY_SAVED = re.compile(r"Saved PNGs\s*:\s*(\S+)/\*_iter(\d+)_")


class Monitor:
    """Parses training output and sends one notification per finished epoch."""

    def __init__(self, args, notifier, max_epochs, label="UAVDet"):
        self.args, self.n, self.max_epochs, self.label = args, notifier, max_epochs, label
        self.epoch = 0
        self.iter = 0
        self.iters_per_epoch = 0
        self.eta = None
        self.loss = None
        self.best = None    # (mAP, epoch, mAP50, mAP_s)
        self.latest = None  # same shape, most recent validation
        self.last_sent = 0
        self.epoch_started = time.time()
        self.last_output = time.time()
        self.stall_alerted = False
        self.tail = collections.deque(maxlen=60)
        self.oom = False
        self.worker_crash = False
        self.gpus = ""
        self.sanity = {}
        self.lock = threading.Lock()

    def feed(self, line):
        with self.lock:
            self.last_output = time.time()
            if self.stall_alerted:
                self.stall_alerted = False
                self.n.send(f"{self.label}: output resumed", f"Epoch {self.epoch}. Output resumed after a stall.",
                            priority="low", tags=("arrows_counterclockwise",))
        self.tail.append(line.rstrip())
        if any(m in line for m in OOM_MARKERS):
            self.oom = True
        if any(m in line for m in WORKER_MARKERS):
            self.worker_crash = True
        m = RE_TRAIN.search(line)
        if m:
            ep = int(m.group(1))
            if self.last_sent == 0 and self.epoch == 0:
                self.last_sent = ep - 1  # after a resume, start counting from here
            elif ep > self.epoch and self.epoch > self.last_sent:
                self._send_epoch(self.epoch)  # previous epoch had no validation
            if ep != self.epoch:
                self.epoch_started = time.time() if self.epoch else self.epoch_started
            self.epoch, self.iter, self.iters_per_epoch = ep, int(m.group(2)), int(m.group(3))
            e = RE_ETA.search(line)
            if e:
                self.eta = e.group(1)
            lm = RE_LOSS.search(line)
            if lm:
                self.loss = float(lm.group(1))
        self._sanity(line)
        m = RE_VAL_MAP.search(line)
        if m:
            ep, mAP = int(m.group(1)), float(m.group(2))
            m50 = RE_VAL_MAP50.search(line)
            ms = RE_VAL_MAPS.search(line)
            self.latest = (mAP, ep, float(m50.group(1)) if m50 else None, float(ms.group(1)) if ms else None)
            if self.best is None or mAP > self.best[0]:
                self.best = self.latest
            if ep > self.last_sent:
                self._send_epoch(ep)

    def _sanity(self, line):
        """Early sanity-check images from PeriodicBatchVisualizationHook -> phone."""
        m = RE_SANITY.search(line)
        if m:
            self.sanity = {"iter": int(m.group(1)), "epoch": int(m.group(2))}
            return
        if not self.sanity:
            return
        for rx, keys in ((RE_SANITY_DET, ("gt", "preds")), (RE_SANITY_PR, ("prec", "rec")),
                         (RE_SANITY_CONF, ("conf",))):
            mm = rx.search(line)
            if mm:
                self.sanity.update(zip(keys, mm.groups()))
        mm = RE_SANITY_SAVED.search(line)
        if mm:
            d = mm.group(1)
            d = os.path.normpath(d if os.path.isabs(d) else os.path.join(REPO, d))
            it = int(mm.group(2))
            sv = self.sanity
            msg = (f"Iter {it} (epoch {sv.get('epoch', '?')}): {sv.get('preds', '?')} confident boxes vs "
                   f"{sv.get('gt', '?')} ground-truth objects on 4 fixed val images. "
                   f"Precision {sv.get('prec', '?')}%, recall {sv.get('rec', '?')}%, max score "
                   f"{sv.get('conf', '?')}. Panels: GT | LoG prior | predictions | errors | Mamba route. "
                   f"Full PNGs: {d}")
            self.n.send_file(f"{self.label} sanity check, iter {it}", msg,
                             os.path.join(d, f"preview_iter{it}.jpg"), priority="low", tags=("framed_picture",))
            self.sanity = {}

    @staticmethod
    def fmt(r):
        mAP, ep, m50, ms = r
        s = f"mAP {mAP * 100:.1f}"
        if m50 is not None:
            s += f" | mAP50 {m50 * 100:.1f}"
        if ms is not None:
            s += f" | mAP_small {ms * 100:.1f}"
        return s + f" (epoch {ep})"

    def best_str(self):
        return ("best " + self.fmt(self.best)) if self.best else "no validation yet"

    def _eta_text(self):
        if not self.eta:
            return "unknown"
        m = re.match(r"(?:(\d+) days?, )?(\d+):(\d{2}):(\d{2})", self.eta)
        if not m:
            return self.eta
        secs = int(m.group(1) or 0) * 86400 + int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        done = _dt.datetime.now() + _dt.timedelta(seconds=secs)
        return f"{human_duration(secs)} (around {done.strftime('%a %H:%M')} server time)"

    def _send_epoch(self, ep):
        self.last_sent = ep
        took = time.time() - self.epoch_started
        total = self.max_epochs or "?"
        pct = f" ({100 * ep / self.max_epochs:.0f}%)" if self.max_epochs else ""
        lines = [f"Status: training, epoch {ep}/{total} done{pct}, epoch took {human_duration(took)}"]
        if self.loss is not None:
            lines.append(f"Train loss: {self.loss:.4f}")
        if self.latest and self.latest[1] == ep:
            lines.append("Val now: " + self.fmt(self.latest))
        elif self.latest:
            lines.append("Last val: " + self.fmt(self.latest))
        else:
            lines.append("Val: not run yet")
        if self.best:
            lines.append("Best: " + self.fmt(self.best))
        lines.append(f"ETA: {self._eta_text()}")
        if self.gpus:
            lines.append(f"GPUs: {self.gpus}")
        score = f" | mAP {self.latest[0] * 100:.1f}" if self.latest else ""
        self.n.send(f"{self.label} epoch {ep}/{total}{score}", "\n".join(lines),
                    priority=self.args.epoch_priority, tags=("bar_chart",))

    def watchdog(self, proc, stop_event):
        limit = self.args.stall_minutes * 60
        while not stop_event.wait(30):
            if proc.poll() is not None:
                return
            with self.lock:
                idle = time.time() - self.last_output
                if idle > limit and not self.stall_alerted:
                    self.stall_alerted = True
                    self.n.send(f"{self.label} looks stuck",
                                f"No training output for {int(idle // 60)} min (epoch {self.epoch}, "
                                f"iter {self.iter}/{self.iters_per_epoch}). Possible NCCL hang or a full disk. "
                                f"Process still alive; check the log.",
                                priority="high", tags=("warning",))


def launch_training(args, state, notifier):
    cfg_path = os.path.join(REPO, args.config)
    ngpu = args.num_gpus
    bs = args.batch_size
    accum = max(1, -(-args.effective_batch // (bs * ngpu)))
    cpus = cpu_budget()
    workers = args.workers if args.workers is not None else max(2, min(10, cpus // ngpu - 1))

    attempt, max_attempts = 0, args.max_retries + 1
    resume = args.resume
    mon = None  # one monitor across retries so milestones / best-mAP state carry over
    t0 = time.time()
    gpu_table = state.get("gpu_table", "")

    while attempt < max_attempts:
        attempt += 1
        # Re-check the GPUs right before launching: setup can take a long time on a shared box.
        if attempt == 1 or args.repick_on_retry:
            gpus, gpu_table = pick_gpus(args)
            state["gpus"] = gpus
        gpus = state["gpus"]
        cfg_opts = [
            f"train_dataloader.batch_size={bs}",
            f"val_dataloader.batch_size={bs}",
            f"test_dataloader.batch_size={bs}",
            f"optim_wrapper.accumulative_counts={accum}",
            f"train_dataloader.num_workers={workers}",
            f"train_dataloader.persistent_workers={'True' if workers > 0 else 'False'}",
            f"val_dataloader.num_workers={min(workers, 4)}",
            f"val_dataloader.persistent_workers={'True' if workers > 0 else 'False'}",
        ]
        if workers == 0:
            cfg_opts.append("train_dataloader.prefetch_factor=None")
        if args.epochs:
            cfg_opts.append(f"train_cfg.max_epochs={args.epochs}")
        if args.val_interval:
            cfg_opts.append(f"train_cfg.val_interval={args.val_interval}")
        cfg_opts += args.cfg_options or []

        max_epochs, work_dir = read_max_epochs(state, cfg_path, cfg_opts)
        if args.work_dir:
            work_dir = args.work_dir

        env = build_env(state)
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # make CUDA ids match nvidia-smi ids
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
            "OMP_NUM_THREADS": str(max(1, min(4, cpus // ngpu // 2))),
            "MKL_NUM_THREADS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",  # turn NCCL hangs into errors
            "NCCL_ASYNC_ERROR_HANDLING": "1",
            "UAVDET_SKIP_BS_PROBE": "1",  # batch size is set explicitly below
            "PYTHONUNBUFFERED": "1",
        })
        torchrun = os.path.join(state["venv"], "bin", "torchrun")
        if ngpu > 1:
            # --standalone picks a free rendezvous port, so several jobs can share the server.
            cmd = [torchrun, "--standalone", f"--nproc_per_node={ngpu}",
                   "tools/train.py", cfg_path, "--launcher", "pytorch"]
        else:
            cmd = [venv_python(state["venv"]), "tools/train.py", cfg_path]
        if args.work_dir:
            cmd += ["--work-dir", args.work_dir]
        if resume:
            cmd.append("--resume")
        cmd += ["--cfg-options"] + cfg_opts

        summary = (f"{DATASETS[args.dataset]['label']}, {args.config}. GPUs {','.join(map(str, gpus))} ({state['gpu_names'].get(str(gpus[0]), 'GPU')}), "
                   f"batch {bs}/GPU x {ngpu} x accum {accum} = {bs * ngpu * accum}, "
                   f"{workers} workers/GPU, {max_epochs or '?'} epochs, "
                   f"Mamba kernel {'CUDA' if state.get('scan_kernel') else 'FALLBACK (slow)'}"
                   f"{'' if state.get('mmcv_ops', True) else ', mmcv-lite'}"
                   f"{', resuming' if resume else ''}. Work dir: {work_dir}")
        log("Launching:\n  " + " ".join(cmd) + "\n  " + summary)
        if attempt == 1:
            notifier.send(f"{LABEL} training started", summary, priority="default", tags=("rocket",))

        if args.dry_run:
            log("--dry-run: not starting training.")
            return 0

        if mon is None:
            mon = Monitor(args, notifier, max_epochs, label=LABEL)
        mon.max_epochs = max_epochs
        mon.gpus = ",".join(map(str, gpus))
        mon.tail.clear()
        mon.oom = mon.worker_crash = mon.stall_alerted = False
        mon.last_output = time.time()
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, errors="replace", start_new_session=True)
        state["proc"] = proc
        stop = threading.Event()
        threading.Thread(target=mon.watchdog, args=(proc, stop), daemon=True).start()
        for line in proc.stdout:
            sys.stdout.write(line)
            mon.feed(line)
        rc = proc.wait()
        stop.set()
        state["proc"] = None

        if rc == 0:
            notifier.send(f"{LABEL} training finished",
                          f"Done in {human_duration(time.time() - t0)}. {mon.best_str()}. "
                          f"Checkpoints: {work_dir}", priority="default", tags=("white_check_mark",))
            log(f"Training finished. {mon.best_str()}")
            return 0

        if state.get("stopping"):
            return rc

        last_err = next((l for l in reversed(mon.tail) if re.search(r"Error|error:|Exception", l)),
                        mon.tail[-1] if mon.tail else "no output")
        if attempt < max_attempts and (mon.oom or rc == 88) and bs > 1:
            bs = max(1, bs // 2)
            accum = max(1, -(-args.effective_batch // (bs * ngpu)))
            reason = f"out of GPU memory; retrying with batch {bs}/GPU x accum {accum} (same effective batch)"
        elif attempt < max_attempts and mon.worker_crash and workers > 0:
            workers = workers // 2
            reason = f"DataLoader worker crash; retrying with {workers} workers/GPU"
        elif attempt < max_attempts and mon.epoch >= 1 and args.retry_on_crash:
            reason = "crashed; resuming from the last checkpoint"
        else:
            notifier.send(f"{LABEL} training FAILED",
                          f"Exit code {rc} at epoch {mon.epoch} after {human_duration(time.time() - t0)}. "
                          f"{mon.best_str()}.\nLast error: {last_err[-400:]}",
                          priority="high", tags=("x",))
            log(f"Training failed with exit code {rc}. Last error: {last_err}")
            return rc
        resume = True
        log(f"Training {reason}.")
        notifier.send(f"{LABEL} auto-retry", f"Epoch {mon.epoch}: {reason}. Last error: {last_err[-200:]}",
                      priority="low", tags=("repeat",))
        time.sleep(10)
    return 1


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Set up and launch UAVDet multi-GPU training in one go.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("GPUs")
    g.add_argument("--num-gpus", type=int, default=4, help="how many GPUs to train on")
    g.add_argument("--gpus", default=None,
                   help="comma-separated GPU ids to choose from (default: any of them)")
    g.add_argument("--max-mem-used", type=int, default=1500,
                   help="a GPU counts as free if it uses at most this many MiB")
    g.add_argument("--max-util", type=int, default=10, help="...and at most this %% utilisation")
    g.add_argument("--wait-for-gpus", type=float, default=0,
                   help="minutes to wait for enough free GPUs before giving up")

    t = p.add_argument_group("training")
    t.add_argument("--dataset", choices=sorted(DATASETS), default="visdrone",
                   help="which dataset to train on (sets the default config, data dir and batch size)")
    t.add_argument("--config", default=None, help="override the dataset's default config")
    t.add_argument("--work-dir", default=None)
    t.add_argument("--batch-size", type=int, default=None,
                   help="images per GPU per step (default: 8 for VisDrone, 4 for DOTA at 1024 px)")
    t.add_argument("--effective-batch", type=int, default=EFFECTIVE_BATCH,
                   help="batch x GPUs x grad-accumulation; 64 matches the reported runs")
    t.add_argument("--workers", type=int, default=None, help="DataLoader workers per GPU (default: from CPU count)")
    t.add_argument("--epochs", type=int, default=None, help="override max_epochs")
    t.add_argument("--val-interval", type=int, default=None, help="override validation interval (epochs)")
    t.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in the work dir")
    t.add_argument("--max-retries", type=int, default=3, help="automatic restarts after OOM / worker crashes")
    t.add_argument("--retry-on-crash", action="store_true",
                   help="also auto-resume after other crashes (e.g. a transient NCCL error)")
    t.add_argument("--repick-on-retry", action="store_true", help="re-select GPUs on each retry")
    t.add_argument("--cfg-options", nargs="+", default=None, help="extra mmengine overrides, key=value")

    s = p.add_argument_group("setup")
    s.add_argument("--venv", default=None, help="virtualenv to use/create (default: reuse a working one, else ./.venv)")
    s.add_argument("--data-dir", default=None,
                   help="where the raw dataset lives / is downloaded to (default ~/datasets/VisDrone or ~/datasets/DOTAv1)")
    s.add_argument("--dota-tile", type=int, default=1024, help="DOTA tile size in px")
    s.add_argument("--dota-gap", type=int, default=200, help="DOTA tile overlap in px")
    s.add_argument("--skip-test-split", action="store_true", help="don't download the test-dev split")
    s.add_argument("--keep-zips", action="store_true")
    s.add_argument("--rebuild-annotations", action="store_true")
    s.add_argument("--skip-tests", action="store_true", help="skip the V1 unit tests")
    s.add_argument("--allow-scan-fallback", action="store_true",
                   help="train even if the selective_scan CUDA kernel can't be built (much slower)")
    s.add_argument("--setup-only", action="store_true", help="do everything except start training")
    s.add_argument("--dry-run", action="store_true",
                   help="only run the checks and GPU selection and print the launch command")

    n = p.add_argument_group("notifications")
    n.add_argument("--ntfy-topic", default="UAVDET-TRAIN-2026")
    n.add_argument("--ntfy-server", default="https://ntfy.sh")
    n.add_argument("--no-notify", action="store_true")
    n.add_argument("--stall-minutes", type=int, default=45, help="alert if no output for this long")
    n.add_argument("--epoch-priority", default="default", choices=sorted(Notifier.PRIORITY),
                   help="ntfy priority of the per-epoch message ('low' = silent, still listed)")

    p.add_argument("--background", action="store_true",
                   help="detach from the terminal (safe to log out); output goes to logs/launch_*.log")
    args = p.parse_args(argv)
    ds = DATASETS[args.dataset]
    args.config = args.config or ds["config"]
    args.data_dir = args.data_dir or ds["data_dir"]
    args.batch_size = args.batch_size or ds["batch_size"]
    return args


def go_background():
    os.makedirs(os.path.join(REPO, "logs"), exist_ok=True)
    logfile = os.path.join(REPO, "logs", f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log")
    argv = [a for a in sys.argv[1:] if a != "--background"]
    with open(logfile, "ab") as f:
        proc = subprocess.Popen([sys.executable, os.path.abspath(__file__)] + argv, cwd=REPO,
                                stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    print(f"Launched in the background (pid {proc.pid}).\n"
          f"  Follow the log:  tail -f {logfile}\n"
          f"  Stop it:         kill {proc.pid}")
    return 0


def main(argv=None):
    if len(sys.argv) > 1 and sys.argv[1] == "_convert":
        convert_visdrone_to_coco(*sys.argv[2:5])
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "_split_dota":
        split_dota(*sys.argv[2:9])
        return 0
    args = parse_args(argv)
    if args.background:
        return go_background()

    os.chdir(REPO)
    global LABEL
    LABEL = f"UAVDet {DATASETS[args.dataset]['label']}"
    if not os.path.isabs(args.config):
        args.config = os.path.normpath(args.config)
    notifier = Notifier(args.ntfy_server, args.ntfy_topic, enabled=not args.no_notify and not args.dry_run)
    state = {}

    def on_signal(signum, _frame):
        state["stopping"] = True
        proc = state.get("proc")
        log(f"Received signal {signum}; stopping training...")
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)  # train.py saves an emergency checkpoint on Ctrl+C
                proc.wait(timeout=120)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        notifier.send(f"{LABEL} stopped", "Training was stopped by a signal (Ctrl+C / kill).",
                      priority="low", tags=("stop_sign",))
        sys.exit(130)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    steps = [
        ("Pre-flight checks", lambda: preflight(args, state)),
        ("Selecting GPUs", lambda: state.update(zip(("gpus", "gpu_table"), pick_gpus(args)))),
        ("Virtual environment", lambda: setup_venv(args, state)),
        ("Python dependencies", lambda: install_deps(args, state)),
        ("selective_scan CUDA kernel", lambda: build_scan_kernel(args, state)),
        ("V1 unit tests", lambda: (log("skipped (--skip-tests)") if args.skip_tests
                                   else run_unit_tests(args, state))),
        (f"{DATASETS[args.dataset]['label']} dataset", lambda: prepare_dataset(args, state)),
    ]
    if args.dry_run:
        steps = steps[:2]
    t_setup = time.time()
    current = None
    try:
        for i, (title, fn) in enumerate(steps, start=1):
            current = title
            header(i, len(steps) + 1, title)
            fn()
    except (LaunchError, subprocess.SubprocessError, OSError, urllib.error.URLError) as e:
        log(f"SETUP FAILED during '{current}': {e}")
        notifier.send(f"{LABEL} setup FAILED", f"Step '{current}': {str(e)[-600:]}", priority="high", tags=("x",))
        return 1
    log(f"Setup finished in {human_duration(time.time() - t_setup)}.")

    if args.setup_only:
        log("--setup-only: not starting training.")
        return 0
    if args.dry_run:
        state.setdefault("gpu_names", {})
        log(f"--dry-run: would train on GPUs {state['gpus']}")
        return 0

    header(len(steps) + 1, len(steps) + 1, "Training")
    try:
        return launch_training(args, state, notifier)
    except LaunchError as e:
        log(f"FAILED: {e}")
        notifier.send(f"{LABEL} launch FAILED", str(e)[-600:], priority="high", tags=("x",))
        return 1


if __name__ == "__main__":
    sys.exit(main())
