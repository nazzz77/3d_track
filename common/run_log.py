"""Detailed run logs shared by the method runners.

RunLog collects what a run did while it runs: named stages with wall time and GPU memory,
timestamped events (chunk sizes, out-of-memory fallbacks, warnings), the environment, track
statistics and output file sizes. It writes into the dict that the runner saves as log.json,
and a GPU trace sampled with nvidia-smi goes to gpu_trace.csv next to it. Only the standard
library and numpy are required; torch is used when the runner has already imported it.

    runlog = RunLog(log)                      # log is the runner's dict for log.json
    with runlog.stage("depth", frames=113):
        ...
    runlog.event("oom_fallback", "query chunk 8192 -> 4096", chunk=4096)
    log["track_stats"] = track_statistics(queries, tracks2d, vis, size)
    runlog.finish(run_dir)                    # then json.dump(log, ...)
"""
import contextlib
import datetime
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np

GIB = 1024 ** 3
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CONDA_DEFAULT_ENV", "SLURM_JOB_ID",
            "RUNPOD_POD_ID", "RUNPOD_GPU_COUNT", "RUNPOD_CPU_COUNT", "RUNPOD_MEM_GB", "RUNPOD_DC_ID")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _torch():
    """The torch module if the runner imported it, else None (the log must not pull it in)."""
    return sys.modules.get("torch")


def _run(cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_fingerprint(paths):
    """sha256 (first 16 hex digits) of each file, so a log names the exact code that produced it."""
    out = {}
    for path in paths:
        try:
            with open(path, "rb") as f:
                out[os.path.basename(str(path))] = hashlib.sha256(f.read()).hexdigest()[:16]
        except OSError:
            out[os.path.basename(str(path))] = None
    return out


def environment_info(code_paths=()):
    """Machine, software and GPU facts for log.json."""
    info = dict(
        hostname=socket.gethostname(),
        platform=platform.platform(),
        python=sys.version.split()[0],
        executable=sys.executable,
        argv=list(sys.argv),
        cwd=os.getcwd(),
        cpu_count=os.cpu_count(),
        numpy=np.__version__,
        env={k: os.environ[k] for k in ENV_KEYS if k in os.environ},
    )
    try:
        with open("/proc/meminfo") as f:
            kb = {line.split(":")[0]: int(line.split()[1]) for line in f if line.split(":")[0] in ("MemTotal", "MemAvailable")}
        info["ram_total_gb"] = round(kb.get("MemTotal", 0) / 1024 ** 2, 1)
        info["ram_available_gb"] = round(kb.get("MemAvailable", 0) / 1024 ** 2, 1)
    except (OSError, ValueError, IndexError):
        pass
    torch = _torch()
    if torch is not None:
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu"] = props.name
            info["gpu_total_gb"] = round(props.total_memory / GIB, 2)
            info["gpu_count"] = torch.cuda.device_count()
    if shutil.which("nvidia-smi"):
        info["nvidia_smi"] = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu",
                                   "--format=csv,noheader"])
    if code_paths:
        info["code_sha256"] = code_fingerprint(code_paths)
    return info


class GpuSampler:
    """Background nvidia-smi sampler: (seconds since start, used MiB, utilisation %) every `seconds`."""

    def __init__(self, seconds=2.0):
        self.samples = []
        self.t0 = time.time()
        self.proc = None
        if not shutil.which("nvidia-smi"):
            return
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
                 "-lms", str(int(seconds * 1000))], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            try:
                self.samples.append((time.time() - self.t0, float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue

    def window(self, start, stop):
        """(max used MiB, mean utilisation %) of the samples taken in [start, stop], or (None, None)."""
        rows = [s for s in list(self.samples) if start <= s[0] <= stop]
        if not rows:
            return None, None
        return max(r[1] for r in rows), round(sum(r[2] for r in rows) / len(rows), 1)

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            self.proc = None


class RunLog:
    """Stages, events and environment of one run, written into the runner's log dict."""

    def __init__(self, log=None, code_paths=(), sample_seconds=2.0):
        self.log = {} if log is None else log
        self.t0 = time.time()
        self.sampler = GpuSampler(sample_seconds)
        self.sampler.t0 = self.t0
        self.log["started_utc"] = utc_now()
        self.log["environment"] = environment_info(code_paths)
        self.log.setdefault("stages", [])
        self.log.setdefault("events", [])

    def _torch_memory(self):
        torch = _torch()
        if torch is None or not torch.cuda.is_available():
            return {}
        return dict(torch_allocated_gb=round(torch.cuda.memory_allocated() / GIB, 2),
                    torch_reserved_gb=round(torch.cuda.memory_reserved() / GIB, 2),
                    torch_peak_so_far_gb=round(torch.cuda.max_memory_allocated() / GIB, 2))

    @contextlib.contextmanager
    def stage(self, name, **fields):
        """Time a named stage; records seconds, torch memory at the end and the nvidia-smi peak inside it.

        torch_peak_so_far_gb is torch.cuda.max_memory_allocated(), which the log never resets, so
        it is the peak of the main process since it started, not of this stage alone;
        gpu_used_max_mib is the device-wide peak during the stage and includes other processes.
        """
        entry = dict(name=name, start_s=round(time.time() - self.t0, 2), **fields)
        print(f"[{utc_now()}] stage {name} started {fields if fields else ''}".rstrip(), flush=True)
        begin = time.time()
        try:
            yield entry
            entry["ok"] = True
        except BaseException as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            raise
        finally:
            end = time.time()
            entry["seconds"] = round(end - begin, 2)
            entry.update(self._torch_memory())
            used, util = self.sampler.window(begin - self.t0, end - self.t0)
            if used is not None:
                entry["gpu_used_max_mib"], entry["gpu_util_mean"] = used, util
            self.log["stages"].append(entry)
            print(f"[{utc_now()}] stage {name} {'done' if entry['ok'] else 'FAILED'}: {entry['seconds']} s, "
                  f"torch peak so far {entry.get('torch_peak_so_far_gb', 'n/a')} GB, "
                  f"device max {entry.get('gpu_used_max_mib', 'n/a')} MiB", flush=True)

    def event(self, kind, message="", **fields):
        """A timestamped note, e.g. an out-of-memory fallback, a chunk size or a warning."""
        entry = dict(t_s=round(time.time() - self.t0, 2), utc=utc_now(), kind=kind, message=str(message), **fields)
        entry.update(self._torch_memory())
        self.log["events"].append(entry)
        print(f"[{entry['utc']}] {kind}: {message} {fields if fields else ''}".rstrip(), flush=True)
        return entry

    def finish(self, run_dir=None):
        """Stop sampling; add the wall time, the GPU trace summary and the output file sizes.

        With run_dir, gpu_trace.csv is written there and every file in it is listed by size.
        Call it after the result files are written and before log.json is saved.
        """
        samples = list(self.sampler.samples)
        self.sampler.stop()
        self.log["finished_utc"] = utc_now()
        self.log["wall_s"] = round(time.time() - self.t0, 2)
        self.log.update(self._torch_memory())
        if samples:
            self.log["gpu_trace"] = dict(samples=len(samples), used_max_mib=max(s[1] for s in samples),
                                         util_mean=round(sum(s[2] for s in samples) / len(samples), 1))
        if run_dir is not None:
            run_dir = str(run_dir)
            if samples:
                with open(os.path.join(run_dir, "gpu_trace.csv"), "w") as f:
                    f.write("seconds,used_mib,util_percent\n")
                    f.writelines(f"{t:.1f},{used:.0f},{util:.0f}\n" for t, used, util in samples)
            self.log["outputs"] = {name: os.path.getsize(os.path.join(run_dir, name))
                                   for name in sorted(os.listdir(run_dir)) if os.path.isfile(os.path.join(run_dir, name))}
        return self.log


def _percentiles(values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(median=None, p90=None, max=None)
    return dict(median=round(float(np.median(values)), 3), p90=round(float(np.percentile(values, 90)), 3),
                max=round(float(values.max()), 3))


def track_statistics(queries, tracks2d, vis, size, tracks3d=None, moving_px=60.0):
    """Numbers that describe a finished run, per query frame, for log.json.

    queries (N, 3) as [t, x, y], tracks2d (T, N, 2), vis (T, N) and size=(W, H) must share one
    pixel frame (the full frame for the saved tracks). Reported per query frame:
      queries                 number of tracks that start there
      query_error_px          distance between a track at its query frame and its query point
                              (near zero when track i belongs to query i)
      visible_share           share of samples after the query frame marked visible (vis > 0.5)
      visible_share_last      the same in the last frame
      displacement_px         distance between the last and the query-frame position
      step_px                 per track, the median frame-to-frame step (jitter for static points)
      moving_share            share of tracks that move more than `moving_px` from their query point
      off_frame_share_last    share of tracks outside the frame in the last frame
      non_finite              number of non-finite 2D coordinates
      depth_m                 z of the 3D track at the query frame (when tracks3d is given)
    """
    queries = np.asarray(queries, np.float32)
    tracks2d = np.asarray(tracks2d, np.float32)
    vis = np.asarray(vis, np.float32)
    width, height = float(size[0]), float(size[1])
    T = tracks2d.shape[0]
    out = dict(frames=int(T), tracks=int(tracks2d.shape[1]), size=[int(width), int(height)], per_query_frame={})
    for t0 in np.unique(queries[:, 0]).astype(int):
        ids = np.flatnonzero(queries[:, 0] == t0)
        xy = tracks2d[t0:, ids]
        seen = vis[t0:, ids] > 0.5
        offset = np.linalg.norm(xy - xy[:1], axis=2)
        last = xy[-1]
        outside = (last[:, 0] < 0) | (last[:, 0] >= width) | (last[:, 1] < 0) | (last[:, 1] >= height)
        stats = dict(
            queries=int(len(ids)),
            frames_tracked=int(T - t0),
            query_error_px=_percentiles(np.linalg.norm(xy[0] - queries[ids, 1:], axis=1)),
            visible_share=round(float(seen.mean()), 4),
            visible_share_last=round(float(seen[-1].mean()), 4),
            displacement_px=_percentiles(offset[-1]),
            moving_share=round(float((offset.max(axis=0) > moving_px).mean()), 4),
            off_frame_share_last=round(float(outside.mean()), 4),
            non_finite=int((~np.isfinite(xy)).sum()),
        )
        if len(xy) > 1:
            stats["step_px"] = _percentiles(np.median(np.linalg.norm(np.diff(xy, axis=0), axis=2), axis=0))
        if tracks3d is not None:
            stats["depth_m"] = _percentiles(np.asarray(tracks3d[t0, ids, 2], np.float32))
        out["per_query_frame"][str(int(t0))] = stats
    return out
