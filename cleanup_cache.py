"""
cleanup_cache.py — Post-run cleanup utility for AutoAnalytics Pro.

Run after stopping Streamlit to free GPU VRAM, system RAM, and SSD cache space
dumped by local models (HuggingFace / PyTorch / DuckDB Parquet / Feather / CacheGuardian)
without touching your source code, saved_projects/, or bundled local_model/qwen/.

Usage:
    python cleanup_cache.py                # Clean all app + downloaded model caches
    python cleanup_cache.py --keep-models  # Clean app/Parquet/Feather caches only (keep HF models)
    python cleanup_cache.py --stop-app     # Also terminate lingering Streamlit app processes
    python cleanup_cache.py --dry-run      # Preview what would be removed without deleting
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    return f"{num_bytes / (1024**2):.2f} MB"


def _delete_path(target: Path, dry_run: bool) -> int:
    if not target.exists():
        return 0
    size = _dir_size_bytes(target)
    if not dry_run:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        else:
            try:
                target.unlink()
            except OSError:
                pass
    return size


def stop_lingering_streamlit(dry_run: bool) -> int:
    """Stop any leftover Streamlit processes running from this workspace."""
    killed = 0
    try:
        import psutil
    except ImportError:
        return 0

    current_pid = os.getpid()
    root_str = str(PROJECT_ROOT).lower()
    for proc in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
        try:
            if proc.info["pid"] == current_pid:
                continue
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            cwd = (proc.info.get("cwd") or "").lower()
            is_streamlit = "streamlit" in cmdline and ("app.py" in cmdline or root_str in cwd or root_str in cmdline)
            if is_streamlit:
                print(f"  {'[DRY-RUN] Would stop' if dry_run else 'Stopped'} Streamlit process PID {proc.info['pid']}")
                if not dry_run:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except psutil.TimeoutExpired:
                        proc.kill()
                killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return killed


def clear_gpu_and_ram() -> None:
    """Run Python GC and release any cached CUDA memory."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def print_system_health() -> None:
    """Print current GPU VRAM and System RAM availability."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        print(
            f"  System RAM : {_fmt_size(vm.available)} free / {_fmt_size(vm.total)} total "
            f"({vm.percent:.0f}% used)"
        )
    except Exception:
        pass

    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            print(f"  GPU VRAM   : {res.stdout.strip()}")
            return
    except Exception:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            print(f"  GPU VRAM   : {torch.cuda.get_device_name(0)}, {_fmt_size(free_b)} free / {_fmt_size(total_b)} total")
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean model & app caches for AutoAnalytics Pro.")
    parser.add_argument("--keep-models", action="store_true", help="Keep downloaded HuggingFace models on SSD.")
    parser.add_argument("--stop-app", action="store_true", help="Terminate any lingering Streamlit processes first.")
    parser.add_argument("--include-autosave", action="store_true", help="Also remove .cache/last_session.aaproj.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be deleted without deleting anything.")
    args = parser.parse_args()

    mode_tag = " [DRY-RUN]" if args.dry_run else ""
    print(f"\n=== AutoAnalytics Pro Cleanup{mode_tag} ===")

    if args.stop_app:
        stop_lingering_streamlit(args.dry_run)

    clear_gpu_and_ram()

    freed_bytes = 0
    removed_items: list[tuple[str, int]] = []

    # 1. Project Parquet & temp ingestion caches
    for rel in [".parquet_cache", "crash_dump/.cache"]:
        p = PROJECT_ROOT / rel
        sz = _delete_path(p, args.dry_run)
        if sz > 0:
            freed_bytes += sz
            removed_items.append((rel, sz))

    # 2. Feather cache files (preserve last_session.aaproj unless --include-autosave)
    cache_dir = PROJECT_ROOT / ".cache"
    if cache_dir.exists():
        for item in list(cache_dir.iterdir()):
            if item.name == "last_session.aaproj" and not args.include_autosave:
                continue
            sz = _delete_path(item, args.dry_run)
            if sz > 0:
                freed_bytes += sz
                removed_items.append((f".cache/{item.name}", sz))

    # 3. Crash dump logs / heartbeat (preserve compiled native .build/)
    crash_dir = PROJECT_ROOT / "crash_dump"
    if crash_dir.exists():
        for item in list(crash_dir.iterdir()):
            if item.name in (".build", ".cache"):
                continue
            sz = _delete_path(item, args.dry_run)
            if sz > 0:
                freed_bytes += sz
                removed_items.append((f"crash_dump/{item.name}", sz))

    # 4. Python __pycache__ inside project
    pycache_bytes = 0
    for pc in PROJECT_ROOT.rglob("__pycache__"):
        if pc.is_dir():
            pycache_bytes += _delete_path(pc, args.dry_run)
    if pycache_bytes > 0:
        freed_bytes += pycache_bytes
        removed_items.append(("__pycache__ (all)", pycache_bytes))

    # 5. Temp directory caches (/tmp/autoanalytics)
    tmp_app_dir = Path(tempfile.gettempdir()) / "autoanalytics"
    if tmp_app_dir.exists():
        sz = _delete_path(tmp_app_dir, args.dry_run)
        if sz > 0:
            freed_bytes += sz
            removed_items.append((str(tmp_app_dir), sz))

    # 6. PyTorch / Triton / HuggingFace downloaded model caches
    user_cache = Path.home() / ".cache"
    cache_targets = [
        ("PyTorch cache (~/.cache/torch)", user_cache / "torch"),
        ("Triton cache (~/.triton)", Path.home() / ".triton"),
    ]
    if not args.keep_models:
        hf_home = Path(os.environ.get("HF_HOME", str(user_cache / "huggingface")))
        cache_targets.extend([
            ("HuggingFace Hub models", hf_home / "hub"),
            ("HuggingFace Xet blobs", hf_home / "xet"),
        ])

    for label, path in cache_targets:
        sz = _delete_path(path, args.dry_run)
        if sz > 0:
            freed_bytes += sz
            removed_items.append((label, sz))

    if removed_items:
        for label, sz in removed_items:
            action = "Would free" if args.dry_run else "Freed"
            print(f"  {action:10s} {_fmt_size(sz):>10s}  <- {label}")
    else:
        print("  No cache files found — already clean.")

    total_label = "Would free total" if args.dry_run else "Total SSD freed"
    print(f"\n  {total_label}: {_fmt_size(freed_bytes)}")
    print("  Protected: saved_projects/ and bundled local_model/qwen/ untouched.\n")
    print_system_health()
    print()


if __name__ == "__main__":
    main()
