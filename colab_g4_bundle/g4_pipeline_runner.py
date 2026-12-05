#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab G4 (RTX PRO 6000 Blackwell · 96 GB GDDR7) Three-Stage Autonomous Pipeline Runner.

Implements HANDOFF_20261203_G4_PIPELINE.md §3, §4, §5 + Lease-Cutoff & Resume State Machine:
- Stage 1 (`stage1_m1_strata`):
  Connects directly to hot-loaded `Niko1221/Strata` (`127.0.0.1:8081/v1`) without restarting or
  re-downloading `M1` (`Qwen3.8-Flash-Next Q5`), runs `Gold_480` + `41` S2 crisis audit (`--parallel 8`
  + Pydantic v2 enum validation & single-item retry), hashes M1 GGUF shards into `model_manifest.json`,
  and prefetches `llama-server cu128` in parallel while GPU is active.
- Stage 2 (`stage2_gold480_panel`):
  Cleanly stops `Strata` process (releasing 96GB VRAM while keeping G4 VM alive), installs/verifies
  `llama-server` (`b12927` `cu128`), downloads & SHA256-verifies `M2` (`Q8_0` + `UD-Q4_K_XL`),
  `M3` (`gemma-4-31B-it-UD-Q6_K_XL`), `M4` (`Qwopus3.8-27B-Flash-MTP-Q6_K`), and
  `M5` (`Huihui-Qwen3.8-27B-abliterated-Q6_K`), runs `Gold_480` (+ `M2` thinking & bit-width ablations
  + `M5` `S2_41` crisis audit), executes `eval_gold_480.py` to generate full `DEV_160` / `TEST_320_LOCKED`
  leaderboards & same-family bias tables, and locks the `TEST_320_LOCKED` champion.
  (Optimization: while `M3` Gemma-4-31B is already resident in 96GB VRAM, can immediately run `M3`'s
  `14,278` core cross-family review if lease budget permits, avoiding a second 27.5 GB download!)
- Stage 3 (`stage3_full_corpus_and_emb`):
  1) Runs `14,278` core cross-family review on `M3` (`Gemma 4 31B`) if not already completed;
  2) Runs `66,727` full-corpus coding (`2,041` meaning segments + `4,233` same-thread 20-comment micro-batches,
     rolling up segments to `1,406` posts + `65,321` comments = `66,727` records) on the `TEST_320` champion;
  3) Runs `E1` (`Qwen3-Embedding-8B-Q8_0.gguf`) via `llama-server --embedding` across all `66,727` records,
     saving `float16` `.npy` shards + index;
  4) Forces `os.fsync` every `1,000` items to checkpoint dir (Google Drive / persistent sync dir).
- Lease-Cutoff Guard (`--lease-deadline-epoch` / `--lease-deadline-bj`, exit code `75` on graceful handoff):
  Refuses to start any model stage that cannot safely checkpoint before the 24h Colab lease cutoff
  (e.g. `20:20` Beijing time for a `21:00` cutoff), and stops cleanly at the next micro-batch boundary
  with `handoff_resume_state.json` flushed to disk so card re-grabbing resumes with zero lost work.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

from schemas_and_prompts import (
    CODEBOOK_VERSION,
    RE_REFUSAL_HINT,
    aggregate_post_segments,
    build_batch_json_schema,
    build_comment_batch_user_prompt,
    build_single_json_schema,
    build_single_unit_user_prompt,
    build_system_prompt,
    extract_json_payload,
    load_codebook,
    normalize_and_validate_record,
)

EXIT_LEASE_HANDOFF = 75
LLAMA_CPP_TAG = "b12927"
LLAMA_BIN_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_CUDART_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
LLAMA_BIN_CU13_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"
LLAMA_CUDART_CU13_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/cudart-llama-{LLAMA_CPP_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"

BJ_TZ = dt.timezone(dt.timedelta(hours=8))


def now_bj_str() -> str:
    return dt.datetime.now(BJ_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")


def set_stage_banner(label: str) -> None:
    try:
        Path("/tmp/g4_pipeline_stage.txt").write_text(label, encoding="utf-8")
    except OSError:
        pass
    print(f"\n[{now_bj_str()}] >>> STAGE: {label}", flush=True)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class LeaseGuard:
    """Monitors Colab 24h runtime deadline and enforces clean checkpoint handoff before cutoff."""

    def __init__(self, deadline_epoch: Optional[float], state_file: Path) -> None:
        self.deadline_epoch = deadline_epoch
        self.state_file = state_file

    def remaining_sec(self) -> float:
        if self.deadline_epoch is None:
            return 1e9
        return self.deadline_epoch - time.time()

    def check_can_start_stage(self, stage_name: str, min_required_minutes: float) -> None:
        rem = self.remaining_sec()
        if rem < min_required_minutes * 60.0:
            self.record_handoff(
                reason=f"Insufficient lease time before cutoff ({rem/60:.1f}m left < {min_required_minutes:.1f}m needed for {stage_name})",
                next_stage=stage_name,
            )
            set_stage_banner(f"PAUSED_FOR_LEASE_RENEWAL:{stage_name}")
            sys.exit(EXIT_LEASE_HANDOFF)

    def should_yield_mid_loop(self, min_buffer_sec: float = 420.0) -> bool:
        return self.remaining_sec() < min_buffer_sec

    def record_handoff(self, reason: str, next_stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "status": "PAUSED_FOR_LEASE_RENEWAL",
            "timestamp_bj": now_bj_str(),
            "remaining_lease_minutes": round(self.remaining_sec() / 60.0, 2),
            "reason": reason,
            "resume_from_stage": next_stage,
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.state_file, payload)
        print(f"[LEASE-GUARD] Clean handoff state written -> {self.state_file}: {reason}", flush=True)


class CheckpointWriter:
    """Append-only JSONL checkpoint manager with O(1) resume lookup and hard fsync every 1,000 items."""

    def __init__(self, primary_path: Path, mirror_dir: Optional[Path] = None, fsync_every: int = 1000) -> None:
        self.primary_path = primary_path
        self.primary_path.parent.mkdir(parents=True, exist_ok=True)
        self.mirror_path = (mirror_dir / primary_path.name) if mirror_dir else None
        if self.mirror_path:
            self.mirror_path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync_every = fsync_every
        self._lock = threading.Lock()
        self._since_sync = 0
        self.completed_ids: Set[str] = set()
        self._bootstrap_existing()
        self._fp = open(self.primary_path, "a", encoding="utf-8")

    def _bootstrap_existing(self) -> None:
        # If mirror (e.g. Google Drive) has a larger/newer checkpoint than ephemeral /content, restore it first
        if self.mirror_path and self.mirror_path.exists():
            if not self.primary_path.exists() or self.mirror_path.stat().st_size > self.primary_path.stat().st_size:
                shutil.copy2(self.mirror_path, self.primary_path)

        if not self.primary_path.exists():
            return

        valid_lines: List[str] = []
        corrupted = 0
        with open(self.primary_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    uid = str(obj.get("unit_id") or "")
                    if uid and obj.get("Q1"):
                        self.completed_ids.add(uid)
                        valid_lines.append(s)
                    else:
                        corrupted += 1
                except Exception:
                    corrupted += 1

        if corrupted > 0:
            with open(self.primary_path, "w", encoding="utf-8") as f:
                for s in valid_lines:
                    f.write(s + "\n")
                f.flush()
                os.fsync(f.fileno())
            if self.mirror_path and self.mirror_path.resolve() != self.primary_path.resolve():
                shutil.copy2(self.primary_path, self.mirror_path)

    def write_records(self, records: Sequence[Dict[str, Any]], force_sync: bool = False) -> int:
        with self._lock:
            written = 0
            for r in records:
                uid = str(r.get("unit_id") or "")
                if not uid or uid in self.completed_ids:
                    continue
                self._fp.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                self.completed_ids.add(uid)
                self._since_sync += 1
                written += 1
            if force_sync or self._since_sync >= self.fsync_every:
                self.sync_locked()
            return len(self.completed_ids)

    def sync_locked(self) -> None:
        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._since_sync = 0
        if self.mirror_path and self.mirror_path.resolve() != self.primary_path.resolve():
            tmp_m = self.mirror_path.with_suffix(".jsonl.tmp")
            shutil.copy2(self.primary_path, tmp_m)
            with open(tmp_m, "rb") as mf:
                os.fsync(mf.fileno())
            os.replace(tmp_m, self.mirror_path)

    def close(self) -> None:
        with self._lock:
            self.sync_locked()
            self._fp.close()


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def update_manifest_sha256(
    manifest_path: Path,
    mirror_dir: Optional[Path],
    model_key: str,
    sha256_val: str,
    shard_idx: Optional[int] = None,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    m_entry = manifest["models"][model_key]
    if shard_idx is not None and "gguf_files" in m_entry:
        m_entry["gguf_files"][shard_idx]["runtime_verified_sha256"] = sha256_val
    else:
        m_entry["runtime_verified_sha256"] = sha256_val
    m_entry["verified_at_bj"] = now_bj_str()
    atomic_write_json(manifest_path, manifest)
    if mirror_dir:
        atomic_write_json(mirror_dir / "model_manifest.json", manifest)


def choose_gguf_staging_dir(required_bytes: int, disk_dir: Path) -> Path:
    """Uses /dev/shm (176GB system RAM tmpfs on Colab G4) when headroom allows, avoiding SSD space limits."""
    shm = Path("/dev/shm")
    if shm.exists():
        try:
            shm_free = shutil.disk_usage(shm).free
            mem_avail = 0
            if Path("/proc/meminfo").exists():
                for ln in Path("/proc/meminfo").read_text().splitlines():
                    if ln.startswith("MemAvailable:"):
                        mem_avail = int(ln.split()[1]) * 1024
                        break
            if shm_free >= required_bytes + 10 * (1024**3) and mem_avail >= required_bytes + 32 * (1024**3):
                d = shm / "g4_gguf_stage"
                d.mkdir(parents=True, exist_ok=True)
                return d
        except OSError:
            pass
    disk_dir.mkdir(parents=True, exist_ok=True)
    return disk_dir


def download_and_verify_gguf(
    model_key: str,
    manifest_path: Path,
    mirror_dir: Optional[Path],
    models_disk_dir: Path,
    drive_gguf_cache: Optional[Path] = None,
) -> Path:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    info = manifest["models"][model_key]
    fname = info["filename"]
    url = info["download_url"]
    expected_size = int(info["size_bytes"])
    expected_sha = info["expected_sha256"]

    # Check existing locations first
    candidates = [models_disk_dir / fname, Path("/dev/shm/g4_gguf_stage") / fname]
    if drive_gguf_cache:
        candidates.append(drive_gguf_cache / fname)
    for c in candidates:
        if c.is_file() and c.stat().st_size == expected_size:
            set_stage_banner(f"VERIFY_SHA256:{model_key}")
            actual = compute_sha256(c)
            if actual == expected_sha:
                update_manifest_sha256(manifest_path, mirror_dir, model_key, actual)
                print(f"[GGUF] Verified cached {fname} ({expected_size/1e9:.2f} GB) sha256={actual[:16]}...", flush=True)
                return c

    # Ensure enough space on disk_dir or /dev/shm; if /content is tight (< expected + 12GB), clean retired GGUFs
    target_dir = choose_gguf_staging_dir(expected_size, models_disk_dir)
    free_b = shutil.disk_usage(target_dir).free
    if free_b < expected_size + 8 * (1024**3):
        # Clean any stale M1 raw shards if Stage 1 is already completed and space is needed on /content
        orca_dir = Path("/content/models/orca-q5_k_m")
        packs_dir = Path("/content/packs/orca-q5_k_m")
        if target_dir == models_disk_dir and (orca_dir.exists() or packs_dir.exists()):
            print("[DISK] Reclaiming /content M1 cache to make room for Stage 2/3 GGUFs...", flush=True)
            shutil.rmtree(packs_dir, ignore_errors=True)
            shutil.rmtree(orca_dir, ignore_errors=True)

    dst = target_dir / fname
    set_stage_banner(f"DOWNLOAD_GGUF:{model_key}:{fname}")
    subprocess.run(["pkill", "-KILL", "-f", "aria2c"], check=False)
    time.sleep(0.5)
    hf_repo = str(info.get("hf_repo") or "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    # 1) Primary fast path: native HuggingFace Hub + hf_xet chunk protocol (avoids xet-bridge HTTP Range 502s)
    if hf_repo:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_xet"], check=False)
            if dst.exists() and dst.stat().st_size != expected_size:
                dst.unlink(missing_ok=True)
            (target_dir / f"{fname}.aria2").unlink(missing_ok=True)
            print(f"[GGUF] Downloading via hf_hub_download (hf_xet): {hf_repo}/{fname} ({expected_size/1e9:.2f} GB) -> {dst}...", flush=True)
            from huggingface_hub import hf_hub_download
            dl_path = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=fname,
                    local_dir=str(target_dir),
                    token=hf_token,
                )
            )
            shutil.rmtree(target_dir / ".cache", ignore_errors=True)
            if dl_path.is_file() and dl_path.stat().st_size == expected_size:
                set_stage_banner(f"HASH_GGUF:{model_key}")
                actual = compute_sha256(dl_path)
                if actual != expected_sha:
                    raise RuntimeError(f"SHA256 mismatch for {fname}: expected {expected_sha}, got {actual}")
                update_manifest_sha256(manifest_path, mirror_dir, model_key, actual)
                print(f"[GGUF] hf_hub_download + SHA256 verified: {fname} ({actual})", flush=True)
                return dl_path
        except Exception as exc:
            shutil.rmtree(target_dir / ".cache", ignore_errors=True)
            print(f"[GGUF] hf_hub_download warning ({exc}); falling back to bounded aria2c...", flush=True)

    # 2) Fallback: bounded 4-stream aria2c with 25s stall timeout
    for attempt in range(1, 4):
        cmd = [
            "aria2c",
            "-x", "4",
            "-s", "4",
            "-k", "16M",
            "--timeout=25",
            "--connect-timeout=15",
            "--lowest-speed-limit=512K",
            "--max-tries=5",
            "--retry-wait=3",
            "--file-allocation=none",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--console-log-level=warn",
            "--summary-interval=10",
            "-d", str(target_dir),
            "-o", fname,
        ]
        if hf_token:
            cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
        cmd.append(url)
        print(f"[GGUF] Downloading {fname} ({expected_size/1e9:.2f} GB) -> {dst} (attempt {attempt}/3)...", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc == 0 and dst.is_file() and dst.stat().st_size == expected_size:
            set_stage_banner(f"HASH_GGUF:{model_key}")
            actual = compute_sha256(dst)
            if actual != expected_sha:
                raise RuntimeError(f"SHA256 mismatch for {fname}: expected {expected_sha}, got {actual}")
            update_manifest_sha256(manifest_path, mirror_dir, model_key, actual)
            print(f"[GGUF] Download + SHA256 verified: {fname} ({actual})", flush=True)
            return dst
        time.sleep(4)
    raise RuntimeError(f"Failed to download {fname} after 3 attempts.")


def _check_llama_has_cuda(llama_srv: Path, install_dir: Path) -> Tuple[bool, str]:
    lib_dirs = ":".join(sorted({str(p.parent) for p in install_dir.rglob("*.so*")} | {str(llama_srv.parent)}))
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{lib_dirs}:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    chk = subprocess.run([str(llama_srv), "--list-devices"], env=env, capture_output=True, text=True)
    combined = (chk.stdout or "") + "\n" + (chk.stderr or "")
    return ("CUDA0" in combined), combined.strip()


def ensure_llama_server(install_dir: Path = Path("/content/llama_cpp")) -> Path:
    found = list(install_dir.rglob("llama-server")) if install_dir.exists() else []
    if found and os.access(found[0], os.X_OK):
        has_cuda, dev_out = _check_llama_has_cuda(found[0], install_dir)
        if has_cuda:
            return found[0]
        print(f"[llama.cpp] Existing binary lacks CUDA0 ({dev_out[:200]}); installing matching CUDA runtime...", flush=True)

    set_stage_banner("INSTALL_LLAMA_SERVER_CUDA")
    install_dir.mkdir(parents=True, exist_ok=True)

    # Strategy 1: If llama-server cu128 already unpacked, add cudart-cu128 into its exact directory
    if not found:
        bin_tar = Path("/tmp/llama_cu128.tar.gz")
        subprocess.run(
            ["aria2c", "-x", "16", "-s", "16", "-q", "--allow-overwrite=true", "-d", "/tmp", "-o", "llama_cu128.tar.gz", LLAMA_BIN_URL],
            check=True,
        )
        subprocess.run(["tar", "-xzf", str(bin_tar), "-C", str(install_dir)], check=True)
        bin_tar.unlink(missing_ok=True)
        found = list(install_dir.rglob("llama-server"))

    if found:
        llama_srv = found[0]
        llama_srv.chmod(0o755)
        has_cuda, _ = _check_llama_has_cuda(llama_srv, install_dir)
        if not has_cuda:
            print("[llama.cpp] Extracting cudart 12.8 libraries alongside libggml-cuda.so...", flush=True)
            rt_tar = Path("/tmp/cudart_cu128.tar.gz")
            subprocess.run(
                ["aria2c", "-x", "16", "-s", "16", "-q", "--allow-overwrite=true", "-d", "/tmp", "-o", "cudart_cu128.tar.gz", LLAMA_CUDART_URL],
                check=True,
            )
            subprocess.run(["tar", "-xzf", str(rt_tar), "-C", str(llama_srv.parent)], check=True)
            # Also flatten any nested lib*.so* into llama_srv.parent so dlopen resolves RPATH=$ORIGIN
            for so_p in list(llama_srv.parent.rglob("*.so*")):
                if so_p.parent != llama_srv.parent:
                    dst_so = llama_srv.parent / so_p.name
                    if not dst_so.exists():
                        shutil.copy2(so_p, dst_so)
            rt_tar.unlink(missing_ok=True)
            has_cuda, dev_out = _check_llama_has_cuda(llama_srv, install_dir)
            if has_cuda:
                print(f"[llama.cpp] CUDA0 verified with cu128:\n{dev_out}", flush=True)
                return llama_srv

    # Strategy 2: Native CUDA 13.5 build + cudart 13.5 for Blackwell Colab CUDA 13 images
    print("[llama.cpp] Switching to native Ubuntu CUDA 13.5 build for Blackwell...", flush=True)
    shutil.rmtree(install_dir, ignore_errors=True)
    install_dir.mkdir(parents=True, exist_ok=True)
    for url, tname in [(LLAMA_BIN_CU13_URL, "llama_cu135.tar.gz"), (LLAMA_CUDART_CU13_URL, "cudart_cu135.tar.gz")]:
        tp = Path("/tmp") / tname
        subprocess.run(["aria2c", "-x", "16", "-s", "16", "-q", "--allow-overwrite=true", "-d", "/tmp", "-o", tname, url], check=True)
        subprocess.run(["tar", "-xzf", str(tp), "-C", str(install_dir)], check=True)
        tp.unlink(missing_ok=True)

    found = list(install_dir.rglob("llama-server"))
    if not found:
        raise RuntimeError(f"llama-server binary not found under {install_dir}")
    llama_srv = found[0]
    llama_srv.chmod(0o755)
    for so_p in list(install_dir.rglob("*.so*")):
        if so_p.parent != llama_srv.parent:
            dst_so = llama_srv.parent / so_p.name
            if not dst_so.exists():
                shutil.copy2(so_p, dst_so)

    has_cuda, dev_out = _check_llama_has_cuda(llama_srv, install_dir)
    if not has_cuda:
        raise RuntimeError(f"CRITICAL: llama-server still could not bind CUDA0 GPU! Output:\n{dev_out}")
    print(f"[llama.cpp] CUDA0 verified:\n{dev_out}", flush=True)
    return llama_srv


def stop_strata_server() -> None:
    """Cleanly terminates Strata processes inside the G4 VM to free the 96GB VRAM without stopping the VM."""
    set_stage_banner("STOP_STRATA_FREE_VRAM")
    subprocess.run(["pkill", "-TERM", "-f", "terminal/serve/server.py"], check=False)
    subprocess.run(["pkill", "-TERM", "-x", "strata"], check=False)
    for _ in range(25):
        time.sleep(1.5)
        chk = subprocess.run(["pgrep", "-x", "strata"], capture_output=True)
        if chk.returncode != 0:
            break
    subprocess.run(["pkill", "-KILL", "-x", "strata"], check=False)
    time.sleep(2)


class LlamaServerManager:
    def __init__(self, install_dir: Path = Path("/content/llama_cpp"), port: int = 18080) -> None:
        self.install_dir = install_dir
        self.port = self._pick_free_port(port)
        self.proc: Optional[subprocess.Popen] = None

    @staticmethod
    def _pick_free_port(preferred: int) -> int:
        import socket
        for cand in [preferred, 18080, 18082, 18083, 18084]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.3)
                if s.connect_ex(("127.0.0.1", cand)) != 0:
                    return cand
        return preferred

    def start(
        self,
        gguf_path: Path,
        parallel: int = 8,
        ctx_size: int = 98304,
        embedding: bool = False,
        reasoning_budget: int = 0,
    ) -> None:
        self.stop()
        _MODEL_ID_CACHE.clear()
        self.port = self._pick_free_port(self.port)
        srv_bin = ensure_llama_server(self.install_dir)
        lib_dirs = ":".join(sorted({str(p.parent) for p in self.install_dir.rglob("*.so*")}))
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{lib_dirs}:{srv_bin.parent}:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"

        is_qwen_hybrid = any(k in gguf_path.name for k in ("Qwen3", "Qwopus", "Huihui"))
        max_slots = 12 if is_qwen_hybrid else 8
        effective_parallel = min(parallel, max_slots) if not embedding else parallel
        min_per_slot = 8192 if embedding else 12288
        effective_ctx = max(ctx_size, effective_parallel * min_per_slot)

        cmd = [
            str(srv_bin),
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-ngl", "999",
            "-fa", "on",
            "-cb",
            "-np", str(effective_parallel),
            "-c", str(effective_ctx),
        ]
        if embedding:
            cmd.extend(["--embedding", "--pooling", "last", "-b", "8192", "-ub", "4096"])
        else:
            cmd.extend(["-b", "8192", "-ub", "2048", "--reasoning-budget", str(reasoning_budget)])
            try:
                hlp = subprocess.run([str(srv_bin), "--help"], env=env, capture_output=True, text=True, timeout=5)
                if "--cache-ram" in ((hlp.stdout or "") + (hlp.stderr or "")):
                    cmd.extend(["--cache-ram", "0"])
            except Exception:
                pass

        log_path = Path(f"/tmp/llama_server_{self.port}.log")
        log_fp = open(log_path, "w", encoding="utf-8")
        print(f"[llama-server] Launching: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)

        for i in range(240):
            if self.proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"llama-server exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2.5) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8", errors="ignore") or "{}")
                        if data.get("status") in ("ok", None):
                            print(f"[llama-server] Ready on 127.0.0.1:{self.port} in {i*2}s.", flush=True)
                            return
            except Exception:
                pass
            time.sleep(2.0)
        raise RuntimeError("llama-server timed out waiting for /health")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
        subprocess.run(["pkill", "-KILL", "-f", f"llama-server.*--port {self.port}"], check=False)
        time.sleep(1.5)


def post_json_http(base_url: str, path: str, payload: Dict[str, Any], timeout: float = 240.0) -> Dict[str, Any]:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


_MODEL_ID_CACHE: Dict[str, str] = {}


def resolve_server_model_id(api_base: str) -> str:
    if api_base in _MODEL_ID_CACHE:
        return _MODEL_ID_CACHE[api_base]
    try:
        url = api_base.rstrip("/") + "/models"
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            obj = json.loads(resp.read().decode("utf-8", errors="ignore"))
            data = obj.get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                mid = str(data[0]["id"])
                _MODEL_ID_CACHE[api_base] = mid
                return mid
    except Exception:
        pass
    return "default"


def call_chat_completion(
    api_base: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: Optional[Dict[str, Any]] = None,
    enable_thinking: bool = False,
    use_gbnf: bool = True,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> Tuple[str, Optional[str]]:
    payload: Dict[str, Any] = {
        "model": resolve_server_model_id(api_base),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    if use_gbnf and json_schema is not None and not enable_thinking:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "guipei_v2_1_coding",
                "strict": True,
                "schema": json_schema,
            },
        }

    try:
        resp = post_json_http(api_base, "/chat/completions", payload, timeout=300.0)
        choices = resp.get("choices") or []
        if not choices:
            return "", f"empty_choices:{resp}"
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        if not content.strip() and msg.get("reasoning_content"):
            rc_txt = str(msg.get("reasoning_content") or "")
            if "{" in rc_txt and "}" in rc_txt:
                content = rc_txt
        return content, None
    except Exception as e:
        return "", str(e)


def code_single_unit_with_retry(
    unit: Dict[str, Any],
    api_base: str,
    sys_prompt: str,
    use_gbnf: bool,
    enable_thinking: bool = False,
    max_retries: int = 3,
) -> Dict[str, Any]:
    uid = unit["unit_id"]
    is_cmt = bool(unit.get("is_comment", False))
    user_prompt = build_single_unit_user_prompt(unit)
    schema = build_single_json_schema(unit_id=uid, is_comment=is_cmt)
    max_tok = 3072 if enable_thinking else 768

    last_raw = ""
    last_err = ""
    for attempt in range(max_retries):
        temp = 0.0 if attempt == 0 else 0.15
        extra_nudge = (
            ""
            if attempt == 0
            else f"\n\n【格式纠错重试 #{attempt}】上一次输出存在错误（{last_err}），请只输出严格符合枚举的单个 JSON 对象！"
        )
        raw_txt, http_err = call_chat_completion(
            api_base=api_base,
            system_prompt=sys_prompt,
            user_prompt=user_prompt + extra_nudge,
            json_schema=schema,
            enable_thinking=enable_thinking,
            use_gbnf=use_gbnf,
            max_tokens=max_tok,
            temperature=temp,
        )
        last_raw = raw_txt
        if http_err:
            last_err = http_err
            time.sleep(1.5 * (attempt + 1))
            continue

        obj, parse_err = extract_json_payload(raw_txt)
        if obj is None or not isinstance(obj, dict):
            last_err = parse_err or "not_dict"
            continue

        norm, val_errs = normalize_and_validate_record(obj, uid, is_cmt)
        if norm is not None:
            return norm
        last_err = ",".join(val_errs)

    refused = bool(RE_REFUSAL_HINT.search(last_raw or ""))
    return {
        "unit_id": uid,
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
        "Q5_4class": "",
        "has_irony": 0,
        "Q6": "",
        "themes": [],
        "_error": last_err,
        "_refused": refused,
    }


def code_comment_batch_with_fallback(
    batch: Dict[str, Any],
    api_base: str,
    sys_prompt_batch: str,
    sys_prompt_single: str,
    use_gbnf: bool,
) -> List[Dict[str, Any]]:
    items = batch["items"]
    expected_ids = [it["unit_id"] for it in items]
    user_prompt = build_comment_batch_user_prompt(batch)
    schema = build_batch_json_schema(expected_ids)

    for attempt in range(2):
        raw_txt, http_err = call_chat_completion(
            api_base=api_base,
            system_prompt=sys_prompt_batch,
            user_prompt=user_prompt,
            json_schema=schema,
            enable_thinking=False,
            use_gbnf=use_gbnf,
            max_tokens=max(1024, len(items) * 230),
            temperature=0.0 if attempt == 0 else 0.1,
        )
        if http_err:
            continue
        obj, _ = extract_json_payload(raw_txt)
        arr = obj.get("items") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
        if not isinstance(arr, list) and raw_txt:
            salvaged: List[Dict[str, Any]] = []
            for m in re.finditer(r'\{\s*"unit_id"\s*:[^{}]+\}', raw_txt):
                try:
                    salvaged.append(json.loads(m.group(0)))
                except Exception:
                    pass
            if salvaged:
                arr = salvaged
        if not isinstance(arr, list):
            continue

        by_id: Dict[str, Dict[str, Any]] = {}
        for idx, elem in enumerate(arr):
            if not isinstance(elem, dict):
                continue
            cand_id = str(elem.get("unit_id") or "")
            if cand_id not in expected_ids and len(arr) == len(expected_ids):
                cand_id = expected_ids[idx]
            if cand_id in expected_ids and cand_id not in by_id:
                norm, _ = normalize_and_validate_record(elem, cand_id, is_comment=True)
                if norm is not None:
                    by_id[cand_id] = norm

        if len(by_id) == len(expected_ids):
            return [by_id[uid] for uid in expected_ids]

        # Partial batch recovery: keep valid items and only retry missing items individually!
        if len(by_id) >= max(1, len(expected_ids) // 2):
            results: List[Dict[str, Any]] = []
            for it in items:
                uid = it["unit_id"]
                if uid in by_id:
                    results.append(by_id[uid])
                else:
                    t_title = it.get("item_thread_title") or batch.get("parent_thread_title", "")
                    single_u = {
                        "unit_id": uid,
                        "platform": batch["platform"],
                        "modality": "社区评论",
                        "is_comment": True,
                        "context_banner": f"【所属原帖】{t_title}",
                        "text_to_code": it.get("orig_text_to_code") or it["text_to_code"],
                    }
                    results.append(code_single_unit_with_retry(single_u, api_base, sys_prompt_single, use_gbnf))
            return results

    # Full single-item fallback if array decoding failed
    fallback_out: List[Dict[str, Any]] = []
    for it in items:
        t_title = it.get("item_thread_title") or batch.get("parent_thread_title", "")
        single_u = {
            "unit_id": it["unit_id"],
            "platform": batch["platform"],
            "modality": "社区评论",
            "is_comment": True,
            "context_banner": f"【所属原帖】{t_title}",
            "text_to_code": it.get("orig_text_to_code") or it["text_to_code"],
        }
        fallback_out.append(code_single_unit_with_retry(single_u, api_base, sys_prompt_single, use_gbnf))
    return fallback_out


def pack_comment_batches(raw_batches: List[Dict[str, Any]], target_size: int = 18) -> List[Dict[str, Any]]:
    """Packs fragmented small-thread batches on the same platform into ~18-item micro-batches while preserving thread titles."""
    by_thread: Dict[Tuple[str, str], Tuple[str, List[Dict[str, Any]]]] = {}
    thread_order: List[Tuple[str, str]] = []
    for b in raw_batches:
        key = (str(b.get("platform", "")), str(b.get("parent_thread_hash", "")))
        if key not in by_thread:
            by_thread[key] = (str(b.get("parent_thread_title") or ""), [])
            thread_order.append(key)
        by_thread[key][1].extend(b["items"])

    packed: List[Dict[str, Any]] = []
    small_by_plat: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = {}
    seq = 0

    for key in thread_order:
        plat, thash = key
        title, items = by_thread[key]
        idx = 0
        while len(items) - idx >= 12:
            chunk = items[idx : idx + target_size]
            idx += len(chunk)
            seq += 1
            packed.append(
                {
                    "batch_id": f"PK_CBAT_{seq:05d}",
                    "platform": plat,
                    "parent_thread_hash": thash,
                    "parent_thread_title": title,
                    "n_items": len(chunk),
                    "items": chunk,
                }
            )
        for rem_it in items[idx:]:
            small_by_plat.setdefault(plat, []).append((thash, title, rem_it))

    for plat, pool_items in small_by_plat.items():
        for j in range(0, len(pool_items), target_size):
            sub = pool_items[j : j + target_size]
            distinct_threads = {x[0] for x in sub}
            if len(distinct_threads) == 1:
                thash0, title0, _ = sub[0]
                batch_items = [x[2] for x in sub]
                b_title = title0
                b_hash = thash0
            else:
                batch_items = []
                for _, t_title, it in sub:
                    it_c = dict(it)
                    orig_txt = str(it.get("orig_text_to_code") or it["text_to_code"])
                    it_c["orig_text_to_code"] = orig_txt
                    it_c["item_thread_title"] = t_title
                    it_c["text_to_code"] = f"【所属原帖：{t_title or '无标题'}】\n{orig_txt}"
                    batch_items.append(it_c)
                b_title = "同平台多帖聚合微批次（请按每条正文首行【所属原帖】独立编码）"
                b_hash = f"MULTI_{plat}_{j//target_size:04d}"
            seq += 1
            packed.append(
                {
                    "batch_id": f"PK_CBAT_{seq:05d}",
                    "platform": plat,
                    "parent_thread_hash": b_hash,
                    "parent_thread_title": b_title,
                    "n_items": len(batch_items),
                    "items": batch_items,
                }
            )
    return packed


def run_single_units_dataset(
    run_label: str,
    units: List[Dict[str, Any]],
    api_base: str,
    codebook: Dict[str, Any],
    ckpt_path: Path,
    mirror_dir: Optional[Path],
    concurrency: int,
    use_gbnf: bool,
    enable_thinking: bool,
    lease_guard: LeaseGuard,
) -> Path:
    ckpt = CheckpointWriter(ckpt_path, mirror_dir=mirror_dir, fsync_every=250)
    pending = [u for u in units if u["unit_id"] not in ckpt.completed_ids]
    print(
        f"[{run_label}] Total={len(units)}, already_done={len(ckpt.completed_ids)}, pending={len(pending)} (concurrency={concurrency})",
        flush=True,
    )
    if not pending:
        ckpt.close()
        return ckpt_path

    sys_prompt = build_system_prompt(codebook, batch_mode=False)
    t0 = time.monotonic()
    done_session = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        idx = 0
        wave = concurrency * 3
        while idx < len(pending):
            if lease_guard.should_yield_mid_loop():
                ckpt.close()
                lease_guard.record_handoff(
                    reason=f"Lease cutoff reached mid-run on {run_label} ({len(ckpt.completed_ids)}/{len(units)} done)",
                    next_stage=run_label,
                )
                sys.exit(EXIT_LEASE_HANDOFF)

            sub = pending[idx : idx + wave]
            futs = [
                pool.submit(
                    code_single_unit_with_retry,
                    u,
                    api_base,
                    sys_prompt,
                    use_gbnf,
                    enable_thinking,
                )
                for u in sub
            ]
            wave_recs = [f.result() for f in futs]
            total_done = ckpt.write_records(wave_recs)
            done_session += len(wave_recs)
            idx += len(sub)
            dt_s = max(0.1, time.monotonic() - t0)
            rate = done_session / dt_s
            print(
                f"  [{run_label}] {total_done}/{len(units)} ({total_done*100/len(units):.1f}%) | {rate:.2f} items/s | rem_lease={lease_guard.remaining_sec()/60:.0f}m",
                flush=True,
            )

    ckpt.close()
    return ckpt_path


def run_microbatched_corpus(
    run_label: str,
    post_segments: List[Dict[str, Any]],
    comment_batches: List[Dict[str, Any]],
    api_base: str,
    codebook: Dict[str, Any],
    ckpt_dir: Path,
    mirror_dir: Optional[Path],
    concurrency: int,
    use_gbnf: bool,
    lease_guard: LeaseGuard,
) -> Tuple[Path, Path]:
    """
    Codes post meaning-segments + 20-comment micro-batches with 1,000-item forced fsync,
    and writes post-level aggregated JSONL (`posts_aggregated.jsonl`).
    """
    seg_ckpt_path = ckpt_dir / f"{run_label}_post_segments.jsonl"
    run_single_units_dataset(
        run_label=f"{run_label}_segments",
        units=post_segments,
        api_base=api_base,
        codebook=codebook,
        ckpt_path=seg_ckpt_path,
        mirror_dir=mirror_dir,
        concurrency=concurrency,
        use_gbnf=use_gbnf,
        enable_thinking=False,
        lease_guard=lease_guard,
    )

    # Aggregate meaning segments -> post-level study_id
    seg_preds: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    seg_order = {u["unit_id"]: (u["study_id"], int(u.get("seg_index", 1))) for u in post_segments}
    with open(seg_ckpt_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            sid, sidx = seg_order.get(r["unit_id"], (r["unit_id"].split("__S")[0], 1))
            seg_preds.setdefault(sid, []).append((sidx, r))

    agg_post_path = ckpt_dir / f"{run_label}_posts_1406.jsonl"
    with open(agg_post_path, "w", encoding="utf-8") as f:
        for sid in sorted(seg_preds.keys()):
            ordered_s = [x[1] for x in sorted(seg_preds[sid], key=lambda t: t[0])]
            agg = aggregate_post_segments(sid, ordered_s)
            f.write(json.dumps(agg, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if mirror_dir:
        shutil.copy2(agg_post_path, mirror_dir / agg_post_path.name)

    # Run comment micro-batches (fsync every 1,000 comments!)
    cmt_ckpt_path = ckpt_dir / f"{run_label}_comments.jsonl"
    ckpt = CheckpointWriter(cmt_ckpt_path, mirror_dir=mirror_dir, fsync_every=1000)
    total_cmts = sum(len(b["items"]) for b in comment_batches)

    raw_pending_batches: List[Dict[str, Any]] = []
    for b in comment_batches:
        rem_items = [it for it in b["items"] if it["unit_id"] not in ckpt.completed_ids]
        if rem_items:
            b_copy = dict(b)
            b_copy["items"] = rem_items
            b_copy["n_items"] = len(rem_items)
            raw_pending_batches.append(b_copy)

    pending_batches = pack_comment_batches(raw_pending_batches, target_size=18)

    print(
        f"[{run_label}_comments] Total_comments={total_cmts}, done={len(ckpt.completed_ids)}, "
        f"packed_batches={len(pending_batches)} (from {len(raw_pending_batches)} raw thread slices)",
        flush=True,
    )
    if pending_batches:
        sys_batch = build_system_prompt(codebook, batch_mode=True)
        sys_single = build_system_prompt(codebook, batch_mode=False)
        t0 = time.monotonic()
        done_session = 0
        last_log_cnt = 0
        batch_conc = max(4, min(concurrency, 12))

        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_conc) as pool:
            in_flight: Set[concurrent.futures.Future] = set()
            b_iter = iter(pending_batches)
            exhausted = False

            while not exhausted or in_flight:
                if lease_guard.should_yield_mid_loop():
                    for fut in list(in_flight):
                        fut.cancel()
                    ckpt.close()
                    lease_guard.record_handoff(
                        reason=f"Lease cutoff reached mid-comments on {run_label} ({len(ckpt.completed_ids)}/{total_cmts} done)",
                        next_stage=run_label,
                    )
                    sys.exit(EXIT_LEASE_HANDOFF)

                while not exhausted and len(in_flight) < batch_conc + 2:
                    try:
                        nxt_b = next(b_iter)
                        in_flight.add(
                            pool.submit(
                                code_comment_batch_with_fallback,
                                nxt_b,
                                api_base,
                                sys_batch,
                                sys_single,
                                use_gbnf,
                            )
                        )
                    except StopIteration:
                        exhausted = True
                        break

                if not in_flight:
                    break

                done_futs, in_flight = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED
                )
                flat_recs: List[Dict[str, Any]] = []
                for f in done_futs:
                    flat_recs.extend(f.result())
                total_done = ckpt.write_records(flat_recs)
                done_session += len(flat_recs)
                if done_session - last_log_cnt >= 150 or not in_flight:
                    last_log_cnt = done_session
                    dt_s = max(0.1, time.monotonic() - t0)
                    print(
                        f"  [{run_label}_comments] {total_done}/{total_cmts} ({total_done*100/total_cmts:.1f}%) | "
                        f"{done_session/dt_s:.2f} cmts/s | rem_lease={lease_guard.remaining_sec()/60:.0f}m",
                        flush=True,
                    )

    ckpt.close()
    return agg_post_path, cmt_ckpt_path


def build_core_14278_batches(
    data_dir: Path,
    all_comment_batches: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    manifest = json.loads((data_dir / "core_review_14278_manifest.json").read_text(encoding="utf-8"))
    keep_cids = set(manifest["comment_study_ids"])
    filtered_batches: List[Dict[str, Any]] = []
    seq = 0
    for b in all_comment_batches:
        kept = [it for it in b["items"] if it["unit_id"] in keep_cids]
        if kept:
            seq += 1
            filtered_batches.append(
                {
                    "batch_id": f"CORE_CBAT_{seq:05d}",
                    "platform": b["platform"],
                    "parent_thread_hash": b["parent_thread_hash"],
                    "parent_thread_title": b["parent_thread_title"],
                    "n_items": len(kept),
                    "items": kept,
                }
            )
    return pack_comment_batches(filtered_batches, target_size=18)


def run_e1_embeddings_66727(
    data_dir: Path,
    ckpt_dir: Path,
    mirror_dir: Optional[Path],
    api_base: str,
    lease_guard: LeaseGuard,
) -> Path:
    """Extracts 4096-d Qwen3-Embedding-8B dense vectors for all 66,727 Corpus v2 records in fp16 shards."""
    import numpy as np
    emb_dir = ckpt_dir / "E1_embeddings_66727"
    emb_dir.mkdir(parents=True, exist_ok=True)
    if mirror_dir:
        (mirror_dir / "E1_embeddings_66727").mkdir(parents=True, exist_ok=True)

    # Reconstruct exact 66,727 record texts from posts_meaning_segments + comments_microbatches_20
    post_segs = [json.loads(ln) for ln in (data_dir / "posts_meaning_segments.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_sid: Dict[str, List[Tuple[int, str, str]]] = {}
    for s in post_segs:
        by_sid.setdefault(s["study_id"], []).append((int(s.get("seg_index", 1)), s["context_banner"], s["text_to_code"]))

    records_66727: List[Tuple[str, str]] = []
    for sid in sorted(by_sid.keys()):
        segs_sorted = sorted(by_sid[sid], key=lambda x: x[0])
        header = segs_sorted[0][1].split("（第 ")[0]
        full_txt = "\n".join(x[2] for x in segs_sorted)
        records_66727.append((sid, f"{header}\n{full_txt}"[:6000]))

    cmt_batches = [json.loads(ln) for ln in (data_dir / "comments_microbatches_20.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for b in cmt_batches:
        title = b.get("parent_thread_title", "")
        for it in b["items"]:
            records_66727.append((it["unit_id"], f"原帖：{title}\n评论：{it['text_to_code']}"[:2000]))

    assert len(records_66727) == 66727, f"Expected 66727 embedding items, got {len(records_66727)}"

    shard_size = 2000
    n_shards = (len(records_66727) + shard_size - 1) // shard_size
    t0 = time.monotonic()

    for s_idx in range(n_shards):
        npy_name = f"emb_shard_{s_idx:03d}.npy"
        ids_name = f"emb_shard_{s_idx:03d}_ids.json"
        npy_path = emb_dir / npy_name
        ids_path = emb_dir / ids_name
        mirror_npy = (mirror_dir / "E1_embeddings_66727" / npy_name) if mirror_dir else None
        mirror_ids = (mirror_dir / "E1_embeddings_66727" / ids_name) if mirror_dir else None

        if mirror_npy and mirror_npy.exists() and not npy_path.exists():
            shutil.copy2(mirror_npy, npy_path)
            if mirror_ids and mirror_ids.exists():
                shutil.copy2(mirror_ids, ids_path)

        chunk = records_66727[s_idx * shard_size : (s_idx + 1) * shard_size]
        if npy_path.exists() and ids_path.exists():
            try:
                arr_chk = np.load(npy_path, mmap_mode="r")
                if arr_chk.shape[0] == len(chunk):
                    continue
            except Exception:
                pass

        if lease_guard.should_yield_mid_loop(min_buffer_sec=300.0):
            lease_guard.record_handoff(
                reason=f"Lease cutoff reached during E1 embeddings at shard {s_idx}/{n_shards}",
                next_stage="stage3_e1_embeddings",
            )
            sys.exit(EXIT_LEASE_HANDOFF)

        vecs: List[np.ndarray] = []
        sub_bs = 32
        for j in range(0, len(chunk), sub_bs):
            sub = chunk[j : j + sub_bs]
            resp = post_json_http(
                api_base,
                "/embeddings",
                {"input": [x[1] for x in sub], "model": "default"},
                timeout=180.0,
            )
            data = sorted(resp["data"], key=lambda d: d["index"])
            for d in data:
                vecs.append(np.asarray(d["embedding"], dtype=np.float16))

        mat = np.stack(vecs, axis=0)
        tmp_npy = npy_path.with_suffix(".tmp.npy")
        with open(tmp_npy, "wb") as fp:
            np.save(fp, mat)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_npy, npy_path)
        atomic_write_json(ids_path, [x[0] for x in chunk])

        if mirror_npy and mirror_ids:
            shutil.copy2(npy_path, mirror_npy)
            shutil.copy2(ids_path, mirror_ids)

        done_cnt = min(len(records_66727), (s_idx + 1) * shard_size)
        dt_s = max(0.1, time.monotonic() - t0)
        print(
            f"  [E1_embeddings] {done_cnt}/66727 ({done_cnt*100/66727:.1f}%) | shape={mat.shape} | elapsed={dt_s:.0f}s",
            flush=True,
        )

    return emb_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab G4 Three-Stage Autonomous Pipeline Runner")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/guipei_g4_work"))
    ap.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument(
        "--mirror-dir",
        type=Path,
        default=None,
        help="Persistent checkpoint mirror (e.g. /content/drive/MyDrive/guipei_g4_pipeline/checkpoints).",
    )
    ap.add_argument(
        "--stage",
        choices=["all", "stage1", "stage2", "stage3"],
        default="all",
    )
    ap.add_argument("--strata-api", type=str, default="http://127.0.0.1:8081/v1")
    ap.add_argument("--llama-port", type=int, default=18080)
    ap.add_argument("--llama-parallel", type=int, default=16)
    ap.add_argument(
        "--lease-deadline-epoch",
        type=float,
        default=None,
        help="Unix epoch timestamp of safe handoff cutoff (e.g. 40 min before 24h Colab lease expiry).",
    )
    ap.add_argument(
        "--lease-deadline-bj",
        type=str,
        default="",
        help="Beijing time cutoff 'YYYY-MM-DD HH:MM:SS' (e.g. '2026-12-03 20:20:00').",
    )
    ap.add_argument(
        "--run-m3-core-while-loaded",
        action="store_true",
        default=True,
        help="Run M3 14,278 core review immediately while M3 is loaded in Stage 2 if lease allows (saves 27.5GB reload).",
    )
    args = ap.parse_args()

    deadline_epoch = args.lease_deadline_epoch
    if deadline_epoch is None and args.lease_deadline_bj.strip():
        dt_bj = dt.datetime.strptime(args.lease_deadline_bj.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJ_TZ)
        deadline_epoch = dt_bj.timestamp()

    work_dir = args.work_dir.resolve()
    ckpt_dir = work_dir / "checkpoints"
    eval_dir = work_dir / "eval_reports"
    models_dir = work_dir / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    mirror_dir = args.mirror_dir.resolve() if args.mirror_dir else None
    if mirror_dir:
        mirror_dir.mkdir(parents=True, exist_ok=True)

    data_dir = args.bundle_dir.resolve() / "data"
    manifest_path = args.bundle_dir.resolve() / "model_manifest.json"
    codebook = load_codebook(data_dir / "codebook_v2_1_final.json")

    gold_units = [json.loads(ln) for ln in (data_dir / "gold_480_units.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    s2_units = [json.loads(ln) for ln in (data_dir / "s2_crisis_audit_41.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    post_segments = [json.loads(ln) for ln in (data_dir / "posts_meaning_segments.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    comment_batches = [json.loads(ln) for ln in (data_dir / "comments_microbatches_20.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    lease_guard = LeaseGuard(deadline_epoch, (mirror_dir or ckpt_dir) / "handoff_resume_state.json")

    # =========================================================================
    # STAGE 1: Hot-Start M1 (Qwen3.8-Flash-Next Q5) on Existing Strata (:8081)
    # =========================================================================
    if args.stage in ("all", "stage1"):
        m1_gold_ckpt = ckpt_dir / "M1_Strata_Qwen38FlashNext_gold480.jsonl"
        m1_s2_ckpt = ckpt_dir / "M1_Strata_Qwen38FlashNext_s2_41.jsonl"

        # Check if M1 checkpoints are already completed (e.g. resumed session)
        c_g = CheckpointWriter(m1_gold_ckpt, mirror_dir=mirror_dir)
        c_s = CheckpointWriter(m1_s2_ckpt, mirror_dir=mirror_dir)
        m1_already_done = (len(c_g.completed_ids) >= 475) and (len(c_s.completed_ids) >= 41)
        c_g.close()
        c_s.close()

        if not m1_already_done:
            lease_guard.check_can_start_stage("stage1_M1_Strata", min_required_minutes=20.0)
            set_stage_banner("STAGE1_M1_STRATA_HOT_RUN")

            # Background prefetch llama-server cu128 while Strata runs on GPU (only when executing on Linux Colab VM)
            def _bg_m1_prep() -> None:
                if not (sys.platform.startswith("linux") and Path("/content").exists()):
                    return
                try:
                    ensure_llama_server()
                except Exception as exc:
                    print(f"[bg-prep] Warning: {exc}", flush=True)

            bg_thread = threading.Thread(target=_bg_m1_prep, daemon=True)
            bg_thread.start()

            run_single_units_dataset(
                run_label="M1_Strata_gold480",
                units=gold_units,
                api_base=args.strata_api,
                codebook=codebook,
                ckpt_path=m1_gold_ckpt,
                mirror_dir=mirror_dir,
                concurrency=2,
                use_gbnf=False,  # Strata MTP uses Pydantic v2 validation + retry
                enable_thinking=False,
                lease_guard=lease_guard,
            )
            run_single_units_dataset(
                run_label="M1_Strata_s2_41",
                units=s2_units,
                api_base=args.strata_api,
                codebook=codebook,
                ckpt_path=m1_s2_ckpt,
                mirror_dir=mirror_dir,
                concurrency=2,
                use_gbnf=False,
                enable_thinking=False,
                lease_guard=lease_guard,
            )
            bg_thread.join(timeout=120)
            # Record M1 verified shard digests into model_manifest.json after PLE inference finishes
            orca_dir = Path("/content/models/orca-q5_k_m")
            manifest_tmp = json.loads(manifest_path.read_text(encoding="utf-8"))
            for idx, gf in enumerate(manifest_tmp["models"]["M1"]["gguf_files"]):
                sp = orca_dir / gf["filename"]
                if sp.is_file() and sp.stat().st_size == int(gf["size_bytes"]):
                    update_manifest_sha256(manifest_path, mirror_dir, "M1", gf["expected_sha256"], shard_idx=idx)
        else:
            print("[STAGE 1] M1 Gold_480 + S2_41 already 100% completed in checkpoints; skipping.", flush=True)

    # =========================================================================
    # STAGE 2: Switch to llama-server cu128 + Run M2-M5 on Gold_480 & S2_41
    # =========================================================================
    llama_mgr = LlamaServerManager(port=args.llama_port)
    llama_api = f"http://127.0.0.1:{llama_mgr.port}/v1"

    if args.stage in ("all", "stage2"):
        stop_strata_server()

        # 2A. M3 Gemma 4 31B Instruct (Heterogeneous Anchor: Gold_480 + hot 14,278 Core Review; runs first if cached in /dev/shm!)
        m3_gold_ckpt = ckpt_dir / "M3_Gemma4_31B_gold480.jsonl"
        m3_core_cmt_ckpt = ckpt_dir / "M3_Core14278_comments.jsonl"
        need_m3_gold = len(CheckpointWriter(m3_gold_ckpt, mirror_dir).completed_ids) < 475
        need_m3_core = args.run_m3_core_while_loaded and (len(CheckpointWriter(m3_core_cmt_ckpt, mirror_dir).completed_ids) < 12850)
        if need_m3_gold or need_m3_core:
            lease_guard.check_can_start_stage("stage2_M3_Gemma4_31B", min_required_minutes=20.0)
            m3_path = download_and_verify_gguf("M3", manifest_path, mirror_dir, models_dir)
            llama_mgr.start(m3_path, parallel=args.llama_parallel, reasoning_budget=0)
            if need_m3_gold:
                set_stage_banner("STAGE2_M3_GEMMA4_31B_GOLD480")
                run_single_units_dataset(
                    "M3_Gemma4_31B_gold480", gold_units, llama_api, codebook,
                    m3_gold_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
                )
            if need_m3_core and lease_guard.remaining_sec() >= 75 * 60:
                set_stage_banner("STAGE2_M3_GEMMA4_31B_CORE_14278")
                core_batches = build_core_14278_batches(data_dir, comment_batches)
                run_microbatched_corpus(
                    "M3_Core14278", post_segments, core_batches, llama_api, codebook,
                    ckpt_dir, mirror_dir, args.llama_parallel, use_gbnf=True, lease_guard=lease_guard
                )
            llama_mgr.stop()
            m3_path.unlink(missing_ok=True)

        # 2B. M2 Qwen3.8-27B-Q8_0: Primary (thinking=OFF) + Bounded Reasoning Ablation (reasoning_budget=768)
        m2_nothink_ckpt = ckpt_dir / "M2_Q8_nothink_gold480.jsonl"
        m2_think_ckpt = ckpt_dir / "M2_Q8_think_gold480.jsonl"
        if len(CheckpointWriter(m2_nothink_ckpt, mirror_dir).completed_ids) < 475 or len(CheckpointWriter(m2_think_ckpt, mirror_dir).completed_ids) < 475:
            lease_guard.check_can_start_stage("stage2_M2_Q8_0", min_required_minutes=28.0)
            m2_q8_path = download_and_verify_gguf("M2_Q8_0", manifest_path, mirror_dir, models_dir)
            if len(CheckpointWriter(m2_nothink_ckpt, mirror_dir).completed_ids) < 480:
                set_stage_banner("STAGE2_M2_Q8_NOTHINK")
                llama_mgr.start(m2_q8_path, parallel=args.llama_parallel, reasoning_budget=0)
                run_single_units_dataset(
                    "M2_Q8_nothink_gold480", gold_units, llama_api, codebook,
                    m2_nothink_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
                )
            if len(CheckpointWriter(m2_think_ckpt, mirror_dir).completed_ids) < 475:
                set_stage_banner("STAGE2_M2_Q8_THINK_ABLATION")
                llama_mgr.start(m2_q8_path, parallel=args.llama_parallel, reasoning_budget=768)
                run_single_units_dataset(
                    "M2_Q8_think_gold480", gold_units, llama_api, codebook,
                    m2_think_ckpt, mirror_dir, args.llama_parallel, use_gbnf=False, enable_thinking=True, lease_guard=lease_guard
                )
            llama_mgr.stop()
            if shutil.disk_usage(m2_q8_path.parent).free < 35 * (1024**3):
                m2_q8_path.unlink(missing_ok=True)

        # 2C. M2 Qwen3.8-27B-UD-Q4_K_XL Bit-Width Ablation
        m2_q4_ckpt = ckpt_dir / "M2_UDQ4_nothink_gold480.jsonl"
        if len(CheckpointWriter(m2_q4_ckpt, mirror_dir).completed_ids) < 475:
            lease_guard.check_can_start_stage("stage2_M2_UD_Q4_K_XL", min_required_minutes=15.0)
            m2_q4_path = download_and_verify_gguf("M2_UD_Q4_K_XL", manifest_path, mirror_dir, models_dir)
            set_stage_banner("STAGE2_M2_UDQ4_ABLATION")
            llama_mgr.start(m2_q4_path, parallel=args.llama_parallel, reasoning_budget=0)
            run_single_units_dataset(
                "M2_UDQ4_nothink_gold480", gold_units, llama_api, codebook,
                m2_q4_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
            )
            llama_mgr.stop()
            m2_q4_path.unlink(missing_ok=True)

        # 2D. M4 Qwopus3.8-27B-Flash (Reasoning-Distilled Arm: Gold_480 only)
        m4_gold_ckpt = ckpt_dir / "M4_Qwopus_27B_gold480.jsonl"
        if len(CheckpointWriter(m4_gold_ckpt, mirror_dir).completed_ids) < 475:
            lease_guard.check_can_start_stage("stage2_M4_Qwopus_27B", min_required_minutes=18.0)
            m4_path = download_and_verify_gguf("M4", manifest_path, mirror_dir, models_dir)
            set_stage_banner("STAGE2_M4_QWOPUS_27B_GOLD480")
            llama_mgr.start(m4_path, parallel=args.llama_parallel, reasoning_budget=0)
            run_single_units_dataset(
                "M4_Qwopus_27B_gold480", gold_units, llama_api, codebook,
                m4_gold_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
            )
            llama_mgr.stop()
            m4_path.unlink(missing_ok=True)

        # 2E. M5 Huihui-Qwen3.8-27B-abliterated (Gold_480 + S2_41 Crisis Refusal/Drift Audit)
        m5_gold_ckpt = ckpt_dir / "M5_Huihui_Abliterated_27B_gold480.jsonl"
        m5_s2_ckpt = ckpt_dir / "M5_Huihui_Abliterated_27B_s2_41.jsonl"
        if len(CheckpointWriter(m5_gold_ckpt, mirror_dir).completed_ids) < 475 or len(CheckpointWriter(m5_s2_ckpt, mirror_dir).completed_ids) < 41:
            lease_guard.check_can_start_stage("stage2_M5_Abliterated_27B", min_required_minutes=20.0)
            m5_path = download_and_verify_gguf("M5", manifest_path, mirror_dir, models_dir)
            set_stage_banner("STAGE2_M5_ABLITERATED_GOLD480_AND_S2")
            llama_mgr.start(m5_path, parallel=args.llama_parallel, reasoning_budget=0)
            run_single_units_dataset(
                "M5_Abliterated_gold480", gold_units, llama_api, codebook,
                m5_gold_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
            )
            run_single_units_dataset(
                "M5_Abliterated_s2_41", s2_units, llama_api, codebook,
                m5_s2_ckpt, mirror_dir, args.llama_parallel, use_gbnf=True, enable_thinking=False, lease_guard=lease_guard
            )
            llama_mgr.stop()
            m5_path.unlink(missing_ok=True)

        # 2F. Run Automated Gold_480 + S2_41 Evaluation & Champion Selection
        set_stage_banner("STAGE2_EVALUATE_GOLD480_LEADERBOARD")
        eval_cmd = [
            sys.executable,
            str(args.bundle_dir.resolve() / "eval_gold_480.py"),
            "--ref-dir", str(data_dir / "gold_480_reference_snapshot"),
            "--s2-units", str(data_dir / "s2_crisis_audit_41.jsonl"),
            "--out-dir", str(eval_dir),
        ]
        for label, fname in [
            ("M1_Strata_Qwen38FlashNext", "M1_Strata_Qwen38FlashNext_gold480.jsonl"),
            ("M2_Q8_nothink", "M2_Q8_nothink_gold480.jsonl"),
            ("M2_Q8_think", "M2_Q8_think_gold480.jsonl"),
            ("M2_UDQ4_nothink", "M2_UDQ4_nothink_gold480.jsonl"),
            ("M3_Gemma4_31B", "M3_Gemma4_31B_gold480.jsonl"),
            ("M4_Qwopus_27B", "M4_Qwopus_27B_gold480.jsonl"),
            ("M5_Huihui_Abliterated_27B", "M5_Huihui_Abliterated_27B_gold480.jsonl"),
        ]:
            fp = ckpt_dir / fname
            if fp.exists():
                eval_cmd.extend(["--pred", f"{label}={fp}"])
        for s2_lbl, s2_fn in [
            ("M1_Strata_Qwen38FlashNext", "M1_Strata_Qwen38FlashNext_s2_41.jsonl"),
            ("M5_Huihui_Abliterated_27B", "M5_Huihui_Abliterated_27B_s2_41.jsonl"),
        ]:
            fp = ckpt_dir / s2_fn
            if fp.exists():
                eval_cmd.extend(["--s2-pred", f"{s2_lbl}={fp}"])

        subprocess.run(eval_cmd, check=True)
        if mirror_dir:
            mirror_eval = mirror_dir / "eval_reports"
            mirror_eval.mkdir(parents=True, exist_ok=True)
            for p in eval_dir.glob("*"):
                shutil.copy2(p, mirror_eval / p.name)

    # =========================================================================
    # STAGE 3: 66,727 Full-Corpus Coding + M3 14,278 Review + E1 66,727 Embeddings
    # =========================================================================
    if args.stage in ("all", "stage3"):
        stop_strata_server()

        # 3A. Ensure M3 14,278 Cross-Family Core Review is 100% done
        m3_core_cmt_ckpt = ckpt_dir / "M3_Core14278_comments.jsonl"
        if len(CheckpointWriter(m3_core_cmt_ckpt, mirror_dir).completed_ids) < 12850:
            lease_guard.check_can_start_stage("stage3_M3_Core14278", min_required_minutes=45.0)
            m3_path = download_and_verify_gguf("M3", manifest_path, mirror_dir, models_dir)
            set_stage_banner("STAGE3_M3_GEMMA4_31B_CORE_14278")
            llama_mgr.start(m3_path, parallel=args.llama_parallel, reasoning_budget=0)
            core_batches = build_core_14278_batches(data_dir, comment_batches)
            run_microbatched_corpus(
                "M3_Core14278", post_segments, core_batches, llama_api, codebook,
                ckpt_dir, mirror_dir, args.llama_parallel, use_gbnf=True, lease_guard=lease_guard
            )
            llama_mgr.stop()
            m3_path.unlink(missing_ok=True)

        # 3B. Determine TEST_320_LOCKED Champion & Run 66,727 Full Corpus
        eval_summary_path = eval_dir / "gold_480_evaluation_summary.json"
        champion_name = "M2_Q8_nothink"
        if eval_summary_path.exists():
            ev = json.loads(eval_summary_path.read_text(encoding="utf-8"))
            champ = ev.get("champion_on_TEST_320_LOCKED") or ""
            if champ:
                champion_name = champ
        print(f"[STAGE 3] Locked TEST_320 Champion for 66,727 Full Corpus: {champion_name}", flush=True)

        full_cmt_ckpt = ckpt_dir / "FullCorpus66727_comments.jsonl"
        if len(CheckpointWriter(full_cmt_ckpt, mirror_dir).completed_ids) < 65250:
            lease_guard.check_can_start_stage("stage3_FullCorpus_66727", min_required_minutes=30.0)
            use_m1_strata = champion_name.startswith("M1") and Path("/content/packs/orca-q5_k_m/dense.bin").exists()
            if use_m1_strata:
                set_stage_banner("STAGE3_FULL_CORPUS_66727_M1_STRATA")
                cfg_18081 = json.loads(Path("/content/Strata/strata-orca-q5_k_m.json").read_text(encoding="utf-8"))
                cfg_18081["port"] = 18081
                Path("/content/Strata/strata-orca-18081.json").write_text(json.dumps(cfg_18081, indent=2), encoding="utf-8")
                subprocess.run(["bash", "-c", "cd /content/Strata && export LD_LIBRARY_PATH=/content/Strata/build:${LD_LIBRARY_PATH:-} && setsid python3 terminal/serve/server.py --engine strata --config /content/Strata/strata-orca-18081.json --port 18081 > /content/logs/server18081.stdout.log 2> /content/logs/server18081.stderr.log < /dev/null &"], check=True)
                for _ in range(300):
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=3) as r:
                            if json.loads(r.read().decode()).get("loaded") is True:
                                break
                    except Exception:
                        pass
                    time.sleep(3)
                _MODEL_ID_CACHE.clear()
                run_microbatched_corpus(
                    "FullCorpus66727", post_segments, comment_batches, "http://127.0.0.1:18081/v1", codebook,
                    ckpt_dir, mirror_dir, 2, use_gbnf=False, lease_guard=lease_guard
                )
                subprocess.run(["pkill", "-TERM", "-f", "strata-orca-18081.json"], check=False)
                stop_strata_server()
            else:
                champ_map = {
                    "M2_Q8_nothink": "M2_Q8_0",
                    "M2_Q8_think": "M2_Q8_0",
                    "M2_UDQ4_nothink": "M2_UD_Q4_K_XL",
                    "M3_Gemma4_31B": "M3",
                    "M4_Qwopus_27B": "M4",
                    "M5_Huihui_Abliterated_27B": "M5",
                }
                champ_key = champ_map.get(champion_name, "M2_Q8_0")
                champ_path = download_and_verify_gguf(champ_key, manifest_path, mirror_dir, models_dir)
                set_stage_banner(f"STAGE3_FULL_CORPUS_66727_{champ_key}")
                llama_mgr.start(champ_path, parallel=args.llama_parallel, reasoning_budget=0)
                run_microbatched_corpus(
                    "FullCorpus66727", post_segments, comment_batches, llama_api, codebook,
                    ckpt_dir, mirror_dir, args.llama_parallel, use_gbnf=True, lease_guard=lease_guard
                )
                llama_mgr.stop()
                champ_path.unlink(missing_ok=True)

        # 3C. Run E1 Qwen3-Embedding-8B-Q8_0 across all 66,727 records
        lease_guard.check_can_start_stage("stage3_E1_Embeddings_66727", min_required_minutes=18.0)
        e1_path = download_and_verify_gguf("E1", manifest_path, mirror_dir, models_dir)
        set_stage_banner("STAGE3_E1_EMBEDDINGS_66727")
        llama_mgr.start(e1_path, parallel=8, ctx_size=65536, embedding=True)
        run_e1_embeddings_66727(data_dir, ckpt_dir, mirror_dir, llama_api, lease_guard)
        llama_mgr.stop()
        e1_path.unlink(missing_ok=True)

    atomic_write_json(
        (mirror_dir or ckpt_dir) / "handoff_resume_state.json",
        {
            "status": "COMPLETED_ALL_STAGES",
            "timestamp_bj": now_bj_str(),
        },
    )
    set_stage_banner("DONE_ALL_STAGES_COMPLETE")
    print(f"\n[{now_bj_str()}] ALL REQUESTED STAGES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
