"""Automatic CUDA caching-allocator maintenance.

PyTorch's CUDA caching allocator keeps freed temporary blocks reserved for
reuse. TTS and ASR have variable sequence lengths, so their transient peaks can
step the reserved pool upward over a long conversation even though the model
weights never change. On a 6 GB laptop GPU that headroom loss eventually causes
paging/OOM.

This module applies a bounded, automatic policy after GPU work (and before new
GPU work when free memory is low):

  * trim (gc.collect + torch.cuda.empty_cache) when the reserved-minus-allocated
    cache gap exceeds ``cache_trim_threshold_mb``;
  * also trim when free device memory is below ``low_free_mb`` and there is a
    meaningful cache gap;
  * ignore the short debounce interval when free memory is critically low;
  * never import torch at module import time (CPU-only startup/VAD paths stay
    CUDA-free); all torch access is lazy and exception-safe.

Nothing here needs manual tuning in normal use; the defaults keep VRAM flat
while avoiding per-request allocator churn.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Any, Optional

log = logging.getLogger("hikasha.gpu_memory")

_cfg_lock = threading.Lock()
_trim_lock = threading.Lock()
_stats_lock = threading.Lock()
_last_trim_at: float = 0.0
_configured: bool = False

_config: dict[str, Any] = {
    "enabled": True,
    "cache_trim_threshold_mb": 384,
    "low_free_mb": 800,
    "critical_free_mb": 350,
    "min_trim_interval_s": 3.0,
    "low_free_min_gap_mb": 64,
}

_stats: dict[str, Any] = {
    "trims": 0,
    "skips": 0,
    "failures": 0,
    "last_trim_reason": None,
    "last_trim_at": None,
    "last_freed_mb": 0,
    "last_used_mb": None,
    "last_free_mb": None,
    "last_allocated_mb": None,
    "last_reserved_mb": None,
    "last_gap_mb": None,
    "total_freed_mb": 0,
}


def configure(
    *,
    enabled: bool = True,
    cache_trim_threshold_mb: int = 384,
    low_free_mb: int = 800,
    critical_free_mb: int = 350,
    min_trim_interval_s: float = 3.0,
    low_free_min_gap_mb: int = 64,
) -> dict:
    """Configure the automatic trim policy (called once from AppServices)."""
    global _configured
    with _cfg_lock:
        _configured = True
        _config.update(
            {
                "enabled": bool(enabled),
                "cache_trim_threshold_mb": max(16, int(cache_trim_threshold_mb)),
                "low_free_mb": max(64, int(low_free_mb)),
                "critical_free_mb": max(32, int(critical_free_mb)),
                "min_trim_interval_s": max(0.0, float(min_trim_interval_s)),
                "low_free_min_gap_mb": max(0, int(low_free_min_gap_mb)),
            }
        )
        return dict(_config)


def _cuda_info() -> Optional[dict]:
    """Return current CUDA memory counters (MB) or None when CUDA is unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free_b, total_b = torch.cuda.mem_get_info()
        allocated_b = torch.cuda.memory_allocated()
        reserved_b = torch.cuda.memory_reserved()
        return {
            "used_mb": round((total_b - free_b) / (1024 * 1024)),
            "free_mb": round(free_b / (1024 * 1024)),
            "total_mb": round(total_b / (1024 * 1024)),
            "allocated_mb": round(allocated_b / (1024 * 1024)),
            "reserved_mb": round(reserved_b / (1024 * 1024)),
        }
    except Exception:
        return None


def _record_snapshot(info: Optional[dict]) -> None:
    if not info:
        return
    with _stats_lock:
        _stats["last_used_mb"] = info.get("used_mb")
        _stats["last_free_mb"] = info.get("free_mb")
        _stats["last_allocated_mb"] = info.get("allocated_mb")
        _stats["last_reserved_mb"] = info.get("reserved_mb")
        _stats["last_gap_mb"] = int(info.get("reserved_mb", 0)) - int(info.get("allocated_mb", 0))


def stats_dict() -> dict:
    with _cfg_lock:
        cfg = dict(_config)
    with _stats_lock:
        st = dict(_stats)
    st.update({"last_trim_at": round(_last_trim_at, 3) if _last_trim_at else None})
    with _cfg_lock:
        configured = _configured
    return {"configured": configured, "config": cfg, "stats": st}


def maybe_trim(reason: str = "", *, force: bool = False) -> dict:
    """Automatically release excess reserved CUDA cache according to policy.

    Safe to call from any thread; returns a small diagnostic dict. Never raises.
    """
    global _last_trim_at
    with _cfg_lock:
        cfg = dict(_config)
        configured = _configured
    if not configured and not force:
        return {"trimmed": False, "reason": reason, "skipped": "not_configured"}
    if not cfg["enabled"] and not force:
        return {"trimmed": False, "reason": reason, "skipped": "disabled"}

    # Only one trim at a time; concurrent GPU work is not blocked for long.
    if not _trim_lock.acquire(blocking=False):
        return {"trimmed": False, "reason": reason, "skipped": "busy"}
    try:
        before = _cuda_info()
        if before is None:
            return {"trimmed": False, "reason": reason, "skipped": "no_cuda"}
        _record_snapshot(before)
        gap_mb = int(before["reserved_mb"]) - int(before["allocated_mb"])
        free_mb = int(before["free_mb"])
        critical = free_mb < cfg["critical_free_mb"]
        low_free = free_mb < cfg["low_free_mb"]
        should_trim = (
            bool(force)
            or gap_mb >= cfg["cache_trim_threshold_mb"]
            or (low_free and gap_mb >= cfg["low_free_min_gap_mb"])
        )
        now = time.time()
        if not should_trim:
            with _stats_lock:
                _stats["skips"] += 1
            return {"trimmed": False, "reason": reason, "skipped": "within_budget", "before": before, "gap_mb": gap_mb}
        # Turn-end / periodic maintenance may trim immediately when the cache
        # gap is over threshold (keeps VRAM flat between turns); other hooks
        # respect the debounce to avoid allocator churn between TTS sentences.
        end_of_turn_trim = reason in ("turn_end", "periodic") and gap_mb >= cfg["cache_trim_threshold_mb"]
        if (
            not force
            and not critical
            and not end_of_turn_trim
            and (now - _last_trim_at) < cfg["min_trim_interval_s"]
        ):
            with _stats_lock:
                _stats["skips"] += 1
            return {"trimmed": False, "reason": reason, "skipped": "debounced", "before": before, "gap_mb": gap_mb}

        try:
            gc.collect()
            import torch

            torch.cuda.empty_cache()
        except Exception as exc:  # pragma: no cover - defensive
            with _stats_lock:
                _stats["failures"] += 1
            log.debug("[GPUMemory] trim failed reason=%s: %s", reason, type(exc).__name__)
            return {"trimmed": False, "reason": reason, "error": type(exc).__name__, "before": before}

        after = _cuda_info() or before
        _record_snapshot(after)
        freed_mb = max(0, int(before["reserved_mb"]) - int(after["reserved_mb"]))
        _last_trim_at = time.time()
        with _stats_lock:
            _stats["trims"] += 1
            _stats["last_trim_reason"] = reason or "manual"
            _stats["last_trim_at"] = round(_last_trim_at, 3)
            _stats["last_freed_mb"] = freed_mb
            _stats["total_freed_mb"] += freed_mb
        if freed_mb >= 8 or force:
            log.info(
                "[GPUMemory] auto-trim reason=%s freed=%dMB reserved=%d->%dMB allocated=%dMB gap=%d->%dMB free=%d->%dMB",
                reason or "manual",
                freed_mb,
                before["reserved_mb"],
                after["reserved_mb"],
                after["allocated_mb"],
                gap_mb,
                int(after["reserved_mb"]) - int(after["allocated_mb"]),
                before["free_mb"],
                after["free_mb"],
            )
        return {"trimmed": True, "reason": reason, "freed_mb": freed_mb, "before": before, "after": after}
    finally:
        _trim_lock.release()
