"""Unit tests for the automatic CUDA caching-allocator maintenance policy.

Uses a fake torch.cuda object so it runs on CPU-only machines and verifies the
policy decisions (threshold, low-free, critical override, debounce, disable,
force, busy, no-CUDA) without touching the real GPU.

Run: python tests/gpu_memory_test.py
"""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import gpu_memory  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


class FakeCuda:
    def __init__(self):
        self.available = True
        self.total_mb = 6140
        self.used_mb = 4800
        self.allocated_mb = 1900
        self.reserved_mb = 2400
        self.empty_cache_calls = 0
        self.fail_empty_cache = False

    def is_available(self):
        return self.available

    def mem_get_info(self):
        free_mb = max(0, self.total_mb - self.used_mb)
        return free_mb * 1024 * 1024, self.total_mb * 1024 * 1024

    def memory_allocated(self):
        return self.allocated_mb * 1024 * 1024

    def memory_reserved(self):
        return self.reserved_mb * 1024 * 1024

    def empty_cache(self):
        self.empty_cache_calls += 1
        if self.fail_empty_cache:
            raise RuntimeError("simulated empty_cache failure")
        # Simulate releasing the free cache gap; usage drops by the gap.
        gap = max(0, self.reserved_mb - self.allocated_mb)
        self.reserved_mb = self.allocated_mb
        self.used_mb = max(self.allocated_mb, self.used_mb - gap)


def install_fake_torch(cuda: FakeCuda):
    mod = types.ModuleType("torch")
    mod.cuda = cuda
    sys.modules["torch"] = mod
    return mod


def main() -> int:
    # Module import must not import torch / initialize CUDA.
    check("importing backend.gpu_memory does not import torch", "torch" not in sys.modules)
    res_unconfigured = gpu_memory.maybe_trim("before_configure")
    check(
        "unconfigured module skips automatic trims (CPU-only/VAD tests stay CUDA-free)",
        res_unconfigured.get("skipped") == "not_configured",
        str(res_unconfigured.get("skipped")),
    )
    check("defaults configured", gpu_memory.configure()["enabled"] is True)

    fake = FakeCuda()
    install_fake_torch(fake)
    gpu_memory.configure(
        enabled=True,
        cache_trim_threshold_mb=384,
        low_free_mb=800,
        critical_free_mb=350,
        min_trim_interval_s=3.0,
    )
    gpu_memory._last_trim_at = 0.0

    # Within budget: gap 500? No, set gap 300 / free 1000 -> no trim.
    fake.used_mb = 5140  # free 1000
    fake.allocated_mb = 1900
    fake.reserved_mb = 2200
    res = gpu_memory.maybe_trim("test_budget")
    check(
        "no trim within gap/free budget",
        res.get("trimmed") is False and res.get("skipped") == "within_budget" and fake.empty_cache_calls == 0,
        str(res.get("skipped")),
    )

    # Gap over threshold triggers trim and records stats.
    fake.used_mb = 5000  # free 1140
    fake.allocated_mb = 1900
    fake.reserved_mb = 1900 + 450
    res = gpu_memory.maybe_trim("test_gap")
    st = gpu_memory.stats_dict()["stats"]
    check(
        "cache gap over threshold triggers automatic trim",
        res.get("trimmed") is True
        and fake.empty_cache_calls == 1
        and res.get("freed_mb") == 450
        and st["trims"] == 1
        and st["last_trim_reason"] == "test_gap"
        and st["total_freed_mb"] == 450
        and fake.reserved_mb == fake.allocated_mb,
        f"res={res.get('trimmed')} freed={res.get('freed_mb')} calls={fake.empty_cache_calls} stats={st['trims']}",
    )
    check("trim reports updated free memory", res.get("after", {}).get("free_mb") == 1590, str(res.get("after")))

    # Debounce: another gap over threshold right away is skipped (not critical).
    fake.used_mb = 5000  # free 1140 > critical and > low? low=800 so free high
    fake.allocated_mb = 1900
    fake.reserved_mb = 2500  # gap 600
    gpu_memory._last_trim_at = time.time()
    res = gpu_memory.maybe_trim("test_debounce")
    check(
        "debounce skips repeated trims within interval",
        res.get("trimmed") is False and res.get("skipped") == "debounced" and fake.empty_cache_calls == 1,
        str(res.get("skipped")),
    )

    # Turn-end maintenance bypasses debounce when the gap is over threshold.
    fake.used_mb = 5000
    fake.allocated_mb = 1900
    fake.reserved_mb = 2500  # gap 600 >= 384
    gpu_memory._last_trim_at = time.time()
    res = gpu_memory.maybe_trim("turn_end")
    check(
        "turn_end trim bypasses debounce when cache gap is over threshold",
        res.get("trimmed") is True and fake.empty_cache_calls == 2,
        f"calls={fake.empty_cache_calls} freed={res.get('freed_mb')}",
    )

    # Critical low free memory bypasses the debounce.
    fake.used_mb = 5870  # free 270 < critical 350
    fake.allocated_mb = 1900
    fake.reserved_mb = 2200  # gap 300
    gpu_memory._last_trim_at = time.time()
    res = gpu_memory.maybe_trim("test_critical")
    check(
        "critical low free VRAM bypasses debounce and trims",
        res.get("trimmed") is True and fake.empty_cache_calls == 3,
        f"calls={fake.empty_cache_calls} before_free={res.get('before', {}).get('free_mb')}",
    )

    # Low free with small gap >= low_free_min_gap (64) triggers.
    fake.used_mb = 5600  # free 540 < low_free 800, > critical 350
    fake.allocated_mb = 1900
    fake.reserved_mb = 2000  # gap 100
    gpu_memory._last_trim_at = 0.0
    res = gpu_memory.maybe_trim("test_low_free")
    check(
        "low free VRAM + meaningful gap triggers trim",
        res.get("trimmed") is True and fake.empty_cache_calls == 4,
        f"calls={fake.empty_cache_calls}",
    )

    # Disabled policy skips normal calls but force still works.
    gpu_memory.configure(enabled=False)
    fake.allocated_mb = 1900
    fake.reserved_mb = 2600
    fake.used_mb = 5000
    res = gpu_memory.maybe_trim("test_disabled")
    check("disabled policy skips automatic trims", res.get("trimmed") is False and res.get("skipped") == "disabled")
    res = gpu_memory.maybe_trim("test_force", force=True)
    check("force trim works even when policy disabled", res.get("trimmed") is True and fake.empty_cache_calls == 5)
    gpu_memory.configure(enabled=True)

    # Numeric failure is contained.
    fake.fail_empty_cache = True
    fake.allocated_mb = 1900
    fake.reserved_mb = 2500
    fake.used_mb = 5000
    gpu_memory._last_trim_at = 0.0
    res = gpu_memory.maybe_trim("test_fail", force=True)
    st = gpu_memory.stats_dict()["stats"]
    check(
        "empty_cache failure is caught and counted",
        res.get("trimmed") is False and res.get("error") == "RuntimeError" and st["failures"] >= 1,
        str(st["failures"]),
    )
    fake.fail_empty_cache = False

    # Busy lock skip.
    gpu_memory._trim_lock.acquire()
    try:
        res = gpu_memory.maybe_trim("test_busy", force=True)
    finally:
        gpu_memory._trim_lock.release()
    check("concurrent trim skips cleanly when busy", res.get("trimmed") is False and res.get("skipped") == "busy")

    # No CUDA available.
    fake.available = False
    res = gpu_memory.maybe_trim("test_nocuda", force=True)
    check("no-CUDA environment skips without error", res.get("trimmed") is False and res.get("skipped") == "no_cuda")

    # Restore real import state for any following test in same process.
    sys.modules.pop("torch", None)

    # TTS unload must explicitly dismantle the voxtream generator (CUDA graph
    # wrapper cycles otherwise keep ~1.4 GB allocated after unload/reload).
    from backend.config import Settings
    from backend.tts import TTSService

    check(
        "TTS quantization defaults to int8 weight-only and accepts b8/int8 aliases",
        TTSService._QUANT_ALIASES.get("b8") == "int8_weight_only"
        and TTSService._QUANT_ALIASES.get("int8") == "int8_weight_only"
        and TTSService._QUANT_ALIASES.get("none") == "none"
        and Settings().tts_quant == "int8",
        f"aliases={TTSService._QUANT_ALIASES}",
    )
    check(
        "embedding model stays resident by default (idle auto-unload off)",
        Settings().embedding_idle_unload_seconds == 0,
        f"idle_unload={Settings().embedding_idle_unload_seconds}",
    )

    class FakeGraph:
        def __init__(self):
            self._graph = object()
            self.func = object()
            self.reset_called = False

        def reset(self):
            self.reset_called = True
            self._graph = None
            self._output = None
            self._args = None

    class FakeModel:
        def __init__(self):
            self._temp_former = FakeGraph()
            self._generate_acoustic_mog = FakeGraph()

    class FakePhone:
        def __init__(self):
            self.step_fn = FakeGraph()

    class FakeDecoder:
        def __init__(self):
            self._graphed_decode = FakeGraph()

    fake_model = FakeModel()
    fake_model.phone_sink_attention = FakePhone()
    fake_gen = types.SimpleNamespace(
        model=fake_model,
        mimi=object(),
        ctx=object(),
        _mimi_decoder=FakeDecoder(),
        _mimi_stream_ctx=object(),
        _autocast_ctx=object(),
        frontend=object(),
        spk_rate_config={"en": {}},
        gguf=None,
    )
    TTSService._extract_generator(fake_gen)
    check(
        "TTS unload resets CUDA graph wrappers and clears heavy generator attributes",
        all(getattr(fake_gen, a, "missing") is None for a in ("model", "mimi", "ctx", "_mimi_decoder", "_mimi_stream_ctx", "_autocast_ctx", "frontend", "spk_rate_config"))
        and fake_model._temp_former.reset_called
        and fake_model._generate_acoustic_mog.reset_called
        and fake_model.phone_sink_attention.step_fn.reset_called
        and fake_model._temp_former.func is None,
        "explicit dismantle",
    )

    print("\nGPU memory policy tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
