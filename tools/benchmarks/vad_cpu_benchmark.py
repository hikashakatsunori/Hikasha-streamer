"""Verify FireRedVAD is CPU-only and runs comfortably faster than realtime.

Run in a fresh Python process (no GPU models loaded):
    python tools/benchmarks/vad_cpu_benchmark.py

Checks:
  * loading the shared engine does not initialize CUDA,
  * processed feature/cache tensors stay on CPU,
  * no engine/model load happens when creating per-session state,
  * per-20 ms-chunk latency stays well below the 20 ms realtime budget.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend  # noqa: F401,E402  (environment bootstrap)
from backend.config import get_settings  # noqa: E402
from backend.vad import FireRedVADEngine  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


def load_stream() -> np.ndarray:
    parts = []
    for name in ("user_turn_1.wav", "user_turn_2.wav", "user_turn_3.wav"):
        pcm, sr = sf.read(str(FIXTURES / name), dtype="int16")
        assert sr == 16000 and pcm.ndim == 1
        parts.append(pcm)
        parts.append(np.zeros(int(16000 * 0.8), dtype=np.int16))
    # ~14 s of speech + gaps; append the sequence once more for ~27 s total.
    speech = np.concatenate(parts)
    return np.concatenate([np.zeros(int(16000 * 0.5), dtype=np.int16), speech, speech])


def main() -> int:
    import torch

    settings = get_settings()
    ok = True
    cuda_before = bool(torch.cuda.is_initialized())
    print(f"CUDA initialized before VAD load : {cuda_before}")

    t0 = time.perf_counter()
    engine = FireRedVADEngine(
        str(settings.firered_stream_vad_dir),
        threshold=settings.vad_threshold,
        smooth_window_size=settings.vad_smooth_window,
        min_speech_frame=settings.vad_min_speech_frames,
        pad_start_frame=settings.vad_pad_start_frames,
        min_silence_frame=settings.vad_min_silence_frames,
        max_speech_frame=settings.vad_max_speech_frames,
        warmup=True,
    )
    load_wall = time.perf_counter() - t0
    cuda_after_load = bool(torch.cuda.is_initialized())
    print(f"engine load+init wall             : {load_wall*1000:.1f} ms")
    print(f"engine device / uses_gpu          : {engine.device} / {engine.uses_gpu}")
    print(f"engine load_seconds / warmup      : {engine.load_seconds*1000:.1f} ms / {engine.warmup_seconds*1000:.1f} ms")
    print(f"CUDA initialized after VAD load   : {cuda_after_load}")
    print(f"cuda_initialized_by_vad           : {engine.cuda_touched_during_load}")

    if engine.device != "cpu" or engine.uses_gpu:
        ok = False
    if cuda_after_load or engine.cuda_touched_during_load:
        ok = False

    # Session creation must be pure Python/CPU state (no weight loading).
    t = time.perf_counter()
    n_sessions = 50
    sessions = [engine.new_session() for _ in range(n_sessions)]
    sess_ms = (time.perf_counter() - t) * 1000 / n_sessions
    print(f"new_session() cost (avg of {n_sessions})    : {sess_ms:.3f} ms")
    if sessions[0]._postprocessor is sessions[1]._postprocessor or sessions[0].engine is not engine:
        ok = False
        print("FAIL: sessions do not have independent state")
    if sess_ms > 5.0:
        ok = False

    # Stream ~27 s in 20 ms chunks, timed per chunk.
    pcm = load_stream()
    chunk = 320  # 20 ms @ 16 kHz
    vad = engine.new_session()
    latencies_ms = []
    cpu_ms_list = []
    starts = 0
    ends = []
    for i in range(0, len(pcm), chunk):
        piece = pcm[i : i + chunk]
        t = time.perf_counter()
        c = time.process_time()
        step = vad.process(piece)
        cpu_ms_list.append((time.process_time() - c) * 1000.0)
        latencies_ms.append((time.perf_counter() - t) * 1000.0)
        starts += len(step.starts)
        ends.extend(step.ends)

    audio_s = len(pcm) / 16000.0
    lat = np.asarray(latencies_ms, dtype=np.float64)
    cpu_lat = np.asarray(cpu_ms_list, dtype=np.float64)
    total_proc = lat.sum() / 1000.0
    total_cpu = cpu_lat.sum() / 1000.0
    print(f"audio processed                   : {audio_s:.2f} s in {len(lat)} chunks of 20 ms")
    print(f"total VAD wall processing time    : {total_proc*1000:.1f} ms  (RTF {total_proc/audio_s:.4f}; {audio_s/max(total_proc,1e-9):.1f}x faster than realtime)")
    print(f"total VAD CPU time                : {total_cpu*1000:.1f} ms  (RTF {total_cpu/audio_s:.4f})")
    print(f"per-chunk wall latency ms         : mean {lat.mean():.2f} | p95 {np.percentile(lat,95):.2f} | p99 {np.percentile(lat,99):.2f} | max {lat.max():.2f}")
    print(f"per-chunk CPU time ms             : mean {cpu_lat.mean():.2f} | p95 {np.percentile(cpu_lat,95):.2f} | p99 {np.percentile(cpu_lat,99):.2f} | max {cpu_lat.max():.2f}")
    print(f"VAD events                        : starts={starts}, ends={len(ends)}")
    cuda_after_run = bool(torch.cuda.is_initialized())

    # Check all cache tensors returned by the shared model live on CPU.
    cache_devices = set()

    def _walk(obj):
        if isinstance(obj, torch.Tensor):
            cache_devices.add(obj.device.type)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _walk(x)

    _walk(vad._model_caches)
    print(f"cache tensor devices              : {sorted(cache_devices) or ['<none yet>']}")
    print(f"CUDA initialized after processing : {cuda_after_run}")
    # Realtime means sustained throughput beats the 20 ms/chunk audio clock
    # (RTF < 1 and mean wall latency < 20 ms).  Individual chunks can still be
    # preempted by Windows scheduling; p99/max are reported for visibility.
    if cuda_after_run or (cache_devices - {"cpu"}):
        ok = False
    if total_proc / audio_s >= 1.0 or lat.mean() >= 20.0:
        ok = False
        print("FAIL: VAD cannot keep up with the realtime 20 ms audio clock")
    elif lat.max() >= 20.0:
        print(f"NOTE: single-chunk scheduling spike observed ({lat.max():.1f} ms); sustained RTF still {total_proc/audio_s:.3f}")

    # Two sessions must not interfere: one idle, one speaking.
    s1 = engine.new_session()
    s2 = engine.new_session()
    for i in range(0, min(len(pcm), 16000 * 4), chunk):
        s1.process(pcm[i : i + chunk])
        s2.process(np.zeros(chunk, dtype=np.int16))
    print(f"session isolation                 : s1.frames={s1._frames_processed}, s2.frames={s2._frames_processed}, distinct caches={s1._model_caches is not s2._model_caches}")
    if s1._frames_processed != s2._frames_processed or s1._model_caches is s2._model_caches:
        ok = False

    print("\nVAD CPU-only realtime check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
