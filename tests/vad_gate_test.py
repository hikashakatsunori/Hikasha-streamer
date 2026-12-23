"""CPU-only unit checks for the FireRedVAD human-speech energy gate.

Verifies that:
  * the shared CPU VAD engine still detects/endpoints real speech fixtures
  * silence and synthetic noise never open an utterance
  * the second-stage RMS gate drops isolated clicks and noise segments
  * VAD remains CPU-only (no CUDA initialization)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.vad import FireRedVADEngine, SAMPLE_RATE, StreamingVAD  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} - {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def feed_session(vad: StreamingVAD, pcm: np.ndarray, chunk: int = 320, min_start_rms: float | None = None):
    starts, ends = [], []
    for i in range(0, len(pcm), chunk):
        if min_start_rms is None:
            step = vad.process(pcm[i : i + chunk])
        else:
            step = vad.process(pcm[i : i + chunk], min_start_rms=min_start_rms)
        starts.extend(step.starts)
        ends.extend(step.ends)
    return starts, ends


def main() -> int:
    import torch

    cuda_before = bool(torch.cuda.is_initialized())
    s = get_settings()
    engine = FireRedVADEngine(
        str(s.firered_stream_vad_dir),
        threshold=s.vad_threshold,
        smooth_window_size=s.vad_smooth_window,
        min_speech_frame=s.vad_min_speech_frames,
        pad_start_frame=s.vad_pad_start_frames,
        min_silence_frame=s.vad_min_silence_frames,
        max_speech_frame=s.vad_max_speech_frames,
        speech_min_rms=s.vad_min_rms,
        warmup=True,
    )
    check("VAD engine stays CPU-only", not torch.cuda.is_initialized() and engine.device == "cpu")
    check("energy gate configured", engine.speech_min_rms == s.vad_min_rms and engine.status_dict().get("energy_gate") is True,
          f"min_rms={engine.speech_min_rms}")

    # 1) silence / noise never open an utterance
    rng = np.random.default_rng(11)
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.int16)
    noise = (rng.normal(0, 0.016, SAMPLE_RATE * 2) * 32768).clip(-32768, 32767).astype(np.int16)
    for name, pcm in [("digital silence", silence), ("white noise", noise)]:
        starts, ends = feed_session(engine.new_session(), pcm)
        check(f"{name} produces no VAD start/end", len(starts) == 0 and len(ends) == 0,
              f"starts={len(starts)} ends={len(ends)}")

    # 2) real speech fixture still opens and endpoints; audio contains speech energy
    fixture = FIXTURES / "user_turn_1.wav"
    pcm, sr = sf.read(str(fixture), dtype="int16")
    assert sr == SAMPLE_RATE
    stream = np.concatenate([
        np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.int16),
        pcm,
        np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.int16),
    ])
    vad = engine.new_session()
    starts, ends = feed_session(vad, stream)
    check("speech fixture detected + endpointed", len(starts) == 1 and len(ends) == 1,
          f"starts={len(starts)} ends={len(ends)}")
    if ends:
        end = ends[0]
        check("fixture utterance kept by energy gate", end.duration >= 2.5 and vad._audio_has_speech(end.audio),
              f"duration={end.duration:.2f}s")
        # Sanity: the kept audio actually contains near the full fixture.
        check("fixture utterance not truncated", end.duration >= 2.4, f"{end.duration:.2f}s")

    # 3) second-stage energy gate on synthetic audio
    probe = StreamingVAD(engine)
    silence_short = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.int16)
    click = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.int16)
    click[1600:1660] = 24000  # single ~4 ms click
    burst = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.int16)
    t = np.arange(int(0.12 * SAMPLE_RATE)) / SAMPLE_RATE
    burst[1600 : 1600 + t.size] = (np.sin(2 * np.pi * 220 * t) * 12000).astype(np.int16)
    noise_seg = (rng.normal(0, 0.004, int(0.5 * SAMPLE_RATE)) * 32768).astype(np.int16)
    check("silence rejected by energy gate", not probe._audio_has_speech(silence_short))
    check("isolated click rejected by energy gate", not probe._audio_has_speech(click))
    check("low noise rejected by energy gate", not probe._audio_has_speech(noise_seg))
    check("voiced burst accepted by energy gate", probe._audio_has_speech(burst))

    # 4) energy gate ignores acoustic start when ring has no voice energy:
    #    emulate by feeding zeros then checking _recent_energy_ok, then a burst.
    probe2 = StreamingVAD(engine)
    probe2._append_ring(np.zeros(3200, dtype=np.int16))
    check("recent-energy gate rejects quiet ring", not probe2._recent_energy_ok())
    probe2._append_ring(burst[:3200])
    check("recent-energy gate accepts voiced ring", probe2._recent_energy_ok())

    # 4b) echo-guard (barge) energy gate: moderate energy passes the normal
    #     gate but must fail the stricter start gate; loud speech passes both.
    tt = np.arange(3200) / SAMPLE_RATE
    moderate = (np.sin(2 * np.pi * 220 * tt) * 0.04 * 32768).astype(np.int16)  # RMS ~0.028
    loud = (np.sin(2 * np.pi * 220 * tt) * 0.5 * 32768).astype(np.int16)  # RMS ~0.35
    quiet_echo = StreamingVAD(engine)
    quiet_echo._append_ring(moderate)
    check(
        "echo guard: moderate audio passes normal gate but is rejected during TTS",
        quiet_echo._recent_energy_ok()
        and not quiet_echo._recent_energy_ok(min_rms=float(s.vad_min_rms) * 3.3),
        f"normal={quiet_echo._recent_energy_ok()} guarded={quiet_echo._recent_energy_ok(min_rms=float(s.vad_min_rms) * 3.3)}",
    )
    loud_ring = StreamingVAD(engine)
    loud_ring._append_ring(loud)
    barge_floor = float(getattr(s, "barge_min_rms", 0.05))
    check(
        "echo guard: loud near-field speech passes stricter barge gate",
        loud_ring._recent_energy_ok(min_rms=barge_floor),
        f"floor={barge_floor}",
    )
    # End-to-end: the loud fixture still opens a turn under the echo guard.
    guarded_vad = engine.new_session()
    g_starts, g_ends = feed_session(guarded_vad, stream, min_start_rms=barge_floor)
    check(
        "echo guard: real speech fixture still detected under stricter gate",
        len(g_starts) == 1 and len(g_ends) == 1,
        f"starts={len(g_starts)} ends={len(g_ends)}",
    )

    # 5) per-session state isolation: an open utterance in one session must not
    #    leak starts/ends/buffered audio into another session, and each keeps
    #    its own utterance audio.
    mid = int(1.5 * SAMPLE_RATE)
    s1 = engine.new_session()
    s2 = engine.new_session()
    prefix = np.concatenate([np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.int16), pcm[:mid]])
    s1_prefix_starts, s1_prefix_ends = feed_session(s1, prefix)
    s2_starts, s2_ends = feed_session(s2, stream)
    tail = np.concatenate([pcm[mid:], np.zeros(int(1.2 * SAMPLE_RATE), dtype=np.int16)])
    s1_tail_starts, s1_tail_ends = feed_session(s1, tail)
    check(
        "VAD sessions are isolated (no state/audio bleed)",
        len(s1_prefix_starts) == 1
        and len(s1_prefix_ends) == 0
        and s1.in_speech is False
        and len(s2_starts) == 1
        and len(s2_ends) == 1
        and len(s1_tail_starts) == 0
        and len(s1_tail_ends) == 1
        and s1_tail_ends[0].duration >= 2.4
        and s2_ends[0].duration >= 2.4,
        f"s1 prefix=({len(s1_prefix_starts)},{len(s1_prefix_ends)}) tail=({len(s1_tail_starts)},{len(s1_tail_ends)}) "
        f"s2=({len(s2_starts)},{len(s2_ends)}) s1dur={s1_tail_ends[0].duration if s1_tail_ends else 0:.2f}",
    )

    check("CUDA still not initialized after VAD gate checks",
          (not torch.cuda.is_initialized()) or cuda_before)

    print("\nVAD gate tests:", "PASS" if not failures else f"FAILED ({len(failures)}): {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
