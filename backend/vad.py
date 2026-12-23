"""CPU-only streaming voice activity detection backed by FireRedVAD Stream-VAD.

Architecture
------------
* :class:`FireRedVADEngine` owns the DFSMN model weights, CMVN/fbank feature
  extractor and validated CPU placement.  It is created **once at backend
  startup** and shared by every WebSocket call session.  Nothing in this module
  ever moves a tensor to CUDA or calls a CUDA kernel.
* :class:`StreamingVAD` is a lightweight per-session runtime created by
  ``engine.new_session()``.  It owns only buffers, the rolling pre-roll ring,
  the streaming post-processor and the DFSMN cache tensors, so concurrent calls
  never share mutable VAD state and connecting a session never reloads weights.

FireRedVAD's streaming model consumes 25 ms windows hopped every 10 ms.  The
official chunkwise API takes windows of ``FRAME_LENGTH + (N-1)*FRAME_SHIFT``
samples with a hop of ``N*FRAME_SHIFT`` samples.  We use N=3 (45 ms window,
30 ms hop, three 10 ms frames per call), which keeps latency tiny while feeding
the DFSMN model exactly the frames it was trained on.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

log = logging.getLogger("hikasha.vad")

SAMPLE_RATE = 16000
FRAME_SHIFT_SAMPLES = 160  # 10 ms
FRAME_LENGTH_SAMPLES = 400  # 25 ms
FRAMES_PER_CHUNK = 3
CHUNK_LEN = FRAME_LENGTH_SAMPLES + (FRAMES_PER_CHUNK - 1) * FRAME_SHIFT_SAMPLES  # 720
CHUNK_SHIFT = FRAMES_PER_CHUNK * FRAME_SHIFT_SAMPLES  # 480


@dataclass
class VadStart:
    frame: int
    prob: float


@dataclass
class VadEnd:
    audio: np.ndarray  # int16 mono @ 16 kHz, includes a short trailing silence
    frame: int
    prob: float

    @property
    def duration(self) -> float:
        return float(self.audio.size) / SAMPLE_RATE


@dataclass
class VadStep:
    starts: List[VadStart] = field(default_factory=list)
    ends: List[VadEnd] = field(default_factory=list)
    last_smoothed: float = 0.0
    max_smoothed: float = 0.0
    frames_processed: int = 0
    speech: bool = False
    dropped_noise: int = 0

    def to_dict(self) -> dict:
        return {
            "starts": [asdict(s) for s in self.starts],
            "ends": [
                {"frame": e.frame, "prob": e.prob, "duration": round(e.duration, 3)}
                for e in self.ends
            ],
            "last_smoothed": self.last_smoothed,
            "max_smoothed": self.max_smoothed,
            "frames_processed": self.frames_processed,
            "speech": self.speech,
            "dropped_noise": self.dropped_noise,
        }


class FireRedVADEngine:
    """Process-wide, CPU-only FireRedVAD Stream-VAD model (loaded once)."""

    def __init__(
        self,
        model_dir: str,
        *,
        threshold: float = 0.4,
        smooth_window_size: int = 5,
        min_speech_frame: int = 8,
        pad_start_frame: int = 5,
        min_silence_frame: int = 40,
        max_speech_frame: int = 2400,
        speech_min_rms: float = 0.015,
        warmup: bool = True,
    ) -> None:
        import torch
        from fireredvad import FireRedStreamVad, FireRedStreamVadConfig

        self.model_dir = str(model_dir)
        self.device = "cpu"
        self.uses_gpu = False
        # Second-stage human-speech gate (linear float RMS on 20 ms frames).
        # FireRedVAD decides acoustically; this rejects non-speech start/end
        # events (clicks, bumps, very short bursts) before they can open a mic
        # turn.  Speech fixtures sit around 0.03-0.08 median RMS, so 0.015 is a
        # safe floor above typical room noise while still admitting soft speech.
        self.speech_min_rms = float(speech_min_rms)
        self._cuda_before_load = bool(torch.cuda.is_initialized())
        t0 = time.perf_counter()

        self.config = FireRedStreamVadConfig(
            use_gpu=False,  # hard-coded: VAD must never use the GPU
            smooth_window_size=int(smooth_window_size),
            speech_threshold=float(threshold),
            pad_start_frame=int(pad_start_frame),
            min_speech_frame=int(min_speech_frame),
            max_speech_frame=int(max_speech_frame),
            min_silence_frame=int(min_silence_frame),
            chunk_max_frame=30000,
        )
        # Model weights are loaded from disk exactly once, here at startup.
        loaded = FireRedStreamVad.from_pretrained(self.model_dir, self.config)
        self.audio_feat = loaded.audio_feat
        self.vad_model = loaded.vad_model.cpu().eval()
        # Drop the reference to the loader object (its per-stream postprocessor
        # and caches are not shared); every session constructs its own.
        del loaded
        for param in self.vad_model.parameters():
            param.requires_grad_(False)
        self._lock = threading.Lock()

        # ---- explicit CPU-only guards -------------------------------------
        devices = {p.device.type for p in self.vad_model.parameters()}
        devices |= {b.device.type for b in self.vad_model.buffers()}
        if devices - {"cpu"}:
            raise RuntimeError(f"FireRedVAD must be CPU-only, found tensors on {sorted(devices)}")
        self.param_count = int(sum(p.numel() for p in self.vad_model.parameters()))
        self.load_seconds = time.perf_counter() - t0
        self.cuda_initialized_after_load = bool(torch.cuda.is_initialized())
        self.cuda_touched_during_load = (not self._cuda_before_load) and self.cuda_initialized_after_load
        self.warmup_seconds: Optional[float] = None

        log.info(
            "FireRedVAD Stream-VAD engine loaded once on %s (params=%d, load=%.2fs, cuda_initialized_by_vad=%s)",
            self.device,
            self.param_count,
            self.load_seconds,
            self.cuda_touched_during_load,
        )

        if warmup:
            t_w = time.perf_counter()
            probe = self.new_session()
            # 0.6 s of silence in 20 ms chunks exercises fbank + DFSMN forward
            # and initializes its one-time CPU kernel paths/caches.
            silence = np.zeros(320, dtype=np.int16)
            for _ in range(30):
                probe.process(silence)
            self.warmup_seconds = time.perf_counter() - t_w
            self.cuda_initialized_after_warmup = bool(torch.cuda.is_initialized())
            if self.cuda_initialized_after_warmup and not self.cuda_initialized_after_load:
                self.cuda_touched_during_load = True
            log.info("FireRedVAD engine warmup done in %.3fs", self.warmup_seconds)

    def new_session(self) -> "StreamingVAD":
        """Create fresh per-session VAD state using the shared weights."""
        return StreamingVAD(self)

    def infer_chunk(self, audio_chunk: np.ndarray, caches):
        """Run one 720-sample window on CPU. Returns (raw_probs, new_caches)."""
        import torch

        # Shared model is read-only and protected by a small lock; each session
        # passes and receives its own cache tensors.
        with self._lock:
            feats, _dur = self.audio_feat.extract(audio_chunk)
            if feats.device.type != "cpu":  # defensive; extract always builds CPU fbank
                raise RuntimeError(f"FireRedVAD features unexpectedly on {feats.device}")
            with torch.inference_mode():
                probs, new_caches = self.vad_model.forward(feats.unsqueeze(0), caches=caches)
            raw_probs = probs.detach().cpu().squeeze().tolist()
        if isinstance(raw_probs, (float, int)):
            raw_probs = [float(raw_probs)]
        return [float(p) for p in raw_probs], new_caches

    def status_dict(self) -> dict:
        return {
            "engine": "FireRedVAD Stream-VAD",
            "device": self.device,
            "uses_gpu": False,
            "loaded": True,
            "loaded_at_startup": True,
            "loaded_once": True,
            "shared_across_sessions": True,
            "model_dir": self.model_dir,
            "param_count": self.param_count,
            "load_seconds": round(self.load_seconds, 3),
            "warmup_seconds": None if self.warmup_seconds is None else round(self.warmup_seconds, 3),
            "cuda_initialized_by_vad": bool(self.cuda_touched_during_load),
            "cuda_initialized_before_vad_load": self._cuda_before_load,
            "threshold": self.config.speech_threshold,
            "smooth_window_size": self.config.smooth_window_size,
            "min_speech_frames": self.config.min_speech_frame,
            "pad_start_frames": self.config.pad_start_frame,
            "min_silence_frames": self.config.min_silence_frame,
            "max_speech_frames": self.config.max_speech_frame,
            "endpoint_ms": self.config.min_silence_frame * 10,
            "hop_ms": CHUNK_SHIFT * 1000 // SAMPLE_RATE,
            "speech_min_rms": self.speech_min_rms,
            "energy_gate": True,
        }


class StreamingVAD:
    """Per-session VAD state; uses shared CPU weights from FireRedVADEngine."""

    def __init__(
        self,
        engine: FireRedVADEngine,
        *,
        ring_seconds: float = 4.0,
        pre_pad_samples: int = 80,
    ) -> None:
        from fireredvad.core.stream_vad_postprocessor import StreamVadPostprocessor

        self.engine = engine
        self.config = engine.config
        cfg = self.config
        self._postprocessor = StreamVadPostprocessor(
            cfg.smooth_window_size,
            cfg.speech_threshold,
            cfg.pad_start_frame,
            cfg.min_speech_frame,
            cfg.max_speech_frame,
            cfg.min_silence_frame,
        )
        self._model_caches = None
        self._pre_pad = int(pre_pad_samples)
        self._ring_max = int(ring_seconds * SAMPLE_RATE)
        self.reset()

    def reset(self) -> None:
        self._postprocessor.reset()
        self._model_caches = None
        self._vbuf = np.zeros(0, dtype=np.int16)
        self._ring = np.zeros(0, dtype=np.int16)
        self._ring_start = 0
        self._total_received = 0
        self._utt_chunks: List[np.ndarray] = []
        self._utt_start = -1
        self._frames_processed = 0
        self.in_speech = False
        self.last_smoothed = 0.0

    # ------------------------------------------------------------------ ring
    def _append_ring(self, pcm: np.ndarray) -> None:
        if pcm.size:
            self._ring = np.concatenate((self._ring, pcm)) if self._ring.size else pcm.copy()
            self._total_received += int(pcm.size)
            if self._ring.size > self._ring_max:
                drop = self._ring.size - self._ring_max
                self._ring = self._ring[drop:]
                self._ring_start += int(drop)

    def _ring_extract(self, start_abs: int, end_abs: int) -> np.ndarray:
        start = max(int(start_abs), self._ring_start)
        end = min(int(end_abs), self._total_received)
        if end <= start:
            return np.zeros(0, dtype=np.int16)
        i0 = start - self._ring_start
        i1 = end - self._ring_start
        return self._ring[i0:i1].copy()

    def _begin_utterance(self, speech_start_frame: int) -> None:
        # speech_start_frame is 1-based and already back-dated by FireRedVAD's
        # pad_start_frame.  Subtract a tiny extra pre-roll for safety.
        start_abs = max(0, (int(speech_start_frame) - 1) * FRAME_SHIFT_SAMPLES - self._pre_pad)
        self._utt_start = start_abs
        self._utt_chunks = [self._ring_extract(start_abs, self._total_received)]
        self.in_speech = True

    @staticmethod
    def _frame_rms(audio: np.ndarray, frame: int = 320) -> np.ndarray:
        if audio.size < frame:
            return np.zeros(0, dtype=np.float32)
        n = (audio.size // frame) * frame
        f = audio[:n].astype(np.float32) / 32768.0
        return np.sqrt(np.mean(f.reshape(-1, frame) ** 2, axis=1))

    def _recent_energy_ok(
        self,
        window_samples: int = 3200,
        min_rms: Optional[float] = None,
    ) -> bool:
        """True when the last ~200 ms contains real voice-band energy.

        With ``min_rms`` (barge-in echo guard) the gate is stricter: at least
        100 ms (5 of ten 20 ms frames) sustained above the raised floor and a
        peak 1.6x above it, so speaker echo / room noise cannot interrupt TTS.
        """
        if self._ring.size == 0:
            return False
        recent = self._ring[-int(window_samples):]
        rms = self._frame_rms(recent)
        if rms.size == 0:
            return False
        engine_floor = float(getattr(self.engine, "speech_min_rms", 0.015))
        if min_rms is None:
            gate = engine_floor
            min_active = 3
            peak_multiplier = 1.75
        else:
            gate = max(engine_floor, float(min_rms))
            min_active = 5
            peak_multiplier = 1.6
        active = rms >= gate
        # Require sustained above-floor energy plus a clear peak so isolated
        # clicks/bumps and background rumble fail.
        return int(active.sum()) >= min_active and float(rms.max()) >= gate * peak_multiplier

    def _audio_has_speech(self, audio: np.ndarray) -> bool:
        rms = self._frame_rms(audio)
        if rms.size == 0:
            return False
        gate = float(getattr(self.engine, "speech_min_rms", 0.015))
        active = rms >= gate
        # At least 80 ms of voiced energy and a peak >= 1.75x the floor.
        return int(active.sum()) >= 4 and float(rms.max()) >= gate * 1.75

    def _finish_utterance(self, frame: int, prob: float) -> VadEnd:
        if self._utt_chunks:
            audio = np.concatenate(self._utt_chunks).astype(np.int16, copy=False)
        else:
            audio = np.zeros(0, dtype=np.int16)
        self._utt_chunks = []
        self._utt_start = -1
        self.in_speech = False
        return VadEnd(audio=audio, frame=int(frame), prob=float(prob))

    # --------------------------------------------------------------- process
    def process(self, pcm: np.ndarray, *, min_start_rms: Optional[float] = None) -> VadStep:
        """Feed arbitrary-length int16 mono 16 kHz PCM. Returns VAD events.

        ``min_start_rms`` optionally raises/strengthens the energy gate for
        new speech starts only (used while TTS may be audible, so echo cannot
        open a barge-in turn); already-open utterances and endpoints are
        handled unchanged.
        """
        if not isinstance(pcm, np.ndarray):
            pcm = np.asarray(pcm)
        if pcm.dtype != np.int16:
            pcm = pcm.astype(np.int16, copy=False)
        pcm = pcm.reshape(-1)
        step = VadStep(frames_processed=self._frames_processed, speech=self.in_speech)
        if pcm.size == 0:
            step.last_smoothed = round(float(self.last_smoothed), 3)
            return step

        self._append_ring(pcm)
        # A speech segment already in progress owns this PCM.  Appending before
        # processing results guarantees the tail of the utterance is not lost
        # when FireRedVAD confirms the endpoint inside this chunk.
        if self.in_speech:
            self._utt_chunks.append(pcm.copy())
        self._vbuf = np.concatenate((self._vbuf, pcm)) if self._vbuf.size else pcm.copy()

        while self._vbuf.size >= CHUNK_LEN:
            window = self._vbuf[:CHUNK_LEN]
            raw_probs, self._model_caches = self.engine.infer_chunk(window, self._model_caches)
            self._vbuf = self._vbuf[CHUNK_SHIFT:]
            for raw_prob in raw_probs:
                r = self._postprocessor.process_one_frame(float(raw_prob))
                self._frames_processed += 1
                smoothed = float(r.smoothed_prob)
                self.last_smoothed = smoothed
                step.frames_processed = self._frames_processed
                step.last_smoothed = round(smoothed, 3)
                step.max_smoothed = max(step.max_smoothed, smoothed)

                if r.is_speech_start:
                    if self._recent_energy_ok(min_rms=min_start_rms):
                        self._begin_utterance(int(r.speech_start_frame))
                        step.starts.append(VadStart(frame=int(r.speech_start_frame), prob=round(smoothed, 3)))
                    else:
                        # Acoustic VAD fired on a click/bump with no real speech
                        # energy: ignore the start completely so no turn opens.
                        step.dropped_noise += 1
                if r.is_speech_end and self.in_speech:
                    end = self._finish_utterance(int(r.frame_idx), smoothed)
                    if self._audio_has_speech(end.audio):
                        step.ends.append(end)
                    else:
                        # Human-speech gate: drop non-speech segments (no ASR,
                        # no LLM, no reply).
                        step.dropped_noise += 1

        step.speech = self.in_speech
        return step

    # ---------------------------------------------------------------- extras
    def current_utterance(self) -> np.ndarray:
        """Best-effort audio of the in-progress utterance (used by /commit)."""
        if self.in_speech and self._utt_chunks:
            return np.concatenate(self._utt_chunks).astype(np.int16, copy=False)
        if self._utt_start >= 0:
            return self._ring_extract(self._utt_start, self._total_received)
        # No speech start seen yet: return up to the last 8 seconds.
        return self._ring_extract(max(0, self._total_received - SAMPLE_RATE * 8), self._total_received)

    def force_end(self) -> Optional[VadEnd]:
        """Finalize the current utterance and reset VAD state cleanly."""
        if not self.in_speech:
            return None
        if self._utt_chunks:
            audio = np.concatenate(self._utt_chunks).astype(np.int16, copy=False)
        else:
            audio = np.zeros(0, dtype=np.int16)
        end = VadEnd(audio=audio, frame=self._frames_processed, prob=self.last_smoothed)
        self.reset()
        return end
