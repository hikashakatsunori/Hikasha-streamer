"""Reference-voice preparation, validation and registry.

VoXtream3 clones a voice from 3-15 s of speech.  The user's reference can be any
format ffmpeg/librosa can decode; we convert it to a mono 44.1 kHz 16-bit WAV
in the runtime directory and validate it with FireRedVAD so the UI can warn
when a reference does not contain speech (e.g. white noise).
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

log = logging.getLogger("hikasha.voice")

TARGET_SR = 44100


@dataclass
class VoiceInfo:
    id: str
    name: str
    description: str
    original_path: str
    prepared_path: str
    duration_sec: float
    sample_rate: int
    speech_sec: float
    quality: str  # "ok" | "no_speech_detected" | "error"
    warning: Optional[str] = None
    source: str = "user"  # "user" | "builtin"

    def to_dict(self) -> dict:
        return asdict(self)


def _trim_silence(mono: np.ndarray, sr: int, threshold_ratio: float = 0.004, margin_ms: float = 40.0) -> np.ndarray:
    """Trim silent edges for speech recordings; leaves noise-like audio intact."""
    if mono.size == 0:
        return mono
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-6:
        return mono
    threshold = max(peak * threshold_ratio, 1e-5)
    idx = np.flatnonzero(np.abs(mono) > threshold)
    if idx.size == 0:
        return mono
    margin = int(sr * margin_ms / 1000.0)
    start = max(0, int(idx[0]) - margin)
    end = min(mono.size, int(idx[-1]) + 1 + margin)
    trimmed = mono[start:end]
    # Keep at least 3 s when possible; tiny clips hurt zero-shot cloning.
    if trimmed.size < sr * 3 and mono.size >= sr * 3:
        return mono
    return trimmed


def prepare_reference_wav(
    source: Path,
    destination: Path,
    max_seconds: float = 20.0,
    target_sr: int = TARGET_SR,
) -> tuple[float, int]:
    """Decode any audio file into a clean mono WAV. Returns (duration, sr)."""
    import librosa  # imported lazily: startup cost only once

    data, orig_sr = sf.read(str(source), dtype="float32", always_2d=True)
    if data.size == 0:
        raise ValueError(f"audio file is empty: {source}")
    mono = data.mean(axis=1).astype(np.float32)
    if int(orig_sr) != target_sr:
        mono = librosa.resample(mono, orig_sr=int(orig_sr), target_sr=target_sr).astype(np.float32)

    mono = _trim_silence(mono, target_sr)
    max_samples = int(target_sr * max_seconds)
    if mono.size > max_samples:
        mono = mono[:max_samples]
    if mono.size < target_sr * 0.5:
        raise ValueError(f"reference audio is too short ({mono.size / target_sr:.2f}s): {source}")

    # De-click and keep headroom; VoXtream applies loudness normalization.
    fade = min(int(target_sr * 0.01), mono.size // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        mono[:fade] *= ramp
        mono[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(mono)))
    if peak > 0.95:
        mono = mono * (0.95 / peak)

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp.wav")
    sf.write(str(tmp), mono, target_sr, subtype="PCM_16")
    tmp.replace(destination)
    return float(mono.size / target_sr), target_sr


class _SpeechValidator:
    """Lazy FireRedVAD batch validator used for voice-reference quality checks."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._vad = None
        self._failed = False

    def speech_seconds(self, wav_path: Path) -> float:
        if self._failed:
            return -1.0
        try:
            if self._vad is None:
                from fireredvad import FireRedVad, FireRedVadConfig

                vad = FireRedVad.from_pretrained(
                    str(self.model_dir),
                    FireRedVadConfig(use_gpu=False),  # CPU-only
                )
                vad.vad_model.cpu().eval()
                devices = {p.device.type for p in vad.vad_model.parameters()}
                if devices - {"cpu"}:
                    raise RuntimeError(f"batch FireRedVad must be CPU-only, found {sorted(devices)}")
                self._vad = vad
            import librosa

            data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1).astype(np.float32)
            if sr != 16000:
                mono = librosa.resample(mono, orig_sr=int(sr), target_sr=16000).astype(np.float32)
            pcm16 = np.clip(np.round(mono * 32768.0), -32768, 32767).astype(np.int16)
            result, _ = self._vad.detect(pcm16)
            total = 0.0
            for start, end in result.get("timestamps", []):
                total += max(0.0, float(end) - float(start))
            return total
        except Exception as exc:  # pragma: no cover
            log.warning("FireRedVAD voice validation unavailable: %r", exc)
            self._failed = True
            return -1.0


class VoiceManager:
    """Prepares and exposes the user's reference voice and built-in fallbacks."""

    def __init__(self, settings, builtin_assets_dir: Optional[Path] = None) -> None:
        self.settings = settings
        self.voice_source_path: Optional[Path] = settings.voice_source_path
        self.max_seconds = float(settings.voice_max_seconds)
        self.out_dir = Path(settings.prepared_voices_dir)
        if builtin_assets_dir is None:
            import voxtream

            builtin_assets_dir = Path(voxtream.__file__).resolve().parent / "_resources" / "assets" / "audio"
        self.builtin_assets_dir = Path(builtin_assets_dir)
        self.validator = _SpeechValidator(Path(settings.firered_batch_vad_dir))
        self.voices: Dict[str, VoiceInfo] = {}
        self.default_voice_id: str = settings.tts_voice_id

    def _register(
        self,
        voice_id: str,
        name: str,
        description: str,
        source: Path,
        source_kind: str,
    ) -> None:
        prepared = self.out_dir / f"{voice_id}.ref.wav"
        t0 = time.perf_counter()
        try:
            if not source.is_file():
                raise FileNotFoundError(str(source))
            duration, sr = prepare_reference_wav(source, prepared, max_seconds=self.max_seconds)
            speech_sec = self.validator.speech_seconds(prepared)
            quality = "ok"
            warning = None
            if speech_sec < 0:
                quality = "unverified"
                warning = "Voice was converted, but speech validation could not run."
            elif speech_sec < 0.4:
                quality = "no_speech_detected"
                warning = (
                    "No speech was detected in this reference file: it looks like noise or music, "
                    "not a voice recording. VoXtream will still run, but the cloned timbre may be odd. "
                    "Replace hikasha-voice.wav with a clean 3-15 second recording of the target voice "
                    "and call POST /api/voices/reload (or restart the backend)."
                )
            info = VoiceInfo(
                id=voice_id,
                name=name,
                description=description,
                original_path=str(source),
                prepared_path=str(prepared),
                duration_sec=round(duration, 3),
                sample_rate=sr,
                speech_sec=round(max(0.0, speech_sec), 3),
                quality=quality,
                warning=warning,
                source=source_kind,
            )
            log.info(
                "voice %s prepared in %.2fs: %.2fs audio, speech=%.2fs, quality=%s",
                voice_id,
                time.perf_counter() - t0,
                duration,
                speech_sec,
                quality,
            )
            if warning:
                log.warning("voice %s: %s", voice_id, warning)
        except Exception as exc:
            log.error("failed to prepare voice %s from %s: %s", voice_id, source, exc)
            info = VoiceInfo(
                id=voice_id,
                name=name,
                description=description,
                original_path=str(source),
                prepared_path=str(prepared),
                duration_sec=0.0,
                sample_rate=0,
                speech_sec=0.0,
                quality="error",
                warning=f"Could not prepare reference audio: {exc}",
                source=source_kind,
            )
        self.voices[voice_id] = info

    def prepare_all(self) -> None:
        self.voices = {}
        if self.voice_source_path is not None:
            self._register(
                "hikasha",
                "Hikasha (your reference file)",
                "Voice cloned from hikasha-voice/hikasha-voice.wav",
                self.voice_source_path,
                "user",
            )
        self._register(
            "builtin_female",
            "Built-in female voice",
            "VoXtream3 example English female prompt (fallback/demo voice)",
            self.builtin_assets_dir / "english_female.flac",
            "builtin",
        )
        self._register(
            "builtin_male",
            "Built-in male voice",
            "VoXtream3 example English male prompt (fallback/demo voice)",
            self.builtin_assets_dir / "english_male.flac",
            "builtin",
        )

        wanted = self.default_voice_id
        if wanted not in self.voices or self.voices[wanted].quality == "error":
            if "hikasha" in self.voices and self.voices["hikasha"].quality != "error":
                self.default_voice_id = "hikasha"
            else:
                self.default_voice_id = "builtin_female"
            log.warning("default voice %r unavailable; using %r instead", wanted, self.default_voice_id)

    def get(self, voice_id: str) -> VoiceInfo:
        if voice_id not in self.voices:
            raise KeyError(f"unknown voice id {voice_id!r}")
        info = self.voices[voice_id]
        if info.quality == "error":
            raise RuntimeError(f"voice {voice_id!r} could not be prepared: {info.warning}")
        return info

    def default_id(self) -> str:
        return self.default_voice_id

    def list_voices(self) -> List[dict]:
        return [v.to_dict() for v in self.voices.values()]
