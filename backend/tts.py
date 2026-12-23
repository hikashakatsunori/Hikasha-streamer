"""VoXtream3 streaming TTS with zero-shot voice cloning (herimor/voxtream3)."""

from __future__ import annotations

import gc
import io
import itertools
import json
import logging
import re
import threading
import time
import warnings
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from . import gpu_memory
from .config import Settings
from .speech_style import normalize_speech_tag
from .voice import VoiceManager

log = logging.getLogger("hikasha.tts")


class TTSError(RuntimeError):
    pass


@dataclass
class TTSResult:
    frames: int
    samples: int
    sample_rate: int
    audio_ms: float
    first_frame_ms: Optional[float]
    total_ms: float
    cancelled: bool
    voice_id: str
    guard: Optional[str] = None


_UNICODE_TTS_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
        "\u2013": ", ", "\u2014": ", ", "\u2212": "-", "\u2026": "...",
        "\u00a0": " ",
    }
)
_ALLOWED_TTS_CHARS_RE = re.compile(r"[^A-Za-z0-9 .,!?;:'\"()\-\n]")
_TTS_EMOTICON_RE = re.compile(
    r"(?<![A-Za-z0-9])(?::|;|=|8|x)[-_']?[)(\]\[dDpP3oO/\\|]+[cC]?(?![A-Za-z0-9])"
    r"|[A-Za-z](?::|;|=)[)(\]\[dDpP3]+[cC]?(?![A-Za-z0-9])|<3"
)
_TTS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Text-speak -> speakable English for TTS only (the displayed reply keeps the
# authentic lowercase/emoji style; sanitize_tts_text runs on the way to speech).
_TTS_SPEECH_FIXES = [
    (re.compile(r"\blmao+\b|\blmfao+\b|\blol+\b|\brofl\b", re.IGNORECASE), "haha"),
    (re.compile(r"\bomfg\b|\bomg\b", re.IGNORECASE), "oh my god"),
    (re.compile(r"\bwtf\b|\bwth\b", re.IGNORECASE), "what the heck"),
    (re.compile(r"\bwdym\b", re.IGNORECASE), "what do you mean"),
    (re.compile(r"\bwyd\b", re.IGNORECASE), "what are you doing"),
    (re.compile(r"\bhbu+\b", re.IGNORECASE), "how about you"),
    (re.compile(r"\bwbu\b", re.IGNORECASE), "what about you"),
    (re.compile(r"\bidk\b", re.IGNORECASE), "I don't know"),
    (re.compile(r"\btbh\b", re.IGNORECASE), "to be honest"),
    (re.compile(r"\bngl\b", re.IGNORECASE), "honestly"),
    (re.compile(r"\bistg\b", re.IGNORECASE), "I swear"),
    (re.compile(r"\bfrfr\b|\bfr\b", re.IGNORECASE), "for real"),
    (re.compile(r"\bimo\b|\bimho\b", re.IGNORECASE), "I think"),
    (re.compile(r"\brn\b", re.IGNORECASE), "right now"),
    (re.compile(r"\bpls\b|\bplz\b", re.IGNORECASE), "please"),
    (re.compile(r"\bthx\b|\bty\b", re.IGNORECASE), "thanks"),
    (re.compile(r"\bbruh\b", re.IGNORECASE), "bro"),
    (re.compile(r"\b(?:cuz|coz|bc)\b", re.IGNORECASE), "because"),
    (re.compile(r"\btho\b", re.IGNORECASE), "though"),
    (re.compile(r"\bu\b", re.IGNORECASE), "you"),
    (re.compile(r"\bur\b", re.IGNORECASE), "your"),
    (re.compile(r"\byall\b", re.IGNORECASE), "you all"),
    (re.compile(r"\bim\b", re.IGNORECASE), "I'm"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "don't"),
    (re.compile(r"\bdoesnt\b", re.IGNORECASE), "doesn't"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "didn't"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can't"),
    (re.compile(r"\bwont\b", re.IGNORECASE), "won't"),
    (re.compile(r"\bisnt\b", re.IGNORECASE), "isn't"),
    (re.compile(r"\barent\b", re.IGNORECASE), "aren't"),
    (re.compile(r"\bdunno\b", re.IGNORECASE), "don't know"),
    (re.compile(r"\bgonna\b", re.IGNORECASE), "going to"),
    (re.compile(r"\bwanna\b", re.IGNORECASE), "want to"),
    (re.compile(r"\bgotta\b", re.IGNORECASE), "got to"),
    (re.compile(r"\b(?:aight|ight|aite)\b", re.IGNORECASE), "alright"),
    (re.compile(r"\bkinda\b", re.IGNORECASE), "kind of"),
    (re.compile(r"\bsorta\b", re.IGNORECASE), "sort of"),
]


def _de_elongate_for_speech(match: "re.Match[str]") -> str:
    run = match.group(0)
    return run[0] * (1 if len(run) == 3 else 2)


def sanitize_tts_text(text: str) -> str:
    """Normalize arbitrary reply text into speakable ASCII for VoXtream3.

    Cleanup already produces spoken English, but streamed fragments can still
    contain stray quotes, apostrophes, separators, symbols or emoticons that
    make the phonemizer stumble.  Keep letters/digits and basic punctuation;
    never leave punctuation-only fragments.
    """
    s = (text or "").translate(_UNICODE_TTS_MAP)
    s = _TTS_EMOTICON_RE.sub(" ", s)
    for pat, repl in _TTS_SPEECH_FIXES:
        s = pat.sub(repl, s)
    # Expressive elongation -> speakable word ("whattt" -> what, "goooood" -> good).
    s = re.sub(r"([A-Za-z])\1{2,}", _de_elongate_for_speech, s)
    s = s.replace("&", " and ").replace("%", " percent ").replace("+", " plus ")
    s = _ALLOWED_TTS_CHARS_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.count("(") != s.count(")"):
        s = s.replace("(", " ").replace(")", " ")
    # Drop trailing apostrophes glued to a word ("I'." -> "I.").
    s = re.sub(r"(?<=[A-Za-z])'(?=\s|[.,!?;:]|$)", "", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"([!?])\1+", r"\1", s)
    s = re.sub(r"\.{4,}", "...", s)
    s = re.sub(r"^[\s,;:.!?\-]+", "", s).strip()
    if not re.search(r"[A-Za-z0-9]", s):
        return ""
    # A punctuation-only tail with no word is not speakable.
    if len(re.findall(r"[A-Za-z0-9]", s)) < 1:
        return ""
    return s


def split_tts_text(text: str, max_chars: int = 320) -> list[str]:
    """Split a reply/paragraph into speakable chunks up to ``max_chars``.

    Consecutive sentences are kept together inside one chunk whenever they fit,
    so VoXtream3 generates smooth multi-sentence prosody instead of resetting
    intonation at every sentence boundary.  Only chunks longer than the limit
    are split at clause/word boundaries; empty/unspeakable pieces are dropped.
    """
    raw = (text or "").strip()
    if not raw:
        return []
    limit = max(40, int(max_chars))
    sentences = [p.strip() for p in _TTS_SENTENCE_SPLIT_RE.split(raw) if p.strip()]
    if not sentences:
        sentences = [raw]
    out: list[str] = []

    def append_long(clean: str) -> None:
        # Split a long single sentence at clause punctuation, then whitespace.
        parts = re.split(r"(?<=[,;:])\s+", clean)
        buf = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if not buf:
                buf = part
            elif len(buf) + 1 + len(part) <= limit:
                buf = f"{buf} {part}"
            else:
                words = buf.split()
                cur = ""
                for w in words:
                    if cur and len(cur) + 1 + len(w) > limit:
                        out.append(cur)
                        cur = w
                    else:
                        cur = f"{cur} {w}".strip()
                if cur:
                    out.append(cur)
                buf = part
        if buf:
            words = buf.split()
            cur = ""
            for w in words:
                if len(w) > limit:
                    if cur:
                        out.append(cur)
                        cur = ""
                    for i in range(0, len(w), limit):
                        out.append(w[i : i + limit])
                    continue
                if cur and len(cur) + 1 + len(w) > limit:
                    out.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                out.append(cur)

    # Group consecutive sanitized sentences up to ``limit`` characters.
    group = ""
    for sent in sentences:
        clean = sanitize_tts_text(sent)
        if not clean:
            continue
        if len(clean) > limit:
            if group:
                out.append(group)
                group = ""
            append_long(clean)
            continue
        if not group:
            group = clean
        elif len(group) + 1 + len(clean) <= limit:
            group = f"{group} {clean}"
        else:
            out.append(group)
            group = clean
    if group:
        out.append(group)
    return [x for x in (sanitize_tts_text(x) for x in out) if x]


class _SilenceSmoother:
    """Streaming pause compressor for VoXtream3 80 ms PCM frames.

    VoXtream sometimes parks on a silence frame for 1-3 seconds mid-reply.
    This keeps natural pauses up to ``max_pause_ms`` and trims dead air,
    leading silence beyond ``lead_ms`` and trailing silence beyond ``tail_ms``
    without altering voiced audio or delaying the first spoken frame.
    """

    def __init__(
        self,
        frame_ms: float = 80.0,
        silence_rms: float = 0.006,
        max_pause_ms: float = 480.0,
        lead_ms: float = 80.0,
        tail_ms: float = 160.0,
        fade_ms: float = 4.0,
        sample_rate: int = 24000,
    ) -> None:
        frame_ms = max(1.0, float(frame_ms))
        self.max_pause_frames = max(0, int(round(max(0.0, float(max_pause_ms)) / frame_ms)))
        self.lead_frames = max(0, int(round(max(0.0, float(lead_ms)) / frame_ms)))
        self.tail_frames = max(0, int(round(max(0.0, float(tail_ms)) / frame_ms)))
        self.silence_rms = max(0.0, float(silence_rms))
        self.fade_n = max(0, int(int(sample_rate) * max(0.0, float(fade_ms)) / 1000.0))
        self._pending: list[np.ndarray] = []
        self.started = False

    def _is_silent(self, arr: np.ndarray) -> bool:
        if arr.size == 0:
            return True
        return float(np.sqrt(np.mean(arr * arr))) < self.silence_rms

    def _fade(self, arr: np.ndarray, fade_in: bool) -> np.ndarray:
        if self.fade_n <= 0 or arr.size == 0:
            return arr
        n = min(self.fade_n, int(arr.size))
        out = arr.copy()
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        if fade_in:
            out[:n] *= ramp
        else:
            out[-n:] *= ramp[::-1]
        return out

    def feed(self, arr: np.ndarray) -> list[np.ndarray]:
        if self._is_silent(arr):
            self._pending.append(arr)
            return []
        out: list[np.ndarray] = []
        if not self.started:
            if self.lead_frames and self._pending:
                out.extend(self._pending[-self.lead_frames :])
            self._pending.clear()
            self.started = True
            out.append(self._fade(arr, fade_in=True))
            return out
        if self._pending:
            kept = self._pending[: self.max_pause_frames] if self.max_pause_frames else []
            dropped = len(self._pending) > len(kept)
            if kept:
                if dropped:
                    kept = kept[:-1] + [self._fade(kept[-1], fade_in=False)]
                out.extend(kept)
            self._pending.clear()
            out.append(self._fade(arr, fade_in=True))
            return out
        out.append(arr)
        return out

    def finish(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        if not self.started:
            self._pending.clear()
            return out
        if self._pending:
            kept = self._pending[: self.tail_frames] if self.tail_frames else []
            if kept:
                kept = kept[:-1] + [self._fade(kept[-1], fade_in=False)]
                out.extend(kept)
            self._pending.clear()
        return out


def _patch_voxtream_runtime() -> None:
    """Windows-friendly patches for VoXtream's espeak lookup and torch.hub."""
    import torch

    # torch.hub.load validates GitHub repos through the GitHub API, which is
    # rate-limited quickly on shared IPs.  The repository and weights are
    # already cached, so skip validation for RedimNet2.
    if not getattr(torch.hub.load, "_hikasha_patched", False):
        original_load = torch.hub.load

        def _hub_load(repo_or_dir, *args, **kwargs):
            if isinstance(repo_or_dir, str) and "redimnet2" in repo_or_dir:
                kwargs.setdefault("skip_validation", True)
            return original_load(repo_or_dir, *args, **kwargs)

        _hub_load._hikasha_patched = True  # type: ignore[attr-defined]
        torch.hub.load = _hub_load  # type: ignore[assignment]

    # VoXtream's ESpeak class insists on an espeak-ng CLI being on PATH even
    # when it phonemizes through the bundled shared library.  We use the
    # espeakng-loader DLL + data directory that env_setup points at.
    from voxtream.utils.text import phonemizer as vp

    vp.ESpeak._ESPEAK_LIB = "espeak-ng"
    vp.ESpeak._ESPEAK_VER = getattr(vp.ESpeak, "_ESPEAK_VER", None) or "1.52"
    vp.ESpeak.is_available = classmethod(lambda cls: True)


class TTSService:
    def __init__(self, settings: Settings, voice_manager: VoiceManager) -> None:
        self.settings = settings
        self.voice_manager = voice_manager
        self.gain = float(settings.tts_gain)
        self.temperature = float(settings.tts_temperature)
        self.topk = int(settings.tts_topk)
        self.top_p = float(settings.tts_top_p)
        self.cfg_gamma = float(settings.tts_cfg_gamma)
        self.speaking_rate = float(settings.tts_speaking_rate)
        self._gen = None
        self._config = None
        self._spk_rate_config = None
        self._lock = threading.Lock()
        self._encodings: Dict[str, Tuple[object, object, Path]] = {}
        self._loaded = False
        self.sample_rate = 24000
        self.load_seconds: Optional[float] = None
        self.warmup_seconds: Optional[float] = None
        self.last_result: Optional[dict] = None
        self.default_voice_id: str = voice_manager.default_id()
        # VoXtream weights are loaded in bfloat16 and then quantized to 8-bit
        # weight-only by default (TorchAO) to keep VRAM under control.
        self.dtype_name: str = "bfloat16"
        self.precision_label: str = "16-bit"
        self.quantized: bool = False
        self.quantization: str = "none"
        self.quantized_modules: int = 0
        self.weights_bits: int = 16
        self.main_weight_dtypes: dict = {}
        self.requested_quant: str = (getattr(settings, "tts_quant", "int8") or "none").strip().lower()
        self.load_error: Optional[str] = None

    @property
    def loaded(self) -> bool:
        return self._loaded

    # ----------------------------------------------------------- quantization
    _QUANT_ALIASES = {
        "int8": "int8_weight_only",
        "int8_weight_only": "int8_weight_only",
        "8bit": "int8_weight_only",
        "b8": "int8_weight_only",
        "fp8": "float8_weight_only",
        "float8": "float8_weight_only",
        "float8_weight_only": "float8_weight_only",
        "none": "none",
        "off": "none",
        "bf16": "none",
        "b16": "none",
    }

    def _apply_weight_only_quant(self, roots, target: str) -> None:
        """Quantize nn.Linear weights in the TTS transformer + Mimi decoder."""
        from torchao.quantization import (
            float8_weight_only,
            int8_weight_only,
            quantize_,
        )

        cfg = int8_weight_only() if target == "int8_weight_only" else float8_weight_only()
        seen: set[int] = set()
        import torch.nn as nn

        def _quant_filter(module, fqn: str) -> bool:
            # quantize_ replaces the default linear-only filter when a custom
            # filter_fn is supplied, so keep the nn.Linear check explicitly.
            if not isinstance(module, nn.Linear):
                return False
            # MoG sampling reads `proj_mus.weight` raw and reshapes it; an
            # AffineQuantizedTensor only supports same-shape/-1 view, so keep
            # that one small head in bf16.
            return not (fqn == "proj_mus" or fqn.endswith(".proj_mus"))

        for root in roots:
            if root is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                quantize_(root, cfg, filter_fn=_quant_filter, set_inductor_config=False)
            for p in root.parameters():
                if type(p).__name__ == "AffineQuantizedTensor":
                    seen.add(id(p))
        count = len(seen)
        if count == 0:
            raise RuntimeError("TorchAO quantization did not replace any TTS linear weights")
        self.quantized_modules = count
        self.quantization = target
        self.quantized = True
        self.weights_bits = 8
        if target == "int8_weight_only":
            self.dtype_name = "int8 weight-only (8-bit weights, bf16 compute)"
            self.precision_label = "8-bit weight-only"
        else:
            self.dtype_name = "float8_e4m3fn weight-only (8-bit weights, bf16 compute)"
            self.precision_label = "8-bit weight-only"

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        if self._loaded:
            return
        t0 = time.perf_counter()
        self.load_error = None
        import torch
        from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig
        from voxtream.resources import find_file

        _patch_voxtream_runtime()

        device = str(self.settings.tts_device).lower()
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "VoXtream3 GPU inference requires CUDA, but torch.cuda.is_available() is False. "
                "Install a CUDA PyTorch build or run on a CUDA machine."
            )

        cfg_path = find_file("configs/generator.json")
        cfg_dict = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        cfg_dict["model_repo"] = str(self.settings.voxtream_model_dir)
        cfg_dict["cache_prompt"] = False  # encodings are cached in memory
        cfg_dict["phonemizer"] = "espeak-lib"
        cfg_dict["start_retry_attempts"] = int(self.settings.tts_start_retry_attempts)
        cfg_dict["enhance_prompt"] = False
        # Neutral, stable delivery: lower sampling temperature/top-k prevents
        # random pacing wobble and long pauses (weights are quantized to 8-bit
        # below when TTS_QUANT=int8).
        cfg_dict["temperature"] = max(0.05, min(1.5, float(self.settings.tts_temperature)))
        cfg_dict["topk"] = max(1, int(self.settings.tts_topk))
        cfg_dict["top_p"] = max(0.05, min(1.0, float(self.settings.tts_top_p)))
        cfg_dict["cfg_gamma"] = max(1.0, float(self.settings.tts_cfg_gamma))
        config = SpeechGeneratorConfig(**cfg_dict)
        self.temperature = float(config.temperature)
        self.topk = int(config.topk)
        self.top_p = float(config.top_p)
        self.cfg_gamma = float(config.cfg_gamma)
        spk_rate_config = json.loads(Path(find_file("configs/speaking_rate.json")).read_text(encoding="utf-8"))

        log.info("loading VoXtream3 from %s on %s", self.settings.voxtream_model_dir, device)
        generator = SpeechGenerator(config, spk_rate_config)
        self.quantized = False
        self.quantization = "none"
        self.quantized_modules = 0
        self.weights_bits = 16
        self.dtype_name = "bfloat16" if device == "cuda" else "float32"
        self.precision_label = "16-bit" if device == "cuda" else "32-bit"
        target = self._QUANT_ALIASES.get(self.requested_quant)
        if target is None:
            log.warning(
                "unknown TTS_QUANT=%r (expected int8, fp8 or none); using bf16",
                self.requested_quant,
            )
            target = "none"
        if device == "cuda" and target in ("int8_weight_only", "float8_weight_only"):
            t_q = time.perf_counter()
            try:
                self._apply_weight_only_quant([generator.model, generator.mimi], target)
                log.info(
                    "VoXtream3 quantized with TorchAO %s: %d linear weights -> 8-bit (%.2fs)",
                    target,
                    self.quantized_modules,
                    time.perf_counter() - t_q,
                )
            except Exception as exc:  # pragma: no cover
                self.load_error = f"8-bit quantization failed: {exc!r}"
                log.exception("VoXtream3 %s quantization failed; falling back to bf16", target)
                self.quantized = False
                self.quantization = "none"
                self.quantized_modules = 0
                self.weights_bits = 16
                self.dtype_name = "bfloat16"
                self.precision_label = "16-bit (quantization failed; fallback)"
        self._gen = generator
        self._config = config
        self._spk_rate_config = spk_rate_config
        self.sample_rate = int(config.mimi_sr)
        # Record actual dtype of the loaded VoXtream3 weights (default 8-bit
        # weight-only; bf16 when TTS_QUANT=none).
        from collections import Counter

        counts = Counter(str(p.dtype).replace("torch.", "") for p in generator.model.parameters())
        if self.quantized:
            # Quantized linear params are int8 storage; codebooks/embeddings stay bf16.
            counts["int8"] = int(self.quantized_modules)
        self.main_weight_dtypes = dict(counts)
        if counts and not self.quantized:
            self.dtype_name = counts.most_common(1)[0][0]
            self.precision_label = (
                "16-bit" if any(k in self.dtype_name for k in ("float16", "bfloat16", "half")) else self.dtype_name
            )
        self.load_seconds = time.perf_counter() - t0
        self._loaded = True
        log.info(
            "VoXtream3 loaded in %.2fs (sr=%d, model repo=%s, languages=%d, dtype=%s, weights=%s, quantized_layers=%d)",
            self.load_seconds,
            self.sample_rate,
            config.model_repo,
            len(getattr(generator, "languages", []) or []),
            self.dtype_name,
            self.main_weight_dtypes,
            int(self.quantized_modules),
        )

        # Encode every available reference voice once at startup (plus run one
        # throw-away generation) so connecting sessions, switching voices, or
        # the first user turn never triggers lazy model/voice work.
        for vid, info in self.voice_manager.voices.items():
            if info.quality == "error":
                continue
            try:
                self._ensure_voice(vid)
            except Exception as exc:  # pragma: no cover
                log.warning("could not pre-encode voice %s at startup: %s", vid, exc)
        if self.default_voice_id not in self._encodings:
            self.default_voice_id = self.voice_manager.default_id()
        if self.settings.tts_warmup:
            try:
                t1 = time.perf_counter()
                encoding, path = self._encodings[self.default_voice_id]
                frames = 0
                stream = generator.generate_stream(
                    prompt_audio_path=path,
                    text="Hey, I'm here. What's up?",
                    language=self.settings.tts_language,
                    prompt_encoding=encoding,
                )
                try:
                    for _ in stream:
                        frames += 1
                finally:
                    stream.close()
                self.warmup_seconds = time.perf_counter() - t1
                log.info("VoXtream3 warmup done in %.2fs (%d frames)", self.warmup_seconds, frames)
            except Exception:  # pragma: no cover
                log.exception("VoXtream3 warmup failed (continuing)")

        # Voice prompt encoding is done for every voice at startup (and again
        # only when a voice is reloaded). The Mimi prompt encoder + RedimNet
        # speaker encoder are unused during inference (we pass cached
        # prompt_encoding), so keep them in CPU RAM to free GPU VRAM for the
        # 6 GB laptop GPU, and release unused allocator cache blocks.
        self._offload_prompt_encoders()
        log.info(
            "VoXtream3 sampling: temperature=%.2f topk=%d top_p=%.2f cfg_gamma=%.2f speaking_rate=%.2f gain=%.2f max_chars=%d max_pause_ms=%.0f",
            config.temperature,
            config.topk,
            config.top_p,
            config.cfg_gamma,
            self.speaking_rate,
            self.gain,
            int(self.settings.tts_max_chars),
            float(self.settings.tts_max_pause_ms),
        )

    @staticmethod
    def _extract_generator(generator) -> None:
        """Explicitly dismantle voxtream's SpeechGenerator before dropping it.

        VoXtream attaches CUDAGraphed wrappers to model modules
        (``model._temp_former = CUDAGraphed(model._temp_former)``), which form
        reference cycles holding the bf16 weights and CUDA graph pools. A bare
        ``self._gen = None`` can leave ~1.4 GB allocated on the GPU (the
        Python frame/cycle survives collection in practice on 3.12), making an
        unload+load cycle duplicate TTS VRAM and starve the 6 GB card. Reset
        graph wrappers and clear the heavy attributes explicitly first.
        """
        if generator is None:
            return
        holders = [
            getattr(generator, "model", None),
            getattr(generator, "_mimi_decoder", None),
            getattr(getattr(generator, "model", None), "phone_sink_attention", None),
        ]
        for holder in holders:
            if holder is None:
                continue
            try:
                items = list(vars(holder).items())
            except Exception:
                items = []
            for _name, value in items:
                if value is None:
                    continue
                if hasattr(value, "reset") and hasattr(value, "_graph"):
                    try:
                        value.reset()
                    except Exception:
                        pass
                    if hasattr(value, "func"):
                        try:
                            value.func = None
                        except Exception:
                            pass
                elif hasattr(value, "reset") and hasattr(value, "func"):
                    try:
                        value.reset()
                    except Exception:
                        pass
                    try:
                        value.func = None
                    except Exception:
                        pass
        for attr in (
            "_mimi_stream_ctx",
            "_mimi_decoder",
            "model",
            "mimi",
            "ctx",
            "_autocast_ctx",
            "frontend",
            "spk_rate_config",
            "gguf",
        ):
            try:
                setattr(generator, attr, None)
            except Exception:
                pass

    def unload(self) -> None:
        """Release VoXtream3 weights/voices from GPU and CPU RAM (reloadable)."""
        with self._lock:
            if not self._loaded and self._gen is None:
                self._encodings.clear()
                return
            generator = self._gen
            self._gen = None
            self._config = None
            self._spk_rate_config = None
            self._encodings.clear()
            self._loaded = False
            self.last_result = None
            self._extract_generator(generator)
            generator = None
        gc.collect()
        try:
            gpu_memory.maybe_trim("tts_unload", force=True)
        except Exception:
            pass
        log.info("VoXtream3 unloaded from GPU/CPU memory; load models again to re-enable voice")

    # ------------------------------------------------------- GPU memory utils
    def _prompt_encoder_modules(self):
        ctx = getattr(self._gen, "ctx", None)
        mods = []
        for name in ("mimi_prompt", "spk_enc"):
            mod = getattr(ctx, name, None)
            if mod is not None and hasattr(mod, "to"):
                mods.append(mod)
        return mods

    def _set_prompt_encoders_device(self, device: str) -> None:
        for mod in self._prompt_encoder_modules():
            try:
                mod.to(device)
            except Exception as exc:  # pragma: no cover
                log.warning("could not move prompt encoder to %s: %s", device, exc)

    def _offload_prompt_encoders(self) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                return
            self._set_prompt_encoders_device("cpu")
            torch.cuda.empty_cache()
            log.info(
                "prompt encoders offloaded to CPU; CUDA allocated=%.0f MB reserved=%.0f MB",
                torch.cuda.memory_allocated() / (1024 * 1024),
                torch.cuda.memory_reserved() / (1024 * 1024),
            )
        except Exception as exc:  # pragma: no cover
            log.warning("prompt encoder VRAM offload skipped: %s", exc)

    def _prompt_encoders_on_cuda(self) -> bool:
        for mod in self._prompt_encoder_modules():
            try:
                p = next(mod.parameters())
                return bool(p.is_cuda)
            except StopIteration:
                continue
            except Exception:
                continue
        return False

    # ----------------------------------------------------------------- voices
    def _ensure_voice(self, voice_id: str) -> None:
        if voice_id in self._encodings:
            return
        import torch

        info = self.voice_manager.get(voice_id)
        path = Path(info.prepared_path)
        t0 = time.perf_counter()
        # Prompt encoders live on CPU between startup/reloads to save VRAM;
        # bring them to CUDA briefly only when a new prompt audio is encoded.
        moved_for_encode = False
        try:
            if torch.cuda.is_available() and self._prompt_encoder_modules() and not self._prompt_encoders_on_cuda():
                self._set_prompt_encoders_device("cuda")
                moved_for_encode = True
            with torch.inference_mode():
                encoding = self._gen.encode_prompt(path)
        finally:
            if moved_for_encode:
                self._set_prompt_encoders_device("cpu")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        self._encodings[voice_id] = (encoding, path)
        log.info("encoded reference voice %s in %.2fs", voice_id, time.perf_counter() - t0)

    def reload_voices(self) -> None:
        """Re-read reference files (call after replacing hikasha-voice.wav)."""
        with self._lock:
            self.voice_manager.prepare_all()
            self._encodings.clear()
            self.default_voice_id = self.voice_manager.default_id()
            if self._loaded:
                for vid, info in self.voice_manager.voices.items():
                    if info.quality == "error":
                        continue
                    try:
                        self._ensure_voice(vid)
                    except Exception as exc:  # pragma: no cover
                        log.warning("could not re-encode voice %s: %s", vid, exc)
                self._offload_prompt_encoders()

    # ------------------------------------------------------------- synthesis
    def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
        language: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        on_frame: Optional[Callable[[bytes], None]] = None,
        speech_tag: Optional[str] = None,
    ) -> TTSResult:
        """Synthesize ``text`` and stream int16 mono PCM frames via ``on_frame``.

        Frames are 80 ms (1920 samples at 24 kHz) little-endian int16 bytes.
        Delivery always uses the neutral tuned sampling/rate/gain settings
        (``speech_tag`` is legacy metadata only and never modulates audio).
        Runaway/stalled draws are bounded by a per-chunk audio budget, a wall
        clock budget and consecutive-silence cut-offs so synthesis always
        returns promptly and the caller can emit ``tts_end``.
        """
        if not self._loaded or self._gen is None:
            raise TTSError("VoXtream3 is not loaded yet")
        text = sanitize_tts_text(text)
        if not text:
            raise TTSError("cannot synthesize empty text")
        voice_id = voice_id or self.default_voice_id
        language = language or self.settings.tts_language

        try:
            gpu_memory.maybe_trim("pre_tts")
        except Exception:
            pass
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return TTSResult(0, 0, self.sample_rate, 0.0, None, 0.0, True, voice_id)
            self._ensure_voice(voice_id)
            encoding, prompt_path = self._encodings[voice_id]

            # Optional emotion label (metadata only): TTS always uses the tuned
            # neutral base controls. Tag-driven modulation was removed after it
            # caused unstable/degraded or truncated audio.
            tag_label = normalize_speech_tag(speech_tag or "neutral") or "neutral"
            rate_used = min(6.0, max(3.0, float(self.speaking_rate)))
            temp_used = min(1.2, max(0.2, float(self.temperature)))
            gain_used = max(0.5, min(1.15, float(self.gain)))
            pause_cap_ms = float(getattr(self.settings, "tts_max_pause_ms", 480.0))
            frame_ms = 80.0
            try:
                if self._config is not None:
                    frame_ms = float(self._config.mimi_frame_ms) or 80.0
            except Exception:
                frame_ms = 80.0
            frame_ms = max(1.0, frame_ms)
            silence_rms = float(getattr(self.settings, "tts_silence_rms", 0.006))

            # Deterministic per-chunk reliability budgets.  Normal synthesis is
            # far below these; a stalled/runaway draw is cut cleanly so it can
            # never hold the turn (and tts_end) hostage.
            rate_scale = 5.0 / rate_used
            audio_budget_ms = int(
                min(
                    max(4000, int(getattr(self.settings, "tts_max_audio_ms", 60000))),
                    max(8000.0, 5000.0 + len(text) * 150.0 * rate_scale),
                )
            )
            wall_budget_s = float(
                min(
                    max(8.0, float(getattr(self.settings, "tts_max_wall_seconds", 90.0))),
                    max(12.0, 8.0 + len(text) * 0.45 * rate_scale),
                )
            )
            max_frames = max(1, int(audio_budget_ms / frame_ms))
            open_silence_cap = max(
                1, int(float(getattr(self.settings, "tts_open_silence_seconds", 2.0)) * 1000.0 / frame_ms)
            )
            mid_silence_cap = max(
                open_silence_cap,
                int(float(getattr(self.settings, "tts_mid_silence_seconds", 7.0)) * 1000.0 / frame_ms),
            )

            gen_cfg = getattr(self._gen, "config", None) or self._config
            prev_temp = getattr(gen_cfg, "temperature", None) if gen_cfg is not None else None
            prev_max_audio = getattr(gen_cfg, "max_audio_length_ms", None) if gen_cfg is not None else None
            if gen_cfg is not None:
                try:
                    gen_cfg.temperature = temp_used
                    gen_cfg.max_audio_length_ms = audio_budget_ms
                except Exception:
                    pass

            t0 = time.perf_counter()
            frames = 0
            samples = 0
            first_ms: Optional[float] = None
            cancelled = False
            guard_reason: Optional[str] = None
            raw_frames = 0
            voiced_frames = 0
            silent_streak = 0
            stream = None
            smoother = _SilenceSmoother(
                frame_ms=frame_ms,
                silence_rms=silence_rms,
                max_pause_ms=pause_cap_ms,
                lead_ms=float(getattr(self.settings, "tts_lead_silence_ms", 80.0)),
                tail_ms=float(getattr(self.settings, "tts_tail_silence_ms", 160.0)),
                fade_ms=float(getattr(self.settings, "tts_fade_ms", 4.0)),
                sample_rate=self.sample_rate,
            )
            speak_iter = None
            if rate_used >= 2.0:
                speak_iter = itertools.repeat(float(rate_used))

            def emit(arr: np.ndarray) -> None:
                nonlocal frames, samples, first_ms
                if arr.size == 0:
                    return
                if first_ms is None:
                    first_ms = (time.perf_counter() - t0) * 1000.0
                if gain_used != 1.0:
                    arr = arr * gain_used
                # Soft limiter: preserve normal level but avoid the hard-clip
                # crackle/distortion if a loud draw exceeds full scale.
                arr = np.clip(arr, -4.0, 4.0)
                over = np.abs(arr) > 0.95
                if over.any():
                    arr = arr.copy()
                    mag = np.abs(arr[over])
                    arr[over] = np.sign(arr[over]) * (0.95 + 0.05 * np.tanh((mag - 0.95) / 0.05))
                pcm = np.round(arr * 32767.0).astype("<i2", copy=False)
                frames += 1
                samples += int(pcm.size)
                if on_frame is not None:
                    on_frame(pcm.tobytes())

            try:
                stream = self._gen.generate_stream(
                    prompt_audio_path=prompt_path,
                    text=text,
                    language=language,
                    prompt_encoding=encoding,
                    speaking_rate=speak_iter,
                )
                for item in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    if time.perf_counter() - t0 > wall_budget_s:
                        guard_reason = "wall_timeout"
                        break
                    if raw_frames >= max_frames:
                        guard_reason = "frame_cap"
                        break
                    frame = item[0] if isinstance(item, (tuple, list)) else item
                    arr = np.asarray(frame, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    raw_frames += 1
                    is_silent = float(np.sqrt(np.mean(arr * arr))) < silence_rms
                    if is_silent:
                        silent_streak += 1
                        if voiced_frames == 0 and silent_streak > open_silence_cap:
                            guard_reason = "silent_open"
                            break
                        if voiced_frames > 0 and silent_streak > mid_silence_cap:
                            guard_reason = "silent_stall"
                            break
                    else:
                        voiced_frames += 1
                        silent_streak = 0
                    for out_arr in smoother.feed(arr):
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        emit(out_arr)
                    if cancelled:
                        break
                if not cancelled:
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                    else:
                        for out_arr in smoother.finish():
                            emit(out_arr)
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
            except Exception as exc:
                log.exception("VoXtream3 synthesis failed")
                raise TTSError(f"VoXtream3 synthesis failed: {exc}") from exc
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                if gen_cfg is not None and prev_temp is not None:
                    try:
                        gen_cfg.temperature = prev_temp
                    except Exception:
                        pass
                if gen_cfg is not None and prev_max_audio is not None:
                    try:
                        gen_cfg.max_audio_length_ms = prev_max_audio
                    except Exception:
                        pass
                # Drop the last yielded CUDA frame reference before trimming.
                stream = None
                item = None
                frame = None
                try:
                    gpu_memory.maybe_trim("tts_end")
                except Exception:
                    pass

            total_ms = (time.perf_counter() - t0) * 1000.0
            if guard_reason and not cancelled:
                log.warning(
                    "VoXtream3 guard stopped chunk early (%s: %.1fs wall, %d frames, %d voiced, %.1fs audio, %d chars)",
                    guard_reason,
                    total_ms / 1000.0,
                    frames,
                    voiced_frames,
                    samples / float(self.sample_rate),
                    len(text),
                )
            result = TTSResult(
                frames=frames,
                samples=samples,
                sample_rate=self.sample_rate,
                audio_ms=samples * 1000.0 / self.sample_rate,
                first_frame_ms=first_ms,
                total_ms=total_ms,
                cancelled=cancelled,
                voice_id=voice_id,
                guard=guard_reason,
            )
            self.last_result = {
                "frames": result.frames,
                "audio_ms": round(result.audio_ms, 1),
                "first_frame_ms": None if result.first_frame_ms is None else round(result.first_frame_ms, 1),
                "total_ms": round(result.total_ms, 1),
                "voice_id": voice_id,
                "cancelled": cancelled,
                "guard": guard_reason,
                "speech_tag": tag_label,
                "speaking_rate": round(rate_used, 2),
                "temperature": round(temp_used, 3),
                "gain": round(gain_used, 3),
                "max_pause_ms": pause_cap_ms,
            }
            # NOTE: excess allocator cache is not cleared on every sentence;
            # gpu_memory.maybe_trim("tts_end") above runs automatically only
            # when the cache gap/free-VRAM policy requires it.
            return result

    def synthesize_wav_bytes(
        self,
        text: str,
        voice_id: Optional[str] = None,
        language: Optional[str] = None,
        speech_tag: Optional[str] = None,
    ) -> bytes:
        chunks: list[bytes] = []
        result = self.synthesize(
            text, voice_id=voice_id, language=language, on_frame=chunks.append, speech_tag=speech_tag
        )
        if result.cancelled or not chunks:
            raise TTSError("synthesis produced no audio")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(b"".join(chunks))
        return buf.getvalue()

    def status_dict(self) -> dict:
        return {
            "loaded": self._loaded,
            "sample_rate": self.sample_rate,
            "voice_id": self.default_voice_id,
            "encoded_voices": sorted(self._encodings.keys()),
            "dtype": self.dtype_name,
            "precision": self.precision_label,
            "quantized": self.quantized,
            "quantization": self.quantization,
            "quantized_linear_layers": int(self.quantized_modules),
            "weight_bits": int(self.weights_bits),
            "main_weight_dtypes": self.main_weight_dtypes,
            "load_error": self.load_error,
            "load_seconds": self.load_seconds,
            "warmup_seconds": self.warmup_seconds,
            "gain": self.gain,
            "temperature": self.temperature,
            "topk": self.topk,
            "top_p": self.top_p,
            "cfg_gamma": self.cfg_gamma,
            "speaking_rate": self.speaking_rate,
            "max_pause_ms": float(getattr(self.settings, "tts_max_pause_ms", 480.0)),
            "tag_modulation": False,
            "last_synthesis": self.last_result,
        }
