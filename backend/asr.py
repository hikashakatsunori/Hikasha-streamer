"""Audio8-ASR-0.1B speech recognition wrapper (Edge0/Audio8-ASR-0.1B).

Precision policy (2026-12):
  * CUDA default  -> 8-bit weight-only quantization with TorchAO
        ASR_QUANT=int8 -> int8 weight-only (8-bit weights, bf16 activations/compute)
        ASR_QUANT=fp8  -> float8_e4m3fn weight-only (8-bit weights, bf16 compute)
    All 177 ``nn.Linear`` layers become 8-bit AffineQuantizedTensors; embeddings,
    convolutions, norms and the compute path stay bf16.  ASR was previously
    plain bf16; ASR_QUANT=none restores that if ever needed.
  * CPU           -> plain float32 (TorchAO weight-only 8-bit kernels are CUDA-only).
"""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import gpu_memory

log = logging.getLogger("hikasha.asr")

SAMPLE_RATE = 16000
TRANSCRIBE_PROMPT = "Please transcribe this audio."

_QUANT_ALIASES = {
    "int8": "int8_weight_only",
    "int8_weight_only": "int8_weight_only",
    "int8-wo": "int8_weight_only",
    "fp8": "float8_weight_only",
    "float8": "float8_weight_only",
    "float8_weight_only": "float8_weight_only",
    "fp8-wo": "float8_weight_only",
    "none": "none",
    "off": "none",
    "bf16": "none",
    "bfloat16": "none",
}

# Hallucinations tiny ASR models sometimes emit on silence / breath noise.
_JUNK_TRANSCRIPTS = {
    "",
    "…",
    "...",
    "。",
    "thanks for watching",
    "thanks for watching.",
    "thank you for watching",
    "thank you for watching.",
    "please subscribe",
    "please subscribe.",
}


@dataclass
class ASRResult:
    text: str
    elapsed_ms: float
    raw_text: str = ""
    empty: bool = False


def clean_transcript(text: str, min_chars: int = 2) -> str:
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip("\"“”")
    # Drop label prefixes occasionally produced by ASR models.
    text = re.sub(r"^(transcript|transcription|text)\s*:\s*", "", text, flags=re.I)
    stripped = text.strip(" .,!?;:…。，、!?")
    if len(stripped) < min_chars:
        return ""
    if text.strip().lower() in _JUNK_TRANSCRIPTS:
        return ""
    return text


class Audio8ASR:
    def __init__(
        self,
        model_dir: Path,
        device: str = "auto",
        quant: str = "int8",
        max_new_tokens: int = 128,
        audio_max_seconds: int = 30,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.requested_device = device
        self.requested_quant = (quant or "none").strip().lower()
        self.device = "cpu"
        self.dtype_name = "float32"
        self.quantization = "none"
        self.quantized_modules = 0
        self.weights_bits = 32
        self.max_new_tokens = int(max_new_tokens)
        self.audio_max_seconds = int(audio_max_seconds)
        self.processor = None
        self.model = None
        self._lock = threading.Lock()
        self._loaded = False
        self.load_seconds = 0.0
        self.warmup_seconds: Optional[float] = None
        self.load_error: Optional[str] = None

    # -------------------------------------------------------------- loading
    def _apply_weight_only_quant(self, model, target: str) -> None:
        """Quantize all nn.Linear weights to 8-bit with TorchAO (CUDA only)."""
        from torchao.quantization import (
            float8_weight_only,
            int8_weight_only,
            quantize_,
        )

        cfg = int8_weight_only() if target == "int8_weight_only" else float8_weight_only()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            quantize_(model, cfg, set_inductor_config=False)
        # Count linear weights replaced by AffineQuantizedTensor (8-bit storage).
        q_count = sum(
            1 for p in model.parameters() if type(p).__name__ == "AffineQuantizedTensor"
        )
        self.quantized_modules = q_count
        self.quantization = target
        if q_count == 0:
            raise RuntimeError("TorchAO quantization did not replace any linear weights")
        if target == "int8_weight_only":
            self.dtype_name = "int8 weight-only (8-bit weights, bf16 compute)"
            self.weights_bits = 8
        else:
            self.dtype_name = "float8_e4m3fn weight-only (8-bit weights, bf16 compute)"
            self.weights_bits = 8

    def load(self) -> None:
        if self._loaded:
            return
        self.load_error = None
        t_load = time.perf_counter()
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        device = self.requested_device
        cu = torch.cuda.is_available()
        if device in ("auto", "gpu"):
            device = "cuda" if cu else "cpu"
        if device == "cuda" and not cu:
            log.warning("ASR_DEVICE=cuda requested but CUDA is unavailable; using CPU")
            device = "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        log.info("loading Audio8-ASR from %s on %s (%s)", self.model_dir, device, dtype)
        processor = AutoProcessor.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            local_files_only=True,
            fix_mistral_regex=True,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                trust_remote_code=True,
                dtype=dtype,
                attn_implementation="eager",
                local_files_only=True,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir),
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="eager",
                local_files_only=True,
            )
        model = model.to(device).eval()
        # The custom audio encoder keeps its own attention code; the inner
        # Qwen2 decoder supports PyTorch SDPA.  Switching the decoder from
        # eager to SDPA after loading avoids ~20% per-token Python overhead
        # (TorchAO 8-bit dispatch is CPU-bound in eager) with identical text.
        try:
            if hasattr(model, "config") and hasattr(model.config, "_attn_implementation"):
                model.config._attn_implementation = "sdpa"
                inner = getattr(getattr(model, "language_model", None), "config", None)
                if inner is not None and inner is not model.config and hasattr(inner, "_attn_implementation"):
                    inner._attn_implementation = "sdpa"
        except Exception as exc:  # pragma: no cover
            log.debug("could not switch ASR decoder attention to sdpa: %r", exc)

        # Reset precision state before applying the requested policy.
        self.quantization = "none"
        self.quantized_modules = 0
        self.dtype_name = "bfloat16" if device == "cuda" else "float32"
        self.weights_bits = 16 if device == "cuda" else 32

        target = _QUANT_ALIASES.get(self.requested_quant)
        if target is None:
            log.warning(
                "unknown ASR_QUANT=%r (expected int8, fp8 or none); using bf16/fp32",
                self.requested_quant,
            )
            target = "none"

        if device == "cuda" and target in ("int8_weight_only", "float8_weight_only"):
            t_q = time.perf_counter()
            try:
                self._apply_weight_only_quant(model, target)
                log.info(
                    "Audio8-ASR quantized with TorchAO %s: %d linear weights -> 8-bit (%.2fs)",
                    target,
                    self.quantized_modules,
                    time.perf_counter() - t_q,
                )
            except Exception as exc:
                self.load_error = f"8-bit quantization failed: {exc!r}"
                log.exception("Audio8-ASR %s quantization failed; falling back to bf16", target)
                self.quantization = "none"
                self.quantized_modules = 0
                self.dtype_name = "bfloat16 (quantization failed; fallback)"
                self.weights_bits = 16
        elif device == "cpu" and target != "none":
            log.warning(
                "ASR_QUANT=%s requested on CPU; TorchAO weight-only 8-bit kernels are CUDA-only. "
                "Running float32 on CPU instead (set ASR_DEVICE=auto to use 8-bit on CUDA).",
                target,
            )

        self.processor = processor
        self.model = model
        self.device = device
        self._loaded = True
        self.load_seconds = time.perf_counter() - t_load
        log.info(
            "Audio8-ASR loaded in %.2fs (device=%s, precision=%s, quantized_layers=%d)",
            self.load_seconds,
            self.device,
            self.dtype_name,
            self.quantized_modules,
        )

        # Warm up kernels (also lets CUDA allocate its buffers up-front).
        try:
            t_w = time.perf_counter()
            self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.int16))
            self.warmup_seconds = time.perf_counter() - t_w
            log.info("Audio8-ASR warmup done in %.2fs", self.warmup_seconds)
        except Exception as exc:  # pragma: no cover
            log.warning("ASR warmup failed (continuing): %s", exc)
        # Loading in bf16 then quantizing + warmup leaves temporary blocks in
        # the CUDA caching allocator; return them to the driver.
        try:
            if device == "cuda":
                import torch

                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload(self) -> None:
        """Release Audio8-ASR weights/processor from GPU and CPU memory (reloadable)."""
        with self._lock:
            if not self._loaded and self.model is None and self.processor is None:
                return
            self.model = None
            self.processor = None
            self._loaded = False
            self.load_seconds = 0.0
            self.warmup_seconds = None
        gc.collect()
        try:
            gpu_memory.maybe_trim("asr_unload", force=True)
        except Exception:
            pass
        log.info("Audio8-ASR unloaded from GPU/CPU memory; load models again to re-enable transcription")

    @property
    def loaded(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------ inference
    def transcribe(self, pcm_int16: np.ndarray) -> ASRResult:
        """Transcribe 16 kHz mono int16 PCM."""
        if not self._loaded:
            raise RuntimeError("Audio8ASR.load() has not been called")
        import torch

        t0 = time.perf_counter()
        if not isinstance(pcm_int16, np.ndarray):
            pcm_int16 = np.asarray(pcm_int16)
        pcm_int16 = pcm_int16.reshape(-1)
        # Trim leading/trailing near-silence (VAD segments include pre/post
        # padding). Shorter audio = faster audio encoder + fewer hallucinations.
        if pcm_int16.size > 800:
            frame = 320
            usable = pcm_int16.size // frame * frame
            if usable >= 2 * frame:
                rms = np.sqrt(
                    np.mean(
                        (pcm_int16[:usable].astype(np.float32) / 32768.0).reshape(-1, frame) ** 2,
                        axis=1,
                    )
                )
                active = np.where(rms > 0.004)[0]
                if active.size:
                    start = max(0, int(active[0]) * frame - frame)
                    end = min(pcm_int16.size, (int(active[-1]) + 2) * frame)
                    if end > start:
                        pcm_int16 = pcm_int16[start:end]
        max_samples = self.audio_max_seconds * SAMPLE_RATE
        if pcm_int16.size > max_samples:
            pcm_int16 = pcm_int16[:max_samples]
        audio = pcm_int16.astype(np.float32) / 32768.0
        # Scale output budget with utterance length (keeps normal turns short
        # and prevents runaway generations on noisy audio).
        dur_sec = max(0.5, audio.size / SAMPLE_RATE)
        max_new = int(max(24, min(self.max_new_tokens, round(dur_sec * 8.0) + 24)))

        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "array": audio},
                    {"type": "text", "text": TRANSCRIBE_PROMPT},
                ],
            }
        ]

        try:
            gpu_memory.maybe_trim("pre_asr")
        except Exception:
            pass
        with self._lock, torch.inference_mode():
            batch = self.processor.apply_chat_template(
                conversation,
                return_tensors="pt",
                sampling_rate=SAMPLE_RATE,
                audio_padding="longest",
                add_generation_prompt=True,
                audio_max_length=max_samples,
                text_kwargs={"padding": "longest", "truncation": True, "max_length": 1000},
            )
            batch = dict(batch)
            batch = {
                k: (v.to(self.device) if hasattr(v, "to") else v)
                for k, v in batch.items()
            }
            prompt_len = int(batch["input_ids"].shape[1])
            out = self.model.generate(
                **batch,
                max_new_tokens=max_new,
                do_sample=False,
            )
            raw = self.processor.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
            # Release input/output GPU tensors before the automatic trim check.
            batch = None
            out = None

        text = clean_transcript(raw)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            gpu_memory.maybe_trim("asr_end")
        except Exception:
            pass
        return ASRResult(text=text, elapsed_ms=elapsed_ms, raw_text=raw, empty=not bool(text))

    def status_dict(self) -> dict:
        return {
            "loaded": self._loaded,
            "device": self.device,
            "dtype": self.dtype_name,
            "quantization": self.quantization,
            "quantized_linear_layers": self.quantized_modules,
            "weight_bits": self.weights_bits,
            "compute_dtype": "bfloat16" if self.device == "cuda" else "float32",
            "load_seconds": round(self.load_seconds, 2),
            "warmup_seconds": None if self.warmup_seconds is None else round(self.warmup_seconds, 2),
            "load_error": self.load_error,
        }
