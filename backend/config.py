"""Runtime configuration for the Hikasha backend.

All settings can be overridden with environment variables or a ``.env`` file in
the project root.  Big files (models, llama.cpp binaries, caches, prepared
voices) live under ``HIKASHA_HOME`` which defaults to ``~/HikashaAI`` because
the project drive may be small.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Sara brain: Qwen3.5-4B base (Q4_K_M, llama.cpp).
# Benched over local 2B-4B models on the shared 24-turn script; the 4B base
# was chosen after integrated conversation tests showed warmer, richer and
# better-grounded replies than RpRMax while staying responsive (~1 s/turn raw,
# ~2 s full TTS/ASR pipeline) on the 6 GB GPU.
LLM_REPO_ID = "unsloth/Qwen3.5-4B-GGUF"
LLM_MODEL_FILENAME = "Qwen3.5-4B-Q4_K_M.gguf"
LLM_MODEL_DIRNAME = "qwen-3.5-4b-base"


def _hf_cache_roots() -> list[Path]:
    """Candidate Hugging Face hub cache directories (default cache first)."""
    roots: list[Path] = []
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    default_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if default_cache not in roots:
        roots.append(default_cache)
    return roots


def find_cached_gguf(repo_id: str = LLM_REPO_ID, filename: str = LLM_MODEL_FILENAME) -> Optional[Path]:
    """Return a complete GGUF snapshot from any Hugging Face hub cache."""
    repo_dir = "models--" + repo_id.replace("/", "--")
    for root in _hf_cache_roots():
        repo_root = root / repo_dir
        if not repo_root.is_dir():
            continue
        snapshots = repo_root / "snapshots"
        candidates: list[Path] = []
        if snapshots.is_dir():
            candidates.extend(sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True))
            for snap in list(candidates):
                f = snap / filename
                if f.is_file() and f.stat().st_size > 100_000_000:
                    return f
        direct = repo_root / filename
        if direct.is_file() and direct.stat().st_size > 100_000_000:
            return direct
    return None


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader (KEY=VALUE) without external dependencies."""
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :]
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except Exception:
        # Configuration must never crash the app on a malformed .env line.
        pass


_load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env_str(name, str(default)))
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    return Path(_env_str(name, str(default))).expanduser()


@dataclass
class Settings:
    # ------------------------------------------------------------------ paths
    project_root: Path = PROJECT_ROOT
    hikasha_home: Path = field(default_factory=lambda: _env_path("HIKASHA_HOME", Path.home() / "HikashaAI"))
    models_dir: Optional[Path] = None
    data_dir: Optional[Path] = None
    prepared_voices_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    tmp_dir: Optional[Path] = None
    hf_home: Optional[Path] = None
    torch_home: Optional[Path] = None

    # ----------------------------------------------------------------- models
    llm_model_path: Optional[Path] = None
    llama_server_exe: Optional[Path] = None
    voxtream_model_dir: Optional[Path] = None
    audio8_model_dir: Optional[Path] = None
    fireredvad_model_dir: Optional[Path] = None

    # --------------------------------------------------------------- HTTP/WS
    server_host: str = field(default_factory=lambda: _env_str("HIKASHA_HOST", "127.0.0.1"))
    server_port: int = field(default_factory=lambda: _env_int("HIKASHA_PORT", 8765))
    ws_path: str = "/ws/chat"
    log_level: str = field(default_factory=lambda: _env_str("HIKASHA_LOG_LEVEL", "INFO"))
    hf_offline: bool = field(default_factory=lambda: _env_bool("HIKASHA_HF_OFFLINE", True))

    # ------------------------------------------- Sara brain: Qwen3.5-4B (LLM)
    llm_manage_server: bool = field(default_factory=lambda: _env_bool("LLM_MANAGE_SERVER", True))
    llm_host: str = field(default_factory=lambda: _env_str("LLM_HOST", "127.0.0.1"))
    llm_port: int = field(default_factory=lambda: _env_int("LLM_PORT", 8080))
    llm_ctx: int = field(default_factory=lambda: _env_int("LLM_CTX", 6144))
    llm_ngl: int = field(default_factory=lambda: _env_int("LLM_NGL", 99))
    llm_threads: int = field(default_factory=lambda: _env_int("LLM_THREADS", 8))
    # Lively conversational sampling tuned for Qwen3.5-4B base.
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.54))
    llm_temperature_memory: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE_MEMORY", 0.58))
    llm_top_p: float = field(default_factory=lambda: _env_float("LLM_TOP_P", 0.90))
    llm_top_k: int = field(default_factory=lambda: _env_int("LLM_TOP_K", 40))
    llm_min_p: float = field(default_factory=lambda: _env_float("LLM_MIN_P", 0.05))
    llm_repeat_penalty: float = field(default_factory=lambda: _env_float("LLM_REPEAT_PENALTY", 1.05))
    llm_repeat_last_n: int = field(default_factory=lambda: _env_int("LLM_REPEAT_LAST_N", 128))
    # Qwen3.5 supports thinking mode; Sara needs fast natural replies, so keep it off.
    llm_enable_thinking: bool = field(default_factory=lambda: _env_bool("LLM_ENABLE_THINKING", False))
    llm_frequency_penalty: float = field(default_factory=lambda: _env_float("LLM_FREQUENCY_PENALTY", 0.0))
    llm_presence_penalty: float = field(default_factory=lambda: _env_float("LLM_PRESENCE_PENALTY", 0.0))
    llm_dry_multiplier: float = field(default_factory=lambda: _env_float("LLM_DRY_MULTIPLIER", 0.0))
    llm_dry_base: float = field(default_factory=lambda: _env_float("LLM_DRY_BASE", 1.75))
    llm_dry_allowed_length: int = field(default_factory=lambda: _env_int("LLM_DRY_ALLOWED_LENGTH", 2))
    llm_dry_penalty_last_n: int = field(default_factory=lambda: _env_int("LLM_DRY_PENALTY_LAST_N", 512))
    llm_xtc_probability: float = field(default_factory=lambda: _env_float("LLM_XTC_PROBABILITY", 0.0))
    llm_xtc_threshold: float = field(default_factory=lambda: _env_float("LLM_XTC_THRESHOLD", 0.1))
    llm_typical_p: float = field(default_factory=lambda: _env_float("LLM_TYPICAL_P", 1.0))
    llm_seed: int = field(default_factory=lambda: _env_int("LLM_SEED", -1))
    llm_thinking: bool = field(default_factory=lambda: _env_bool("LLM_THINKING", False))
    llm_n_predict: int = field(default_factory=lambda: _env_int("LLM_N_PREDICT", 220))
    # Live history + persistent memory notes. The window is deliberately
    # generous and trims gently (to ~80% of the budget) when full: a long
    # spoken conversation keeps its earlier details (what was agreed, names,
    # plans) instead of suddenly forgetting the last several minutes. Trimming
    # only invalidates the llama-server prompt prefix once per trim.
    llm_max_history_chars: int = field(default_factory=lambda: _env_int("LLM_MAX_HISTORY_CHARS", 12000))
    llm_max_history_messages: int = field(default_factory=lambda: _env_int("LLM_MAX_HISTORY_MESSAGES", 80))
    # Optional rotating few-shot examples from the style bank (0 = pure persona).
    llm_fewshot_examples: int = field(default_factory=lambda: _env_int("LLM_FEWSHOT_EXAMPLES", 0))
    # Candidate draws per turn (1 = single draw, faster and more natural).
    llm_candidates: int = field(default_factory=lambda: _env_int("LLM_CANDIDATES", 1))
    llm_candidate_temp_step: float = field(default_factory=lambda: _env_float("LLM_CANDIDATE_TEMP_STEP", 0.06))
    # LLM self-review: the same 4B model checks each draft for two concrete
    # problems - mocking genuine serious/sad distress, or answering an
    # earlier/different topic instead of Hikasha's latest message. Cheap
    # (~0.2 s/check with prompt cache) and reliable in live tests; disable with
    # LLM_SELF_REVIEW=0.
    llm_self_review: bool = field(default_factory=lambda: _env_bool("LLM_SELF_REVIEW", True))
    llm_review_max_tokens: int = field(default_factory=lambda: _env_int("LLM_REVIEW_MAX_TOKENS", 80))
    # Embedding-based topic-drift guard (opt-in): retry when a draft reply is
    # much closer semantically to an earlier user message than to Hikasha's
    # latest message. Off by default: live tests showed noisy embeddings (false
    # positives and misses on real bleed). Enable with LLM_TOPIC_GUARD=1.
    llm_topic_guard: bool = field(default_factory=lambda: _env_bool("LLM_TOPIC_GUARD", False))
    # Natural replies are unconstrained (emotion labels are inferred downstream).
    persona_file: Optional[Path] = field(
        default_factory=lambda: _env_path("PERSONA_FILE", PROJECT_ROOT / "config" / "persona.md")
    )

    # ------------------------------------------------------ Conversation memory
    memory_enabled: bool = field(default_factory=lambda: _env_bool("MEMORY_ENABLED", True))
    memory_db_path: Optional[Path] = None  # defaults to data_dir/memory/memory.sqlite3
    memory_max_facts_in_prompt: int = field(default_factory=lambda: _env_int("MEMORY_MAX_FACTS", 16))
    memory_max_episodes_in_prompt: int = field(default_factory=lambda: _env_int("MEMORY_MAX_EPISODES", 4))
    memory_max_episodes_stored: int = field(default_factory=lambda: _env_int("MEMORY_MAX_EPISODES_STORED", 2000))
    memory_max_topic_memories: int = field(default_factory=lambda: _env_int("MEMORY_MAX_TOPIC_MEMORIES", 200))

    # ------------------------------------------- Memory embeddings (CPU only)
    # hs-embed-1 (hindsight-ai/hs-embed-1) official INT8 ONNX on CPU.  Disable
    # with EMBEDDING_ENABLED=0 to run purely lexical memory retrieval.
    embedding_enabled: bool = field(default_factory=lambda: _env_bool("EMBEDDING_ENABLED", True))
    embedding_required: bool = field(default_factory=lambda: _env_bool("EMBEDDING_REQUIRED", False))
    embedding_model_dir: Optional[Path] = None  # default models_dir/embeddings/hs-embed-1
    embedding_intra_threads: int = field(default_factory=lambda: _env_int("EMBEDDING_INTRA_THREADS", 2))
    embedding_inter_threads: int = field(default_factory=lambda: _env_int("EMBEDDING_INTER_THREADS", 1))
    embedding_batch_size: int = field(default_factory=lambda: _env_int("EMBEDDING_BATCH_SIZE", 8))
    embedding_max_concurrent: int = field(default_factory=lambda: _env_int("EMBEDDING_MAX_CONCURRENT", 1))
    embedding_queue_size: int = field(default_factory=lambda: _env_int("EMBEDDING_QUEUE_SIZE", 64))
    embedding_timeout_ms: int = field(default_factory=lambda: _env_int("EMBEDDING_TIMEOUT_MS", 5000))
    embedding_index_timeout_ms: int = field(default_factory=lambda: _env_int("EMBEDDING_INDEX_TIMEOUT_MS", 30000))
    embedding_shutdown_timeout_ms: int = field(default_factory=lambda: _env_int("EMBEDDING_SHUTDOWN_TIMEOUT_MS", 5000))
    embedding_max_tokens: int = field(default_factory=lambda: _env_int("EMBEDDING_MAX_TOKENS", 512))
    # Unload the ONNX model from RAM after this many idle seconds (0 disables).
    # Model files stay on disk and reload automatically on the next query/index.
    # Keep the small CPU embedding model resident by default so memory retrieval
    # never drops to lexical-only / waits on a reload. Set >0 to auto-unload
    # from RAM after N idle seconds (it reloads on demand).
    embedding_idle_unload_seconds: int = field(default_factory=lambda: _env_int("EMBEDDING_IDLE_UNLOAD_SECONDS", 0))
    embedding_auto_index: bool = field(default_factory=lambda: _env_bool("EMBEDDING_AUTO_INDEX", True))
    embedding_hybrid_enabled: bool = field(default_factory=lambda: _env_bool("EMBEDDING_HYBRID_ENABLED", True))
    embedding_semantic_weight: float = field(default_factory=lambda: _env_float("EMBEDDING_SEMANTIC_WEIGHT", 0.65))
    embedding_lexical_weight: float = field(default_factory=lambda: _env_float("EMBEDDING_LEXICAL_WEIGHT", 0.35))
    embedding_recency_half_life_days: float = field(default_factory=lambda: _env_float("EMBEDDING_RECENCY_HALF_LIFE_DAYS", 21.0))
    embedding_min_similarity: float = field(default_factory=lambda: _env_float("EMBEDDING_MIN_SIMILARITY", 0.40))
    embedding_min_hybrid_score: float = field(default_factory=lambda: _env_float("EMBEDDING_MIN_HYBRID_SCORE", 0.30))
    embedding_relative_score_cutoff: float = field(default_factory=lambda: _env_float("EMBEDDING_RELATIVE_SCORE_CUTOFF", 0.89))

    # --------------------------------------------------------- Audio8 (ASR)
    asr_device: str = field(default_factory=lambda: _env_str("ASR_DEVICE", "auto"))
    # 8-bit ASR on CUDA via TorchAO weight-only quantization:
    #   "int8" -> int8 weight-only (8-bit weights, bf16 compute) [default]
    #   "fp8"  -> float8_e4m3fn weight-only (8-bit weights, bf16 compute)
    #   "none" -> plain bf16 (previous 16-bit behaviour)
    asr_quant: str = field(default_factory=lambda: _env_str("ASR_QUANT", "int8").lower())
    asr_max_new_tokens: int = field(default_factory=lambda: _env_int("ASR_MAX_NEW_TOKENS", 128))
    asr_audio_max_seconds: int = field(default_factory=lambda: _env_int("ASR_AUDIO_MAX_SECONDS", 30))

    # ----------------------------------------------------------- VoXtream (TTS)
    tts_device: str = field(default_factory=lambda: _env_str("TTS_DEVICE", "cuda"))
    tts_voice_id: str = field(default_factory=lambda: _env_str("TTS_VOICE_ID", "hikasha"))
    tts_language: str = field(default_factory=lambda: _env_str("TTS_LANGUAGE", "en"))
    tts_gain: float = field(default_factory=lambda: _env_float("TTS_GAIN", 1.0))
    # 8-bit TTS on CUDA via TorchAO weight-only quantization to free VRAM for
    # the 6 GB card:
    #   "int8" -> int8 weight-only (8-bit weights, bf16 compute) [default]
    #   "fp8"  -> float8_e4m3fn weight-only (8-bit weights, bf16 compute)
    #   "none" -> plain bf16 (opt out)
    tts_quant: str = field(default_factory=lambda: _env_str("TTS_QUANT", "int8").lower())
    # Neutral, stable VoXtream3 sampling (lower temperature/topk avoids random
    # pacing wobble and long pauses).
    tts_temperature: float = field(default_factory=lambda: _env_float("TTS_TEMPERATURE", 0.8))
    tts_topk: int = field(default_factory=lambda: _env_int("TTS_TOPK", 40))
    tts_top_p: float = field(default_factory=lambda: _env_float("TTS_TOP_P", 0.9))
    tts_cfg_gamma: float = field(default_factory=lambda: _env_float("TTS_CFG_GAMMA", 2.0))
    # VoXtream3 speaking-rate guidance (2..6, 0 disables). 5.0 matches the
    # reference voice's natural conversational pace with stable pauses.
    tts_speaking_rate: float = field(default_factory=lambda: _env_float("TTS_SPEAKING_RATE", 5.0))
    tts_max_chars: int = field(default_factory=lambda: _env_int("TTS_MAX_CHARS", 320))
    tts_fade_ms: float = field(default_factory=lambda: _env_float("TTS_FADE_MS", 4.0))
    # Streaming pause smoothing: cap dead air while leaving natural pauses and
    # all voiced audio untouched (guarantees smooth delivery).
    tts_max_pause_ms: float = field(default_factory=lambda: _env_float("TTS_MAX_PAUSE_MS", 480.0))
    tts_tail_silence_ms: float = field(default_factory=lambda: _env_float("TTS_TAIL_SILENCE_MS", 160.0))
    tts_lead_silence_ms: float = field(default_factory=lambda: _env_float("TTS_LEAD_SILENCE_MS", 80.0))
    tts_silence_rms: float = field(default_factory=lambda: _env_float("TTS_SILENCE_RMS", 0.006))
    tts_warmup: bool = field(default_factory=lambda: _env_bool("TTS_WARMUP", True))
    tts_start_retry_attempts: int = field(default_factory=lambda: _env_int("TTS_RETRY_ATTEMPTS", 3))
    # Streaming synthesis guards: a stalled/runaway draw can never hold a turn
    # forever.  Every chunk has a deterministic audio/frame budget derived from
    # its text length, a wall-clock budget, and consecutive-silence cut-offs;
    # when a guard fires the already-spoken prefix is kept and the stream
    # closes cleanly so the pipeline always emits tts_end.
    tts_max_audio_ms: int = field(default_factory=lambda: _env_int("TTS_MAX_AUDIO_MS", 60000))
    tts_max_wall_seconds: float = field(default_factory=lambda: _env_float("TTS_MAX_WALL_SECONDS", 90.0))
    tts_open_silence_seconds: float = field(default_factory=lambda: _env_float("TTS_OPEN_SILENCE_SECONDS", 2.0))
    tts_mid_silence_seconds: float = field(default_factory=lambda: _env_float("TTS_MID_SILENCE_SECONDS", 7.0))
    voice_source_path: Optional[Path] = field(
        default_factory=lambda: _env_path("TTS_VOICE_PATH", PROJECT_ROOT / "hikasha-voice" / "hikasha-voice.wav")
    )
    voice_max_seconds: float = field(default_factory=lambda: _env_float("TTS_VOICE_MAX_SECONDS", 20.0))

    # ------------------------------------------- Automatic GPU memory policy
    # PyTorch's CUDA caching allocator keeps freed temporary blocks reserved;
    # variable-length TTS/ASR peaks can make reserved VRAM creep upward over a
    # long conversation. The backend automatically trims excess cache based on
    # the thresholds below (no manual action needed).
    gpu_memory_trim_enabled: bool = field(default_factory=lambda: _env_bool("GPU_MEMORY_TRIM_ENABLED", True))
    gpu_cache_trim_threshold_mb: int = field(default_factory=lambda: _env_int("GPU_CACHE_TRIM_THRESHOLD_MB", 384))
    gpu_low_free_mb: int = field(default_factory=lambda: _env_int("GPU_LOW_FREE_MB", 800))
    gpu_critical_free_mb: int = field(default_factory=lambda: _env_int("GPU_CRITICAL_FREE_MB", 350))
    gpu_trim_min_interval_s: float = field(default_factory=lambda: _env_float("GPU_TRIM_MIN_INTERVAL_S", 3.0))
    gpu_memory_guard_interval_s: float = field(default_factory=lambda: _env_float("GPU_MEMORY_GUARD_INTERVAL_S", 30.0))

    # --------------------------------------------------------- FireRedVAD (VAD)
    vad_threshold: float = field(default_factory=lambda: _env_float("VAD_THRESHOLD", 0.4))
    vad_smooth_window: int = field(default_factory=lambda: _env_int("VAD_SMOOTH_WINDOW", 5))
    vad_min_speech_frames: int = field(default_factory=lambda: _env_int("VAD_MIN_SPEECH_FRAMES", 8))
    vad_pad_start_frames: int = field(default_factory=lambda: _env_int("VAD_PAD_START_FRAMES", 5))
    vad_min_silence_frames: int = field(default_factory=lambda: _env_int("VAD_MIN_SILENCE_FRAMES", 40))
    vad_max_speech_frames: int = field(default_factory=lambda: _env_int("VAD_MAX_SPEECH_FRAMES", 2400))
    vad_min_utterance_seconds: float = field(default_factory=lambda: _env_float("VAD_MIN_UTTERANCE_SECONDS", 0.3))
    # Second-stage human-speech gate: linear float RMS floor on 20 ms frames
    # (rejects clicks/noise/too-short bursts before VAD opens a turn).
    vad_min_rms: float = field(default_factory=lambda: _env_float("VAD_MIN_RMS", 0.015))
    # Half-duplex by default (mic is ignored while Sara speaks) to prevent speaker
    # echo from being transcribed as a user turn or cutting TTS off.  Headphone
    # users can enable barge-in in the call panel / with BARGE_IN=1.
    barge_in: bool = field(default_factory=lambda: _env_bool("BARGE_IN", False))
    # Echo guard: while Hikasha's TTS is (or may still be) audible to the
    # microphone, a VAD start only counts as barge-in when the recent 100 ms
    # is sustained above this RMS (loud near-field speech).  Speaker echo and
    # room noise stay below it and can never cancel a reply or become a turn.
    barge_min_rms: float = field(default_factory=lambda: _env_float("BARGE_MIN_RMS", 0.05))

    # --------------------------------------------------------------- derived
    def __post_init__(self) -> None:
        h = Path(self.hikasha_home)
        self.hikasha_home = h
        self.models_dir = Path(self.models_dir) if self.models_dir else h / "models"
        self.data_dir = Path(self.data_dir) if self.data_dir else h / "data"
        self.prepared_voices_dir = (
            Path(self.prepared_voices_dir) if self.prepared_voices_dir else self.data_dir / "voices"
        )
        self.logs_dir = Path(self.logs_dir) if self.logs_dir else h / "logs"
        self.tmp_dir = Path(self.tmp_dir) if self.tmp_dir else h / "tmp"
        self.hf_home = Path(self.hf_home) if self.hf_home else h / "hf"
        self.torch_home = Path(self.torch_home) if self.torch_home else h / "torch_cache"

        m = Path(self.models_dir)
        if self.llm_model_path is None:
            env_model = os.environ.get("LLM_MODEL_PATH")
            if env_model:
                self.llm_model_path = Path(env_model)
            else:
                runtime_model = m / LLM_MODEL_DIRNAME / LLM_MODEL_FILENAME
                cached = find_cached_gguf()
                self.llm_model_path = runtime_model if runtime_model.is_file() else (cached or runtime_model)
        else:
            self.llm_model_path = Path(self.llm_model_path)
        if self.llama_server_exe is None:
            self.llama_server_exe = Path(
                _env_str("LLAMA_SERVER_EXE", str(h / "bin" / "llama" / "llama-server.exe"))
            )
        else:
            self.llama_server_exe = Path(self.llama_server_exe)
        self.voxtream_model_dir = (
            Path(self.voxtream_model_dir) if self.voxtream_model_dir else m / "voxtream3"
        )
        self.audio8_model_dir = Path(self.audio8_model_dir) if self.audio8_model_dir else m / "audio8"
        self.fireredvad_model_dir = (
            Path(self.fireredvad_model_dir) if self.fireredvad_model_dir else m / "fireredvad"
        )
        self.embedding_model_dir = (
            Path(self.embedding_model_dir)
            if self.embedding_model_dir
            else Path(_env_str("EMBEDDING_MODEL_DIR", str(m / "embeddings" / "hs-embed-1")))
        )
        if self.voice_source_path is not None:
            self.voice_source_path = Path(self.voice_source_path)
        if self.memory_db_path is None:
            self.memory_db_path = Path(
                _env_str("MEMORY_DB_PATH", str(Path(self.data_dir) / "memory" / "memory.sqlite3"))
            )
        else:
            self.memory_db_path = Path(self.memory_db_path)

    @property
    def llm_base_url(self) -> str:
        return f"http://{self.llm_host}:{self.llm_port}"

    @property
    def firered_stream_vad_dir(self) -> Path:
        return Path(self.fireredvad_model_dir) / "Stream-VAD"

    @property
    def firered_batch_vad_dir(self) -> Path:
        return Path(self.fireredvad_model_dir) / "VAD"

    @property
    def llama_log_path(self) -> Path:
        return Path(self.logs_dir) / "llama_server.log"

    @property
    def backend_log_path(self) -> Path:
        return Path(self.logs_dir) / "backend.log"

    def ensure_dirs(self) -> None:
        for directory in (
            self.hikasha_home,
            self.data_dir,
            self.prepared_voices_dir,
            self.logs_dir,
            self.tmp_dir,
            self.hf_home,
            self.torch_home,
        ):
            Path(directory).mkdir(parents=True, exist_ok=True)
        if self.memory_db_path is not None:
            Path(self.memory_db_path).parent.mkdir(parents=True, exist_ok=True)

    def validate_paths(self) -> list[str]:
        """Return a list of human-readable problems (empty when ready)."""
        problems: list[str] = []
        checks = [
            ("Sara brain GGUF (Qwen3.5-4B base)", Path(self.llm_model_path), "file"),
            ("llama-server.exe", Path(self.llama_server_exe), "file"),
            ("VoXtream3 dir", Path(self.voxtream_model_dir), "dir"),
            ("VoXtream3 model.safetensors", Path(self.voxtream_model_dir) / "model.safetensors", "file"),
            ("Audio8 dir", Path(self.audio8_model_dir), "dir"),
            ("Audio8 model.safetensors", Path(self.audio8_model_dir) / "model.safetensors", "file"),
            ("FireRedVAD Stream-VAD dir", self.firered_stream_vad_dir, "dir"),
            ("FireRedVAD VAD dir", self.firered_batch_vad_dir, "dir"),
        ]
        for label, path, kind in checks:
            ok = path.is_file() if kind == "file" else path.is_dir()
            if not ok:
                problems.append(f"{label} missing: {path}")
        return problems

    def public_dict(self) -> dict:
        return {
            "models": {
                "llm": {
                    "name": "Qwen3.5-4B base Q4_K_M (GGUF)",
                    "repo": LLM_REPO_ID,
                    "path": str(self.llm_model_path),
                },
                "asr": {
                    "name": "Audio8-ASR-0.1B",
                    "repo": "Edge0/Audio8-ASR-0.1B",
                    "device": self.asr_device,
                },
                "vad": {
                    "name": "FireRedVAD (streaming)",
                    "repo": "FireRedTeam/FireRedVAD",
                    "path": str(self.firered_stream_vad_dir),
                },
                "tts": {
                    "name": "VoXtream3 (model.safetensors, 946 MB)",
                    "repo": "herimor/voxtream3",
                    "device": self.tts_device,
                    "sample_rate": 24000,
                },
                "embeddings": {
                    "name": "hs-embed-1 (INT8 ONNX, CPU)",
                    "repo": "hindsight-ai/hs-embed-1",
                    "revision": "241c31fa81801ed1fedc5370a008b89d8ccba025",
                    "device": "cpu",
                    "precision": "int8 ONNX (CPU)",
                    "dimension": 384,
                    "max_tokens": 8192,
                    "enabled": bool(self.embedding_enabled),
                },
            },
            "audio": {
                "input_sample_rate": 16000,
                "input_channels": 1,
                "input_format": "s16le",
                "output_sample_rate": 24000,
                "output_channels": 1,
                "output_format": "s16le",
            },
        }


_SETTINGS: Optional[Settings] = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS
