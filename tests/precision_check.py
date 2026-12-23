"""Verify the runtime precision policy via /health and /api/info.

Expected:
  * ASR  -> 8-bit weight-only on CUDA (int8 default; fp8 if ASR_QUANT=fp8)
  * TTS  -> 8-bit weight-only on CUDA (int8 default; fp8 if TTS_QUANT=fp8; none opts out)
  * LLM  -> Qwen3.5-4B base Q4_K_M GGUF (llama-server, Qwen3.5 chat template)
  * Memory embeddings -> hs-embed-1 INT8 ONNX loaded and current on CPU
"""

from __future__ import annotations

import sys
import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"


def main() -> int:
    health = requests.get(BASE + "/health", timeout=10).json()
    info = requests.get(BASE + "/api/info", timeout=10).json()
    asr = health["components"]["asr"]
    tts = health["components"]["tts"]
    llm = health["components"]["llm"]
    asr_info = info["models"]["asr"]
    tts_info = info["models"]["tts"]
    llm_info = info["models"]["llm"]
    vad = health["components"]["vad"]
    vad_info = info["models"]["vad"]
    memory = health["components"]["memory"]
    memory_info = info["memory"]

    checks: list[tuple[str, bool, str]] = []

    checks.append(
        (
            "ASR is 8-bit weight-only on CUDA",
            asr.get("device") == "cuda"
            and asr.get("quantization") in ("int8_weight_only", "float8_weight_only")
            and int(asr.get("weight_bits", 16)) == 8
            and int(asr.get("quantized_linear_layers", 0)) > 100,
            f"{asr.get('device')} {asr.get('dtype')} layers={asr.get('quantized_linear_layers')}",
        )
    )
    checks.append(
        (
            "/api/info reports ASR 8-bit",
            asr_info.get("weight_bits") == 8
            and asr_info.get("quantization") in ("int8_weight_only", "float8_weight_only"),
            str(asr_info),
        )
    )
    dtypes = tts.get("main_weight_dtypes") or {}
    checks.append(
        (
            "TTS is 8-bit weight-only on CUDA",
            tts_info.get("device") == "cuda"
            and tts.get("quantized") is True
            and tts.get("quantization") in ("int8_weight_only", "float8_weight_only")
            and int(tts.get("weight_bits", 16)) == 8
            and int(tts.get("quantized_linear_layers", 0)) > 100
            and "8-bit" in str(tts.get("dtype", "")),
            f"device={tts_info.get('device')} dtype={tts.get('dtype')} precision={tts.get('precision')} "
            f"quantized={tts.get('quantized')} layers={tts.get('quantized_linear_layers')} weights={dtypes}",
        )
    )
    checks.append(
        (
            "/api/info reports TTS 8-bit weight-only",
            tts_info.get("quantized") is True
            and tts_info.get("weight_bits") == 8
            and tts_info.get("quantization") in ("int8_weight_only", "float8_weight_only")
            and int(tts_info.get("quantized_linear_layers", 0)) > 100,
            str({k: tts_info.get(k) for k in ("dtype", "precision", "quantized", "quantization", "weight_bits", "quantized_linear_layers")}),
        )
    )
    checks.append(
        (
            "Brain is Qwen3.5-4B base Q4_K_M",
            "qwen3.5-4b-q4_k_m" in str(llm.get("model", "")).lower()
            and "Q4_K_M" in str(llm.get("dtype", ""))
            and "Qwen3.5-4B base" in str(llm.get("dtype", ""))
            and "Qwen3.5-4B base" in str(llm_info.get("name", ""))
            and "Q4_K_M" in str(llm_info.get("name", ""))
            and llm_info.get("repo") == "unsloth/Qwen3.5-4B-GGUF"
            and "luna" not in str(llm.get("model", "")).lower(),
            f"{llm.get('model')} dtype={llm.get('dtype')} name={llm_info.get('name')} repo={llm_info.get('repo')}",
        )
    )
    checks.append(
        (
            "VAD is CPU-only, loaded once at startup, shared across sessions",
            vad.get("device") == "cpu"
            and vad.get("uses_gpu") is False
            and vad.get("loaded") is True
            and vad.get("loaded_at_startup") is True
            and vad.get("shared_across_sessions") is True
            and vad.get("cuda_initialized_by_vad") is False
            and vad_info.get("device") == "cpu"
            and vad_info.get("uses_gpu") is False
            and vad_info.get("shared_across_sessions") is True,
            f"device={vad.get('device')} uses_gpu={vad.get('uses_gpu')} loaded={vad.get('loaded')} "
            f"shared={vad.get('shared_across_sessions')} cuda_by_vad={vad.get('cuda_initialized_by_vad')} "
            f"load_ms={round(float(vad.get('load_seconds', 0)) * 1000, 1)}",
        )
    )
    emb = health["components"].get("embeddings") or {}
    checks.append(
        (
            "Memory embeddings (hs-embed-1 INT8 ONNX) are loaded and current on CPU",
            emb.get("loaded") is True
            and emb.get("execution_provider") == "CPUExecutionProvider"
            and emb.get("model_resident") is True
            and int((memory.get("embedding") or {}).get("facts_missing_embedding", 0)) == 0
            and int((memory.get("embedding") or {}).get("facts_stale_embedding", 0)) == 0,
            f"provider={emb.get('execution_provider')} resident={emb.get('model_resident')} "
            f"facts_current={(memory.get('embedding') or {}).get('facts_embedded_current')}/"
            f"{(memory.get('embedding') or {}).get('facts_active')} "
            f"episodes_current={(memory.get('embedding') or {}).get('episodes_embedded_current')}/"
            f"{(memory.get('embedding') or {}).get('episodes_total')}",
        )
    )
    encoded = set(tts.get("encoded_voices") or [])
    checks.append(
        (
            "All TTS voice encodings prewarmed at startup (no lazy load on connect)",
            {"hikasha", "builtin_female", "builtin_male"}.issubset(encoded),
            f"encoded_voices={sorted(encoded)}",
        )
    )
    checks.append(
        (
            "Conversation memory is persistent and injected into prompts",
            memory.get("enabled") is True
            and memory.get("persistent") is True
            and memory_info.get("persistent") is True
            and memory_info.get("injected_into_prompt") is True
            and bool(memory.get("db_path")),
            f"db={memory.get('db_path')} facts={memory.get('facts')} episodes={memory.get('episodes')} "
            f"sessions={memory.get('sessions')}",
        )
    )
    ok = True
    for name, passed, detail in checks:
        print(("PASS" if passed else "FAIL"), "-", name, "|", detail)
        ok = ok and passed
    print("\nPrecision policy:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
