"""Post-install verification for Hikasha AI.

Checks that a fresh installation has everything start.bat needs. Run inside the
runtime virtual environment (install.bat calls this automatically):

    python scripts\\verify_install.py --home C:\\Users\\you\\HikashaAI
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", type=Path, default=None)
    ap.add_argument("--project-root", type=Path, default=ROOT)
    args = ap.parse_args()
    home = (args.home or Path(os.environ.get("HIKASHA_HOME", str(Path.home() / "HikashaAI")))).expanduser()
    root = args.project_root.expanduser().resolve()
    os.environ["HIKASHA_HOME"] = str(home)
    os.environ.setdefault("PYTHONUTF8", "1")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    fails: list[str] = []
    warns: list[str] = []

    def check(name: str, ok: bool, detail: str = "", *, warn_only: bool = False) -> None:
        tag = "PASS" if ok else ("WARN" if warn_only else "FAIL")
        print(f"{tag} - {name}" + (f" | {detail}" if detail else ""))
        if not ok:
            (warns if warn_only else fails).append(name)

    check("project root", (root / "backend").is_dir() and (root / "hikasha-frontend").is_dir(), str(root))
    check("runtime home", home.is_dir(), str(home))

    py = home / "venv" / "Scripts" / "python.exe"
    check("Python virtual environment", py.is_file(), str(py))

    # Model / binary files
    try:
        from backend.config import LLM_MODEL_DIRNAME, LLM_MODEL_FILENAME, Settings
        from backend.memory.embedding_model import HS_EMBED_ARTIFACTS

        s = Settings()
        model_file = Path(s.llm_model_path)
        check("brain GGUF model", model_file.is_file() and model_file.stat().st_size > 1_000_000_000, str(model_file))
        check("llama-server.exe", Path(s.llama_server_exe).is_file(), str(s.llama_server_exe))
        check("VoXtream3 TTS model", (Path(s.models_dir) / "voxtream3" / "model.safetensors").is_file(), str(Path(s.models_dir) / "voxtream3"))
        asr_dir = Path(s.models_dir) / "audio8"
        check("Audio8 ASR model", asr_dir.is_dir() and any(asr_dir.glob("*.safetensors")), str(asr_dir))
        vad_dir = Path(s.models_dir) / "fireredvad"
        check("FireRedVAD models", vad_dir.is_dir() and any(vad_dir.rglob("*.pth.tar")), str(vad_dir))
        emb_dir = Path(s.embedding_model_dir)
        emb_ok = emb_dir.is_dir() and all((emb_dir / rel).is_file() or any(emb_dir.rglob(Path(rel).name)) for rel in HS_EMBED_ARTIFACTS)
        check("hs-embed-1 ONNX embedding model", emb_ok, str(emb_dir))
        check(
            "dedicated memory DB path",
            str(s.memory_db_path).replace("\\", "/").endswith("/data/memory/memory.sqlite3"),
            str(s.memory_db_path),
        )
        check("embedding CPU/hybrid config", bool(s.embedding_enabled and s.embedding_hybrid_enabled), f"idle_unload={s.embedding_idle_unload_seconds}s")
    except Exception as exc:  # pragma: no cover - diagnostic path
        check("backend configuration/models", False, f"{type(exc).__name__}: {exc}")

    voice = root / "hikasha-voice" / "hikasha-voice.wav"
    check("custom reference voice (optional - built-in female voice is used if absent)", voice.is_file(), str(voice), warn_only=True)

    # Frontend
    fe = root / "hikasha-frontend"
    electron = fe / "node_modules" / "electron" / "dist" / "electron.exe"
    check("frontend node_modules", (fe / "node_modules").is_dir(), str(fe / "node_modules"))
    check("Electron runtime", electron.is_file(), str(electron))
    check("frontend renderer build", (fe / "dist" / "renderer" / "index.html").is_file(), str(fe / "dist" / "renderer" / "index.html"))
    check("frontend companion build", (fe / "dist" / "companion.html").is_file() or (fe / "dist" / "renderer" / "index.html").is_file(), str(fe / "dist"))

    # Optional runtime tools
    import shutil

    check("Node.js available (for start.bat/rebuilds)", shutil.which("node") is not None, shutil.which("node") or "missing", warn_only=True)

    print()
    if fails:
        print("Install verification FAILED:", ", ".join(fails))
        print("Re-run install.bat, or check README.md troubleshooting.")
        return 1
    print("Install verification PASSED" + (f" ({len(warns)} warning(s))" if warns else "") + ".")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
