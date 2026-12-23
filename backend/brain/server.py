"""Lifecycle manager for the local llama-server process (Hika brain)."""
from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

import httpx

from ..config import Settings

log = logging.getLogger("hikasha.brain.server")

class LlamaServerManager:
    """Starts/stops a local llama-server process for the Qwen3.5-4B Hika brain."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.process: Optional[subprocess.Popen] = None
        self._owns_process = False
        self.status = "not_started"
        self.last_error: Optional[str] = None
        self.start_seconds: Optional[float] = None

    def _health_ok(self, timeout: float = 1.0) -> bool:
        try:
            r = httpx.get(self.settings.llm_base_url + "/health", timeout=timeout)
            return r.status_code == 200 and r.json().get("status") in (
                "ok",
                "no slot available",
                "loading model",
            )
        except Exception:
            return False

    def _model_matches(self) -> bool:
        try:
            r = httpx.get(self.settings.llm_base_url + "/props", timeout=2.0)
            if r.status_code != 200:
                return False
            path = str(r.json().get("model_path", ""))
            return Path(path).name == Path(self.settings.llm_model_path).name
        except Exception:
            return False

    def start_sync(self) -> None:
        if not self.settings.llm_manage_server:
            self.status = "external"
            log.info(
                "LLM_MANAGE_SERVER=false; expecting an external llama-server at %s",
                self.settings.llm_base_url,
            )
            return
        if self._health_ok():
            if self._model_matches():
                self.status = "external_reused"
                self._owns_process = False
                log.info("reusing already-running llama-server at %s", self.settings.llm_base_url)
                return
            raise RuntimeError(
                f"port {self.settings.llm_port} is already serving a different model; "
                "stop it or change LLM_PORT"
            )

        exe = Path(self.settings.llama_server_exe)
        model = Path(self.settings.llm_model_path)
        if not exe.is_file():
            raise FileNotFoundError(f"llama-server.exe not found: {exe}")
        if not model.is_file():
            raise FileNotFoundError(f"Hika brain GGUF not found: {model}")

        self.settings.ensure_dirs()
        args = [
            str(exe),
            "-m",
            str(model),
            "--host",
            self.settings.llm_host,
            "--port",
            str(self.settings.llm_port),
            "-ngl",
            str(self.settings.llm_ngl),
            "-c",
            str(self.settings.llm_ctx),
            "-np",
            "1",
            "-t",
            str(self.settings.llm_threads),
            "-fa",
            "auto",
            "--no-webui",
            "--no-warmup",
            "--reasoning-budget",
            "0",
            "--chat-template-kwargs",
            '{"enable_thinking": false}',
            "--alias",
            "hika-brain",
            "--log-file",
            str(self.settings.llama_log_path),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log.info("starting llama-server: %s", " ".join(args))
        t0 = time.perf_counter()
        self.process = subprocess.Popen(
            args,
            cwd=str(exe.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self._owns_process = True
        self.status = "starting"

        deadline = time.time() + 90.0
        while time.time() < deadline:
            if self.process.poll() is not None:
                self.status = "failed"
                raise RuntimeError(
                    f"llama-server exited early with code {self.process.returncode}; "
                    f"see {self.settings.llama_log_path}"
                )
            if self._health_ok(timeout=1.0) and self._model_matches():
                self.start_seconds = time.perf_counter() - t0
                self.status = "ok"
                log.info(
                    "llama-server ready in %.2fs at %s",
                    self.start_seconds,
                    self.settings.llm_base_url,
                )
                return
            time.sleep(0.25)
        self.status = "failed"
        self.last_error = "llama-server did not become healthy within 90s"
        raise RuntimeError(self.last_error)

    def is_available(self) -> bool:
        """True when the LLM server is loaded and ready to serve requests."""
        if self.status not in ("ok", "external", "external_reused"):
            return False
        if self.process is not None and self._owns_process and self.process.poll() is not None:
            return False
        return True

    def stop(self) -> None:
        proc = self.process
        if proc is not None and self._owns_process:
            if proc.poll() is None:
                log.info("stopping llama-server (pid=%s)", proc.pid)
                try:
                    proc.terminate()
                    proc.wait(timeout=6)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.process = None
        self._owns_process = False
        self.status = "stopped"
        self.last_error = None
        self.start_seconds = None

    def status_dict(self) -> dict:
        return {
            "status": self.status,
            "loaded": self.is_available(),
            "url": self.settings.llm_base_url,
            "owned": self._owns_process,
            "start_seconds": self.start_seconds,
            "log": str(self.settings.llama_log_path),
        }

__all__ = ["LlamaServerManager"]
