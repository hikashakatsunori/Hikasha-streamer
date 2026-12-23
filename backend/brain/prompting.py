"""Private Thinking-mode plan helpers (separate one-shot planning request)."""
from __future__ import annotations

import re
from typing import List, Dict


def _sanitize_plan(raw: str) -> str:
    """Bound the private plan to three printable-ASCII lines for the UI."""
    text = "".join(
        ch if (32 <= ord(ch) < 127 or ch in "\n\r\t") else " " for ch in (raw or "")
    )
    lines: List[str] = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip().strip('"').strip()
        if line:
            lines.append(line[:170].rstrip())
    out = "\n".join(lines[:3]).strip()
    if len(out) > 560:
        out = out[:560].rstrip()
    return out


__all__ = [name for name in list(globals()) if not name.startswith("__")]


def plan_messages(user_text: str) -> List[Dict[str, str]]:
    """Chat messages for the private Thinking-toggle 3-line plan."""
    clean_user = re.sub(r"<\|[^|]*\|>", " ", user_text or "")
    clean_user = re.sub(r"\s+", " ", clean_user).strip()[:600]
    system = (
        "(private note, never spoken aloud) Write a quick private plan in this exact format:\n"
        "1. INTENT: ...\n2. STATE: ...\n3. PLAN: ...\n"
        "Keep each line short. You are Hika, talking to your best friend Hikasha."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": 'Hikasha just said to you: "hey hika!"'},
        {
            "role": "assistant",
            "content": (
                "1. INTENT: Greet my friend back.\n"
                "2. STATE: Relaxed and happy to hear from him.\n"
                "3. PLAN: Tease him a little, say hi, ask what he's up to."
            ),
        },
        {"role": "user", "content": f'Hikasha just said to you: "{clean_user}"'},
    ]
