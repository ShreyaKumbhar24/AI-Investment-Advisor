"""Google Gemini chat completions (Google AI Studio / Gemini API)."""

from __future__ import annotations

import os
from pathlib import Path

# Load `.env` from repo root whenever this module is imported (any page).
# override=True: `.env` wins over empty GEMINI_API_KEY from shell/IDE.
try:
    from dotenv import load_dotenv

    _ENV_FILE = Path(__file__).resolve().parent / ".env"
    load_dotenv(_ENV_FILE, override=True)
except ImportError:
    pass

# Single model only — override with env GEMINI_MODEL if needed.
# https://ai.google.dev/gemini-api/docs/models
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash-lite"


def get_gemini_model() -> str:
    """Resolved model id (env GEMINI_MODEL or default). No UI selection."""
    v = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    return v if v else DEFAULT_GEMINI_MODEL


def get_gemini_api_key() -> str:
    """
    API key from process env, then Streamlit secrets (Cloud / Databricks).
    Strips optional surrounding quotes from .env mistakes.
    """
    raw = os.getenv("GEMINI_API_KEY", "").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1].strip()
    if raw:
        return raw
    try:
        import streamlit as st

        sec = getattr(st, "secrets", None)
        if sec and "GEMINI_API_KEY" in sec:
            v = sec["GEMINI_API_KEY"]
            return str(v).strip() if v is not None else ""
    except Exception:
        pass
    return ""


def _gemini_response_text(response) -> str:
    """Best-effort text extraction (handles blocks / empty candidates)."""
    try:
        t = getattr(response, "text", None)
        if t:
            return str(t).strip()
    except Exception:
        pass
    parts: list[str] = []
    for c in getattr(response, "candidates", None) or []:
        content = getattr(c, "content", None)
        for p in getattr(content, "parts", None) or []:
            txt = getattr(p, "text", None)
            if txt:
                parts.append(str(txt))
    return "\n".join(parts).strip()


def chat_completion(
    messages: list[dict],
    *,
    model: str,
    temperature: float = 0.3,
) -> str:
    """
    Run a chat completion via Gemini.
    Set GEMINI_API_KEY (Google AI Studio).
    """
    try:
        import google.generativeai as genai
    except ImportError as err:
        raise RuntimeError(
            "Install the Gemini SDK in the same Python environment as Streamlit: "
            "`pip install google-generativeai` "
            "(or `pip install -r requirements.txt`)."
        ) from err

    key = get_gemini_api_key()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set "
            "(create a key at https://aistudio.google.com/apikey)"
        )
    genai.configure(api_key=key)

    system_instruction: str | None = None
    rest: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            system_instruction = str(m.get("content", ""))
        else:
            rest.append(m)

    model_obj = genai.GenerativeModel(
        model_name=model,
        system_instruction=system_instruction if system_instruction else None,
    )
    gen_cfg = {"temperature": temperature}

    if len(rest) == 1 and rest[0].get("role") == "user":
        r = model_obj.generate_content(
            rest[0]["content"],
            generation_config=gen_cfg,
        )
        return _gemini_response_text(r)

    history: list[dict] = []
    for m in rest[:-1]:
        role = m.get("role")
        content = str(m.get("content", ""))
        if role == "user":
            history.append({"role": "user", "parts": [content]})
        elif role == "assistant":
            history.append({"role": "model", "parts": [content]})

    chat = model_obj.start_chat(history=history)
    last = rest[-1]
    if last.get("role") != "user":
        raise ValueError(
            "Last message must be user for multi-turn Gemini chat"
        )
    r = chat.send_message(last["content"], generation_config=gen_cfg)
    return _gemini_response_text(r)


def recommendation_prompt_completion(prompt: str, model: str) -> str:
    return chat_completion(
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=0.3,
    )
