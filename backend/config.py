"""Centralized configuration and unified Google Gen AI SDK client factory."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from google import genai

load_dotenv()

# Centralized Gemini 4 & Managed Agent model configuration
GEMINI_VISION_MODEL: str = os.getenv("GEMINI_VISION_MODEL", "gemini-4-neon")
GEMINI_VISION_FALLBACK_MODEL: str = os.getenv("GEMINI_VISION_FALLBACK_MODEL", "gemini-3.8-flash")
GEMINI_AUDIO_MODEL: str = os.getenv("GEMINI_AUDIO_MODEL", "gemini-4-neon")
GEMINI_AUDIO_FALLBACK_MODEL: str = os.getenv("GEMINI_AUDIO_FALLBACK_MODEL", "gemini-3.8-flash")
GEMINI_TTS_MODEL: str = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
GEMINI_MANAGED_AGENT: str = os.getenv("GEMINI_MANAGED_AGENT", "antigravity-preview-09-2026")
MANAGED_AGENT_TIMEOUT_SECONDS: int = int(os.getenv("MANAGED_AGENT_TIMEOUT_SECONDS", "60"))


def _use_enterprise() -> bool:
    raw = os.getenv("GOOGLE_GENAI_USE_ENTERPRISE", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _get_api_key() -> str | None:
    key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    return key or None


def _get_project() -> str | None:
    project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip()
    if not project or project == "your-gcp-project-id":
        return None
    return project


def _get_location() -> str:
    return (os.getenv("GOOGLE_CLOUD_LOCATION") or "global").strip() or "global"


def is_gemini_configured() -> bool:
    """Return True if either Express Mode API key or GCP ADC project is configured."""
    return bool(_get_api_key() or _get_project())


def get_auth_status() -> dict[str, Any]:
    """Return non-sensitive auth and model configuration diagnostics."""
    api_key = _get_api_key()
    project = _get_project()
    location = _get_location()
    enterprise = _use_enterprise()

    if api_key:
        mode = "express_api_key" if enterprise else "developer_api_key"
    elif project:
        mode = "gcp_adc"
    else:
        mode = "unconfigured"

    return {
        "configured": mode != "unconfigured",
        "mode": mode,
        "enterprise": enterprise,
        "project": project,
        "location": location,
        "models": {
            "vision": GEMINI_VISION_MODEL,
            "vision_fallback": GEMINI_VISION_FALLBACK_MODEL,
            "audio": GEMINI_AUDIO_MODEL,
            "audio_fallback": GEMINI_AUDIO_FALLBACK_MODEL,
            "tts": GEMINI_TTS_MODEL,
            "managed_agent": GEMINI_MANAGED_AGENT,
        },
        "managed_agent_timeout_seconds": MANAGED_AGENT_TIMEOUT_SECONDS,
    }


@lru_cache(maxsize=1)
def get_genai_client() -> genai.Client:
    """Create and cache a unified google.genai.Client (Express Mode or GCP ADC)."""
    enterprise = _use_enterprise()
    api_key = _get_api_key()
    project = _get_project()
    location = _get_location()

    if api_key:
        if enterprise and project:
            return genai.Client(
                enterprise=enterprise,
                api_key=api_key,
                project=project,
                location=location,
            )
        return genai.Client(enterprise=enterprise, api_key=api_key)

    if project:
        return genai.Client(enterprise=enterprise, project=project, location=location)

    raise RuntimeError(
        "Gemini credentials not configured. Set GOOGLE_API_KEY (Express Mode) "
        "or GOOGLE_CLOUD_PROJECT (GCP ADC) with GOOGLE_GENAI_USE_ENTERPRISE=true."
    )
