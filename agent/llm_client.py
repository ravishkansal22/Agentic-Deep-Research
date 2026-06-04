
"""
llm_client.py
-------------
Centralized LLM client using Ollama local models.
Handles retries, rate limiting, and response parsing.
"""

import os
import time
import logging
from typing import Optional

import requests
from dotenv import load_dotenv
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

load_dotenv()

log = logging.getLogger(__name__)

# =========================================================
# CONFIG
# =========================================================

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434/api/generate"
)

PRIMARY_MODEL = os.getenv(
    "LLM_MODEL",
    "qwen2.5:3b"
)

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

RATE_LIMIT_DELAY = float(
    os.getenv("LLM_RATE_LIMIT_DELAY", "1")
)

_last_call_time = 0.0

# =========================================================
# RATE LIMITING
# =========================================================

def _rate_limit():
    """
    Enforce minimum delay between LLM calls.
    """

    global _last_call_time

    elapsed = time.time() - _last_call_time

    if elapsed < RATE_LIMIT_DELAY:
        time.sleep(RATE_LIMIT_DELAY - elapsed)

    _last_call_time = time.time()

# =========================================================
# MAIN LLM CALL
# =========================================================

@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def call_llm(
    prompt: str,
    system: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """
    Call Ollama local LLM.
    """

    _rate_limit()

    model = model_name or PRIMARY_MODEL

    final_prompt = ""

    if system:
        final_prompt += system + "\n\n"

    final_prompt += prompt

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": final_prompt,
                "stream": False,
                "options": {
                    "temperature": TEMPERATURE,
                    "num_predict": MAX_TOKENS,
                }
            },
            timeout=120
        )

        response.raise_for_status()

        data = response.json()

        return data.get("response", "").strip()

    except Exception as e:

        log.error(f"LLM call failed: {e}")

        raise

