"""
agent/llm_client.py
Shared LLM client using Groq as primary model.

Groq llama-3.3-70b: 14,400 RPD free tier — sufficient for full eval runs.
Gemini 2.5 Flash used for demo recording only (swap LLM_MODEL in config).

On 503/429: exponential backoff retry, max 3 attempts.
"""

import logging
import re
import time

import config

logger = logging.getLogger(__name__)

_groq_client = None


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=config.GROQ_API_KEY)
        except ImportError:
            raise RuntimeError("groq package not installed. Run: pip install groq")
    return _groq_client


def _parse_retry_delay(err_str: str, default: float) -> float:
    match = re.search(r"retry in (\d+\.?\d*)s", err_str)
    return float(match.group(1)) + 2.0 if match else default


def call_llm(
    contents: str,
    llm_config: dict,
    system_instruction: str = "",
    max_retries: int = 3,
    base_delay: float = 5.0,
) -> str:
    """
    Call Groq LLM with exponential backoff retry on rate limit errors.

    Args:
        contents:           prompt string
        llm_config:         dict from config.LLM_FAST / LLM_QUALITY / LLM_SUMMARY
        system_instruction: optional system prompt
        max_retries:        retry attempts on failure
        base_delay:         initial backoff delay in seconds

    Returns:
        Response text string
    """
    client = _get_groq_client()

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": contents})

    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                max_tokens=llm_config.get("max_output_tokens", 1000),
                temperature=llm_config.get("temperature", 0.3),
            )
            return response.choices[0].message.content

        except Exception as e:
            last_error = e
            err_str = str(e)
            is_retryable = any(x in err_str for x in ["429", "503", "rate", "overload", "unavailable"])

            if is_retryable and attempt < max_retries:
                delay = _parse_retry_delay(err_str, base_delay * (2 ** attempt))
                logger.warning(
                    "LLM call failed (attempt %d/%d) — retrying in %.0fs",
                    attempt + 1, max_retries + 1, delay,
                )
                time.sleep(delay)
                continue
            else:
                break

    raise last_error


def is_using_groq() -> bool:
    return True


def get_active_model() -> str:
    return config.LLM_MODEL
