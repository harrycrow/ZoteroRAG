import logging
import os

import requests

from zoterorag.utils.config import load_config
import time

logger = logging.getLogger(__name__)

# Read Ollama settings from config (fallbacks preserved)
_config_path = os.getenv("CONFIG_PATH", "config/config.toml")
try:
    _cfg = load_config(_config_path)
    _ollama_cfg = _cfg.get("ollama", None)
except Exception:
    _ollama_cfg = None

OLLAMA_HOST = (
    getattr(_ollama_cfg, "host", None) if _ollama_cfg else "http://localhost:11434"
)
DEFAULT_MODEL = getattr(_ollama_cfg, "model", None) if _ollama_cfg else "tinyllama"
OLLAMA_TIMEOUT = getattr(_ollama_cfg, "timeout", None) if _ollama_cfg else 60
OLLAMA_MAX_RETRIES = getattr(_ollama_cfg, "max_retries", None) if _ollama_cfg else 2
if not DEFAULT_MODEL:
    DEFAULT_MODEL = "tinyllama"


def generate_prompt(question: str, context: str) -> str:
    return f"""Ты — интеллектуальный помощник. Ответь на вопрос, используя информацию из контекста.

Контекст:
{context}

Вопрос:
{question}

Ответ:"""


def generate_answer(
    question: str, context: str, model: str = DEFAULT_MODEL, stream: bool = False
) -> str:
    prompt = generate_prompt(question, context)

    payload = {"model": model, "prompt": prompt, "stream": stream}

    for attempt in range(OLLAMA_MAX_RETRIES + 1):
        try:
            response = requests.post(
                f"{OLLAMA_HOST}/api/generate",
                json=payload,
                timeout=OLLAMA_TIMEOUT,
            )
            response.raise_for_status()

            if stream:
                output = ""
                for line in response.iter_lines(decode_unicode=True):
                    if line:
                        part = line.removeprefix("data: ").strip()
                        output += part
                return output

            return response.json().get("response", "")

        except requests.exceptions.Timeout:
            logger.error("Ollama request timed out")
        except requests.exceptions.ConnectionError:
            logger.error(
                f"Failed to connect to Ollama at {OLLAMA_HOST}. Is Ollama running?"
            )
        except requests.exceptions.RequestException as e:
            logger.error(f"Error communicating with Ollama: {e}")
            break

        # backoff before retry
        if attempt < OLLAMA_MAX_RETRIES:
            time.sleep(2 ** attempt)

    return (
        "Извините, не удалось получить ответ от AI модели сейчас. Попробуйте чуть позже."
    )
