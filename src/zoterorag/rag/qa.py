import logging

import requests

logger = logging.getLogger(__name__)

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama2:7b"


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

    try:
        response = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=30)
        response.raise_for_status()

        if stream:
            output = ""
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    part = line.removeprefix("data: ").strip()
                    output += part
            return output

        return response.json()["response"]

    except requests.exceptions.ConnectionError:
        logger.error(f"Failed to connect to Ollama at {OLLAMA_HOST}. Is Ollama running?")
        return f"Извините, не удалось подключиться к AI модели. Убедитесь, что Ollama запущен на {OLLAMA_HOST}. Вопрос: {question}"

    except requests.exceptions.Timeout:
        logger.error("Ollama request timed out")
        return f"Извините, запрос к AI модели превысил время ожидания. Вопрос: {question}"

    except requests.exceptions.RequestException as e:
        logger.error(f"Error communicating with Ollama: {e}")
        return f"Извините, произошла ошибка при обращении к AI модели: {str(e)}. Вопрос: {question}"

    except Exception as e:
        logger.error(f"Unexpected error in generate_answer: {e}")
        return f"Извините, произошла неожиданная ошибка: {str(e)}. Вопрос: {question}"
