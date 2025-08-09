import logging

import gradio as gr

from zoterorag.rag.qa import generate_answer
from zoterorag.rag.retriever import Retriever
from zoterorag.utils.config import load_config

logger = logging.getLogger(__name__)


# Global retriever instance for Gradio
_retriever = None

def get_retriever():
    """Get or create the retriever instance for Gradio."""
    global _retriever
    if _retriever is None:
        logger.info("Initializing RAG retriever for Gradio...")
        configs = load_config("config/config.toml")
        _retriever = Retriever(configs["rag"])
        logger.info("RAG retriever for Gradio initialized successfully")
    return _retriever

def handle_query_sync(user_input: str) -> str:
    """Handle query synchronously for Gradio interface."""
    try:
        # Get retriever (will initialize on first use)
        retriever = get_retriever()

        # Get context from retriever
        context = retriever.get_context_for_query(user_input)

        # Generate answer using QA system
        answer = generate_answer(user_input, context)

        return answer
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        return f"Ошибка при обработке запроса: {str(e)}"


def create_gradio_app():
    """Create and return a Gradio app that can be mounted to FastAPI."""
    with gr.Blocks(title="Zotero RAG Assistant") as demo:
        gr.Markdown("# 🤖 Задайте вопрос по библиотеке Zotero")

        with gr.Row():
            input_box = gr.Textbox(
                label="Ваш вопрос",
                placeholder="Например: Какие статьи по RAG есть в библиотеке?",
            )
        output_box = gr.Textbox(label="Ответ")

        ask_button = gr.Button("Получить ответ")

        ask_button.click(fn=handle_query_sync, inputs=input_box, outputs=output_box)

    return demo


def launch_gradio_ui():
    """Launch Gradio UI as a standalone application."""
    demo = create_gradio_app()
    demo.launch()
