import os
import gradio as gr
from dotenv import load_dotenv

from implementation.answer import answer_question

load_dotenv(override=True)

SAMPLE_QUESTIONS = [
    "How much does Carllm cost across Basic, Professional, and Enterprise tiers?",
    "What is Avery Lancaster's current salary and 2021 performance review?",
    "How much does Apex Reinsurance pay per month under their Rellm contract?",
    "How does Claimllm use computer vision for damage assessment?",
]


def format_context(context):
    result = "## 📚 Relevant Context\n\n"

    for doc in context:
        source = doc.metadata.get("source", "Unknown source").replace("\\", "/")
        if "knowledge-base/" in source:
            source = source.split("knowledge-base/", 1)[1]

        result += f"**Source:** `{source}`\n\n"
        result += doc.page_content + "\n\n"
        result += "---\n\n"

    return result


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts).strip()
    if isinstance(content, dict) and "text" in content:
        return str(content["text"])
    return str(content or "")


def chat(history):
    if not history:
        return [], "*Retrieved and re-ranked source chunks will appear here...*"
    last_message = _extract_text(history[-1].get("content", ""))
    prior = [
        {"role": m.get("role", "user"), "content": _extract_text(m.get("content", ""))}
        for m in history[:-1]
        if m.get("role") in ("user", "assistant")
    ]

    try:
        answer, context = answer_question(last_message, prior)
        history.append({"role": "assistant", "content": answer})
        return history, format_context(context)
    except Exception as exc:
        history.append(
            {
                "role": "assistant",
                "content": f"⚠️ Error generating response: `{type(exc).__name__}: {exc}`",
            }
        )
        return history, "*No context retrieved due to an error. Check server logs / GROQ_API_KEY.*"


def main():
    def put_message_in_chatbot(message, history):
        if not message or not message.strip():
            return "", history or []
        history = history or []
        return "", history + [{"role": "user", "content": message}]

    def run_sample(sample_text, history):
        history = history or []
        return history + [{"role": "user", "content": sample_text}]

    with gr.Blocks(title="PoliLens Expert Assistant") as ui:
        gr.Markdown(
            "# 🏢 PoliLens Expert Assistant (Contextual RAG)\n"
            "Indexed **76 insurance knowledge-base documents (970 chunks)** covering products "
            "(*Carllm, Rellm, Claimllm, Homellm*), employee profiles (*Avery Lancaster, Alex Chen*), "
            "enterprise contracts, and company overview.\n\n"
            "**Architecture:** Multi-turn Query Rewriting → Dual-Vector Retrieval (`K=15`) → "
            "Zero-Shot LLM Re-Ranking (`Top-8`) → Grounded Synthesis.\n\n"
            "**Click any sample question below to test instantly:**"
        )

        with gr.Row():
            btn1 = gr.Button("💰 Carllm Pricing Tiers", size="sm")
            btn2 = gr.Button("👤 CEO Avery Lancaster", size="sm")
            btn3 = gr.Button("📄 Apex Reinsurance Contract", size="sm")
            btn4 = gr.Button("🚗 Claimllm Computer Vision", size="sm")

        with gr.Row():
            with gr.Column():
                chatbot = gr.Chatbot(label="💬 Conversation", height=520)
                with gr.Row():
                    message = gr.Textbox(
                        placeholder="Ask about Carllm pricing, Avery Lancaster, Apex Reinsurance contract...",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("Ask", variant="primary", scale=1)

            with gr.Column():
                context_markdown = gr.Markdown(
                    value="*Retrieved and re-ranked source chunks will appear here...*"
                )

        message.submit(
            put_message_in_chatbot,
            inputs=[message, chatbot],
            outputs=[message, chatbot],
        ).then(
            chat,
            inputs=chatbot,
            outputs=[chatbot, context_markdown],
        )

        send_btn.click(
            put_message_in_chatbot,
            inputs=[message, chatbot],
            outputs=[message, chatbot],
        ).then(
            chat,
            inputs=chatbot,
            outputs=[chatbot, context_markdown],
        )

        for btn, q in zip([btn1, btn2, btn3, btn4], SAMPLE_QUESTIONS):
            btn.click(
                lambda h, text=q: run_sample(text, h),
                inputs=[chatbot],
                outputs=[chatbot],
            ).then(
                chat,
                inputs=chatbot,
                outputs=[chatbot, context_markdown],
            )

    ui.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        inbrowser=os.getenv("PORT") is None,
    )


if __name__ == "__main__":
    main()
