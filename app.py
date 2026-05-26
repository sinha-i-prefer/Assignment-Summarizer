import gradio as gr
from api import app as fastapi_app, AIPipelines
import uvicorn

# Use Gradio's built-in Soft dark theme — reliable across all versions
theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.purple,
    neutral_hue=gr.themes.colors.slate,
    font=gr.themes.GoogleFont("Inter"),
)

# All custom styling through CSS — works everywhere
css = """
/* ── Dark mode overrides ── */
.gradio-container {
    background: #0b0f19 !important;
}
.main-title {
    font-weight: 800 !important;
    font-size: 2.8rem !important;
    background: linear-gradient(135deg, #6366f1, #a855f7) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    text-align: center !important;
    margin-bottom: 0.2rem !important;
    line-height: 1.2 !important;
}
.subtitle {
    text-align: center !important;
    color: #9ca3af !important;
    font-size: 1.05rem !important;
    max-width: 620px !important;
    margin: 0 auto 1.5rem auto !important;
    line-height: 1.6 !important;
}
.info-panel {
    background: rgba(99, 102, 241, 0.08) !important;
    border: 1px solid rgba(99, 102, 241, 0.18) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    margin-bottom: 16px !important;
}
.info-panel h3 {
    margin: 0 0 4px 0 !important;
    color: #c7d2fe !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
}
.info-panel p {
    margin: 0 !important;
    color: #94a3b8 !important;
    font-size: 0.88rem !important;
    line-height: 1.5 !important;
}
.footer-text {
    text-align: center !important;
    color: #6b7280 !important;
    font-size: 0.85rem !important;
    margin-top: 2rem !important;
    padding: 1rem 0 !important;
}
.footer-text strong {
    color: #a78bfa !important;
}
"""

# ── Handler functions ──

def gradio_summarize(text, min_length, max_length):
    if not text or not text.strip():
        return "Please enter valid text to summarize."
    if len(text.strip()) < 20:
        return "Input text is too short. Please provide at least 20 characters."
    try:
        model, tokenizer = AIPipelines.get_summarizer()
        max_len = int(max(max_length, min_length + 5))
        # T5 requires a task prefix
        input_text = f"summarize: {text}"
        inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        outputs = model.generate(
            **inputs,
            max_length=max_len,
            min_length=int(min_length),
            do_sample=False,
            num_beams=4,
            length_penalty=2.0,
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        raise gr.Error(f"Summarization failed: {str(e)}")

# ── Build the Gradio UI ──

with gr.Blocks(theme=theme, css=css) as demo:

    gr.HTML("<h1 class='main-title'>📝 SinhaJi AI Creative Studio</h1>")
    gr.HTML("<p class='subtitle'>Explore the power of deep learning models running on a <strong style='color:#a855f7'>FastAPI</strong> backend with an immersive <strong style='color:#818cf8'>Gradio</strong> user interface.</p>")

    # ── Document Summarizer ──
    gr.HTML("<div class='info-panel'><h3>📄 Document Summarizer</h3><p>Paste a long document or article and adjust summary length using the sliders below. Powered by T5-small.</p></div>")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            input_doc = gr.Textbox(
                label="Source Document",
                placeholder="Paste your long text here (must be at least 20 characters)...",
                lines=8
            )
            with gr.Row():
                slider_min = gr.Slider(minimum=5, maximum=50, value=15, step=1, label="Min Summary Words")
                slider_max = gr.Slider(minimum=20, maximum=150, value=60, step=5, label="Max Summary Words")
            with gr.Row():
                clear_btn_summary = gr.Button("Clear", variant="secondary")
                submit_btn_summary = gr.Button("Generate Summary", variant="primary")

        with gr.Column(scale=1):
            gr.HTML("<div class='info-panel'><h3>✨ AI Summary</h3><p>A crisp, high-fidelity summary capturing the key insights of your source text.</p></div>")
            output_summary = gr.Textbox(
                label="Summary",
                placeholder="Your AI summary will appear here...",
                lines=10,
                interactive=False
            )

    submit_btn_summary.click(fn=gradio_summarize, inputs=[input_doc, slider_min, slider_max], outputs=[output_summary])
    clear_btn_summary.click(fn=lambda: ("", ""), inputs=None, outputs=[input_doc, output_summary])

    gr.HTML("<div class='footer-text'>Powered by <strong>Hugging Face Transformers</strong> • <strong>FastAPI</strong> • <strong>Gradio</strong><br/>Built with 💜 for advanced AI application prototyping.</div>")

# Mount Gradio into FastAPI
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    print("Starting SinhaJi AI Studio on http://localhost:7860")
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
