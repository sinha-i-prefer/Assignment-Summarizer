---
title: SinhaJi AI Creative Studio
emoji: 📝
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# 📝 SinhaJi AI Creative Studio

A high-performance web application powered by **HuggingFace Transformers**, a **FastAPI** backend, and a premium **Gradio** user interface.

## 🌟 Features

1. **📝 Document Summarizer** — Condenses long text into crisp summaries using T5-small.
2. **🔗 REST API** — Standard FastAPI endpoints at `/api/*` with Swagger docs at `/docs`.

## 🚀 Running Locally

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Start the server
python app.py
```

Open [http://localhost:7860](http://localhost:7860) for the UI and [http://localhost:7860/docs](http://localhost:7860/docs) for the API docs.
