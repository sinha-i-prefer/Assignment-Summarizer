from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Singleton class to lazily load and cache models
class AIPipelines:
    _summarizer_model = None
    _summarizer_tokenizer = None

    @classmethod
    def get_summarizer(cls):
        if cls._summarizer_model is None:
            print("Loading Summarization Model (t5-small)...")
            cls._summarizer_tokenizer = AutoTokenizer.from_pretrained("t5-small")
            cls._summarizer_model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
            cls._summarizer_model.eval()
            print("Summarization model loaded successfully!")
        return cls._summarizer_model, cls._summarizer_tokenizer

# Initialize FastAPI App
app = FastAPI(
    title="SinhaJi AI Creative Studio API",
    description="Backend API powered by Hugging Face Transformers for Text Summarization.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- Request/Response Schemas -----------------

class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=20, example="Transformers is a library by HuggingFace that provides state-of-the-art natural language processing models. It allows developers to easily integrate models like BERT, GPT, and T5 into their applications. With transformers, you can do sentiment analysis, text generation, translation, and much more in just a few lines of code.")
    max_length: int = Field(50, ge=10, le=150)
    min_length: int = Field(10, ge=5, le=50)

class SummarizeResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int

# ----------------- API Endpoints -----------------

@app.get("/health")
def health_check():
    """Health check endpoint to inspect the status of loaded AI models."""
    return {
        "status": "healthy",
        "models_loaded": {
            "summarizer": AIPipelines._summarizer_model is not None
        }
    }

@app.post("/api/summarize", response_model=SummarizeResponse)
def summarize_text(request: SummarizeRequest):
    """Generate a clean summary of a long paragraph of text using T5."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        model, tokenizer = AIPipelines.get_summarizer()
        max_len = max(request.max_length, request.min_length + 5)

        # T5 requires a task prefix
        input_text = f"summarize: {request.text}"
        inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        
        outputs = model.generate(
            **inputs,
            max_length=max_len,
            min_length=request.min_length,
            do_sample=False,
            num_beams=4,
            length_penalty=2.0,
        )
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

        return SummarizeResponse(
            summary=summary,
            original_length=len(request.text),
            summary_length=len(summary)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summarization failed: {str(e)}")
