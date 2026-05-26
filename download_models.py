from transformers import pipeline

print("Pre-downloading Hugging Face models to cache...")

print("1/2 Loading Emotion Classification model (j-hartmann/emotion-english-distilroberta-base)...")
pipeline('text-classification', model='j-hartmann/emotion-english-distilroberta-base')

print("2/2 Loading Summarization model (t5-small)...")
pipeline('summarization', model='t5-small')

print("All models successfully cached!")
