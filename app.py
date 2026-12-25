import re
import streamlit as st
import numpy as np
import networkx as nx
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(page_title="AI Article Summarizer", page_icon="📰", layout="wide")
st.title("📰 AI Article Summarizer")
st.write("Paste a news article and generate a concise summary using NLP.")

MODEL_DIR = "saved_models/distilbart_summarizer"

def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\\s+", text.strip())
    return [s.strip() for s in sentences if len(s.strip().split()) > 3]

def textrank_summarize(text, num_sentences=3):
    sentences = split_sentences(text)
    if not sentences:
        return "Please enter a valid article."
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, 0)
    graph = nx.from_numpy_array(similarity)
    scores = nx.pagerank(graph, max_iter=100)
    best = sorted(sorted(scores, key=scores.get, reverse=True)[:num_sentences])
    return " ".join(sentences[i] for i in best)

@st.cache_resource
def load_bart():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

def bart_summarize(text, tokenizer, model, device):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.inference_mode():
        ids = model.generate(
            **inputs, max_length=130, min_length=30,
            num_beams=2, length_penalty=2.0, early_stopping=True
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)

article = st.text_area("Enter your article", height=280, placeholder="Paste the article here...")
method = st.selectbox("Choose summarization method", ["DistilBART (Abstractive)", "TextRank (Extractive)"])

if st.button("Summarize", type="primary"):
    if not article.strip():
        st.warning("Please enter an article first.")
    else:
        with st.spinner("Generating summary..."):
            if method.startswith("TextRank"):
                summary = textrank_summarize(article)
            else:
                try:
                    tokenizer, model, device = load_bart()
                    summary = bart_summarize(article, tokenizer, model, device)
                except Exception as error:
                    st.error("Could not load the saved model. Make sure the model folder exists.")
                    st.exception(error)
                    summary = None
        if summary:
            col1, col2 = st.columns(2)
            col1.metric("Original words", len(article.split()))
            col2.metric("Summary words", len(summary.split()))
            st.subheader("Generated Summary")
            st.success(summary)
