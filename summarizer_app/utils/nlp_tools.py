import re
from collections import Counter
from typing import List

import streamlit as st
from transformers import pipeline

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "have", "has", "was", "were",
    "will", "shall", "there", "their", "about", "which", "when", "you", "your", "its", "can",
    "not", "use", "used", "using", "also", "more", "than", "these", "one", "all", "any",
    "but", "what", "how", "our", "who", "may",
}


def clean_words(text: str) -> List[str]:
    """Extract lowercase words and remove stopwords."""
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [token for token in tokens if token not in STOPWORDS]


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """Return the top keywords from text using frequency analysis."""
    if not text:
        return []
    words = clean_words(text)
    counts = Counter(words)
    return [keyword for keyword, _ in counts.most_common(top_n)]


def detect_topics(text: str, top_n: int = 5) -> List[str]:
    """Detect topic phrases or keywords from the input text."""
    keywords = extract_keywords(text, top_n=top_n * 2)
    topics = []
    for keyword in keywords:
        if len(topics) >= top_n:
            break
        if keyword not in topics:
            topics.append(keyword)
    return topics


def summarize_to_bullets(summary: str, max_points: int = 6) -> List[str]:
    """Turn summary text into clean bullet points."""
    if not summary:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", summary)
    bullets = [sentence.strip(" .") for sentence in sentences if len(sentence.strip()) > 20]
    return [f"• {point}" for point in bullets[:max_points]]


@st.cache_resource
def _load_sentiment_pipeline():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")


def analyze_sentiment(text: str) -> str:
    """Return sentiment label and score for text."""
    if not text:
        return "No content"
    try:
        analyzer = _load_sentiment_pipeline()
        result = analyzer(text[:512])[0]
        return f"{result['label']} ({result['score']:.2f})"
    except Exception:
        return "Unavailable"


@st.cache_resource
def _load_qa_pipeline():
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")


def answer_question(question: str, context: str) -> str:
    """Answer a user question from the document context."""
    if not question or not context:
        return "No context available."
    try:
        qa = _load_qa_pipeline()
        result = qa(question=question, context=context[:3000])
        answer = result.get("answer", "No answer found.")
        return answer.strip()
    except Exception:
        return "Unable to answer this question at the moment."
