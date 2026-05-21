import json
import os
import re
from typing import List, Tuple

import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    import openai
except ImportError:
    openai = None

MODEL_NAME = "t5-small"
OPENAI_MODEL = "gpt-3.5-turbo"


@st.cache_resource
def load_summarization_model(model_name: str = MODEL_NAME) -> Tuple[AutoModelForSeq2SeqLM, AutoTokenizer]:
    """Load the transformer model and tokenizer once per session."""
    hf_token = os.getenv("HUGGINGFACE_API_KEY")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=hf_token or None)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return model, tokenizer


def _chunk_text(text: str, max_words: int = 350, overlap: int = 50) -> List[str]:
    """Split long text into overlapping chunks for summarization."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += max_words - overlap
    return chunks


def _generate_summary(model, tokenizer, text: str, prefix: str = "summarize: ", max_input_tokens: int = 512, max_output_tokens: int = 180) -> str:
    """Generate a summary for a single text chunk."""
    input_text = prefix + text
    inputs = tokenizer.encode(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    outputs = model.generate(
        inputs,
        max_length=max_output_tokens,
        min_length=40,
        length_penalty=2.0,
        num_beams=3,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)


def _parse_openai_json(raw_text: str) -> dict:
    """Extract and parse JSON from an OpenAI response."""
    raw_text = raw_text.strip()
    json_start = raw_text.find("{")
    json_end = raw_text.rfind("}")
    if json_start >= 0 and json_end >= 0:
        raw_text = raw_text[json_start : json_end + 1]
    return json.loads(raw_text)


def summarize_with_openai(raw_text: str) -> dict:
    """Generate a structured summary using OpenAI if an API key is available."""
    if not openai:
        raise RuntimeError("OpenAI package is not installed.")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    openai.api_key = api_key
    document = raw_text.strip()
    if len(document) > 15000:
        document = document[:15000].rsplit(" ", 1)[0] + "\n\n[TRUNCATED]"

    prompt = (
        "You are a helpful document summarization assistant. "
        "Given the text delimited by triple backticks, return only valid JSON with the keys "
        '"short_summary", "detailed_summary", "bullet_points", and "key_takeaways". '
        "bullet_points and key_takeaways should be arrays of concise strings. "
        "Do not add any additional commentary or markdown formatting.\n\n"
        f"Text:\n```{document}```"
    )
    response = openai.ChatCompletion.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "You summarize content into structured JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=700,
    )

    text_response = response.choices[0].message.content
    summary_payload = _parse_openai_json(text_response)

    return {
        "short_summary": summary_payload.get("short_summary", ""),
        "detailed_summary": summary_payload.get("detailed_summary", ""),
        "bullet_points": summary_payload.get("bullet_points", []),
        "key_takeaways": summary_payload.get("key_takeaways", []),
    }


def summarize_text_chunks(raw_text: str) -> dict:
    """Create a short summary, detailed summary, bullets, and takeaways from raw text."""
    if not raw_text:
        return {
            "short_summary": "",
            "detailed_summary": "",
            "bullet_points": [],
            "key_takeaways": [],
        }

    model, tokenizer = load_summarization_model()
    text = raw_text.strip()
    chunks = _chunk_text(text)
    chunk_summaries = [
        _generate_summary(model, tokenizer, chunk, max_output_tokens=150)
        for chunk in chunks
    ]

    merged_summary = " ".join(chunk_summaries)
    final_summary = _generate_summary(model, tokenizer, merged_summary, max_output_tokens=250)
    detailed_summary = _generate_summary(model, tokenizer, text, max_output_tokens=280)

    bullets = re.split(r"(?<=[.?!])\s+", detailed_summary)
    bullet_points = [f"• {item.strip()}" for item in bullets if len(item.strip()) > 30][:8]
    key_takeaways = [line for line in bullet_points[:5]]

    return {
        "short_summary": final_summary,
        "detailed_summary": detailed_summary,
        "bullet_points": bullet_points,
        "key_takeaways": key_takeaways,
    }
