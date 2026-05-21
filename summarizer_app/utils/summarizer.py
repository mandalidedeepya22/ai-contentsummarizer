import os
from typing import Dict

import streamlit as st

from models.summarizer_model import summarize_text_chunks, summarize_with_openai


def summarize_document(text: str) -> Dict[str, any]:
    """Generate summary outputs from raw document text."""
    if os.getenv("OPENAI_API_KEY"):
        try:
            return summarize_with_openai(text)
        except Exception as error:
            st.warning(f"OpenAI summarization failed, falling back to local model: {error}")
    return summarize_text_chunks(text)
