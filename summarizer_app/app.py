import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda *args, **kwargs: None
from fpdf import FPDF

env_path = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(env_path)

from database.db import HistoryDB
from utils.pdf_reader import extract_text_from_pdf
from utils.text_cleaner import clean_text
from utils.url_reader import extract_text_from_url


def set_page_config() -> None:
    st.set_page_config(
        page_title="AI Content Summarizer",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        .summary-card {border: 1px solid var(--border-color); padding: 18px; border-radius: 16px; margin-bottom: 18px; background: var(--card-background-color);}
        .summary-card h3 {margin-top: 0;}
        .copy-button {background-color: #2563eb; color: white; border: none; padding: 10px 14px; border-radius: 8px; cursor: pointer;}
        .copy-button:hover {opacity: 0.9;}
        .streamlit-expanderHeader {font-weight: 600;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    if "history_selected" not in st.session_state:
        st.session_state.history_selected = None
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "question_answer" not in st.session_state:
        st.session_state.question_answer = ""
    if "url_content" not in st.session_state:
        st.session_state.url_content = ""
    if "url_value" not in st.session_state:
        st.session_state.url_value = ""


def create_pdf_bytes(summary_text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=11)
    for line in summary_text.split("\n"):
        pdf.multi_cell(0, 7, line)
    return pdf.output(dest="S").encode("latin-1")


def display_summary_section(title: str, content: str) -> None:
    st.markdown(f"<div class='summary-card'><h3>{title}</h3><p>{content}</p></div>", unsafe_allow_html=True)


def display_list_section(title: str, items: list) -> None:
    with st.expander(title, expanded=True):
        if items:
            for item in items:
                st.write(item)
        else:
            st.info("No items to display.")


def build_download_buttons(summary_text: str) -> None:
    st.download_button("Download summary as TXT", summary_text, file_name="summary.txt", mime="text/plain")
    pdf_data = create_pdf_bytes(summary_text)
    st.download_button("Download summary as PDF", pdf_data, file_name="summary.pdf", mime="application/pdf")


def copy_to_clipboard(text: str, label: str = "Copy to clipboard") -> None:
    escaped = json.dumps(text)
    st.markdown(
        f"""
        <button onclick='navigator.clipboard.writeText({escaped})' style='margin-top:12px;padding:10px 14px;border:none;border-radius:8px;background:#2563eb;color:#fff;cursor:pointer;'>
            {label}
        </button>
        """,
        unsafe_allow_html=True,
    )


def add_to_history(db: HistoryDB, source_type: str, source_value: str, raw_text: str, result: dict, keywords: list, topics: list, sentiment: str) -> None:
    db.add_entry(
        source_type=source_type,
        source_value=source_value,
        raw_text=raw_text,
        summary_short=result["short_summary"],
        summary_detailed=result["detailed_summary"],
        bullets=result["bullet_points"],
        takeaways=result["key_takeaways"],
        keywords=keywords,
        topics=topics,
        sentiment=sentiment,
    )


def get_history(db: HistoryDB):
    return db.fetch_history(limit=25)


def load_history_entry(db: HistoryDB, entry_id: int):
    row = db.get_entry(entry_id)
    if not row:
        return None
    return {
        "content": row["raw_text"],
        "result": {
            "short_summary": row["summary_short"],
            "detailed_summary": row["summary_detailed"],
            "bullet_points": json.loads(row["bullets"] or "[]"),
            "key_takeaways": json.loads(row["takeaways"] or "[]"),
        },
        "keywords": json.loads(row["keywords"] or "[]"),
        "topics": json.loads(row["topics"] or "[]"),
        "sentiment": row["sentiment"],
        "source_type": row["source_type"],
        "source_value": row["source_value"],
        "created_at": row["created_at"],
    }


def render_history_sidebar(db: HistoryDB):
    st.sidebar.header("History")
    history = get_history(db)
    if history:
        options = [f"{row['id']}: {row['source_type']} ({row['created_at'][:19]})" for row in history]
        selection = st.sidebar.selectbox("Select a saved summary", options=options, key="history_selection")
        selected_id = int(selection.split(":", 1)[0])
        st.session_state.history_selected = selected_id
        if st.sidebar.button("Load selected summary"):
            st.session_state.last_result = load_history_entry(db, selected_id)
        if st.sidebar.button("Delete selected history"):
            db.delete_entry(selected_id)
            st.sidebar.success("Deleted selected entry.")
            st.experimental_rerun()
    else:
        st.sidebar.info("No saved summaries yet.")

    if st.sidebar.button("Clear all history"):
        db.clear_history()
        st.sidebar.success("History cleared.")
        st.experimental_rerun()


def app():
    set_page_config()
    apply_custom_css()
    initialize_state()

    db_path = os.path.join(os.path.dirname(__file__), "summarizer_history.db")
    db = HistoryDB(db_path=db_path)

    st.title("AI-Powered Content Summarizer")
    st.caption(
        "OpenAI summarization will be used if OPENAI_API_KEY is configured in .env; otherwise the app falls back to local model summarization."
    )
    st.write(
        "Upload text, PDF, or a URL and generate intelligent summaries, insights, and document Q&A using Hugging Face AI."
    )

    with st.sidebar:
        render_history_sidebar(db)
        st.markdown("---")
        dark_mode = st.checkbox("Enable dark-style UI", value=False)
        if dark_mode:
            st.markdown(
                "<style>body {background-color: #0b1120; color: #f8fafc;} .stApp {background-color: #0b1120; color: #f8fafc;}</style>",
                unsafe_allow_html=True,
            )
        st.markdown("---")
        st.write("**Quick tips:**")
        st.write("- Paste long text or upload a PDF.")
        st.write("- Use URL input for articles.")
        st.write("- Ask questions about the document after summarizing.")

    input_method = st.radio("Select input method", ["Text", "PDF", "URL"])
    user_input = ""
    source_value = ""

    if input_method == "Text":
        user_input = st.text_area("Paste your content here", height=260)
        source_value = "direct_text"
    elif input_method == "PDF":
        uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
        if uploaded_file is not None:
            try:
                user_input = extract_text_from_pdf(uploaded_file)
                source_value = uploaded_file.name
                st.success("PDF text extracted successfully.")
            except Exception as error:
                st.error(str(error))
    else:
        url = st.text_input("Enter article URL", key="input_url")
        if st.button("Fetch article", key="fetch_article"):
            try:
                extracted = extract_text_from_url(url)
                st.session_state.url_content = extracted
                st.session_state.url_value = url
                st.success("Article content loaded.")
            except Exception as error:
                st.error(str(error))
        user_input = st.session_state.url_content
        source_value = st.session_state.url_value or url

    if st.button("Summarize content", key="summarize_button"):
        if not user_input:
            st.warning("Please provide text, upload a PDF, or enter a valid URL.")
        else:
            with st.spinner("Analyzing content and generating summaries..."):
                cleaned_text = clean_text(user_input)
                # Lazy imports to avoid heavy modules loading at import-time
                from utils.summarizer import summarize_document
                from utils.nlp_tools import (
                    analyze_sentiment,
                    detect_topics,
                    extract_keywords,
                )

                result = summarize_document(cleaned_text)
                keywords = extract_keywords(cleaned_text)
                topics = detect_topics(cleaned_text)
                sentiment = analyze_sentiment(cleaned_text)
                st.session_state.last_result = {
                    "content": cleaned_text,
                    "result": result,
                    "keywords": keywords,
                    "topics": topics,
                    "sentiment": sentiment,
                    "source_type": input_method,
                    "source_value": source_value,
                    "created_at": datetime.utcnow().isoformat(),
                }
                add_to_history(
                    db,
                    source_type=input_method,
                    source_value=source_value,
                    raw_text=cleaned_text,
                    result=result,
                    keywords=keywords,
                    topics=topics,
                    sentiment=sentiment,
                )
                st.success("Summary generated and saved to history.")

    if st.session_state.history_selected and not st.session_state.last_result:
        stored = load_history_entry(db, st.session_state.history_selected)
        if stored:
            st.session_state.last_result = stored

    if st.session_state.last_result:
        summary = st.session_state.last_result
        st.markdown("---")
        st.subheader("Summary Results")

        left, right = st.columns([3, 1])
        with left:
            display_summary_section("Short Summary", summary["result"]["short_summary"])
            with st.expander("Detailed Summary", expanded=True):
                st.write(summary["result"]["detailed_summary"])
            display_list_section("Bullet Point Summary", summary["result"]["bullet_points"])
            display_list_section("Key Takeaways", summary["result"]["key_takeaways"])

        with right:
            st.markdown("### Insights")
            st.write(f"**Source:** {summary['source_type']} {summary.get('source_value', '')}")
            st.write(f"**Sentiment:** {summary['sentiment']}")
            st.write("**Keywords:**")
            st.write(", ".join(summary["keywords"]) if summary["keywords"] else "No keywords found.")
            st.write("**Topics:**")
            st.write(", ".join(summary["topics"]) if summary["topics"] else "No topics detected.")
            build_download_buttons(summary["result"]["detailed_summary"])
            copy_to_clipboard(summary["result"]["short_summary"], label="Copy short summary")

        st.markdown("---")
        with st.expander("Chat with this document", expanded=False):
            question = st.text_input("Ask a question about the document:", key="doc_question")
            if st.button("Get answer", key="ask_button"):
                from utils.nlp_tools import answer_question
                st.session_state.question_answer = answer_question(question, summary["content"])
            if st.session_state.question_answer:
                st.markdown("**Answer:**")
                st.write(st.session_state.question_answer)


app()
