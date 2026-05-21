# AI-Powered Content Summarizer

## Architecture

- User interacts with the Streamlit app (`app.py`)
- Input sources: direct text, uploaded PDF, or URL content
- Processing layer uses utility modules for text extraction, cleaning, and AI summarization
- AI model is loaded using Hugging Face Transformers (T5)
- NLP tools extract keywords, detect topics, and perform sentiment analysis
- SQLite stores summary history locally

## Data Flow

User → Streamlit UI → Input extractor (`utils/pdf_reader.py`, `utils/url_reader.py`, text input) → Cleaner (`utils/text_cleaner.py`) → AI summarizer (`models/summarizer_model.py`) → NLP tools (`utils/nlp_tools.py`) → Output display → SQLite history (`database/db.py`)

## Environment

Create a `.env` file in the repository root or the `summarizer_app` folder. The app automatically loads the root `.env` file when starting.

Example `.env` values:

```env
OPENAI_API_KEY=your_openai_api_key_here
HUGGINGFACE_API_KEY=your_huggingface_api_key_here
```

If `OPENAI_API_KEY` is provided, the app will use OpenAI for summarization and otherwise fall back to the local Hugging Face model.

## Run Locally

1. Create and activate a Python environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app from the project folder:

```bash
cd summarizer_app
streamlit run app.py
```

## Deployment

- Deploy directly on Streamlit Cloud by connecting this repository
- Use `streamlit run app.py` for local development
