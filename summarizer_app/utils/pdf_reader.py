import pdfplumber

from utils.text_cleaner import clean_text


def extract_text_from_pdf(uploaded_file) -> str:
    """Extract and clean text from a PDF upload object."""
    try:
        uploaded_file.seek(0)
        with pdfplumber.open(uploaded_file) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        raw_text = "\n\n".join(page for page in pages if page)
        return clean_text(raw_text)
    except Exception as error:
        raise RuntimeError(f"PDF extraction failed: {error}")
