import re


def clean_text(text: str) -> str:
    """Normalize whitespace and remove invisible characters from raw extracted text."""
    if not text:
        return ""

    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\u200b-\u200d]+", "", text)
    return text.strip()
