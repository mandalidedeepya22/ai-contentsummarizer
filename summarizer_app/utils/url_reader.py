import requests
from bs4 import BeautifulSoup

from utils.text_cleaner import clean_text


def extract_text_from_url(url: str) -> str:
    """Fetch an article URL and return cleaned page text."""
    try:
        response = requests.get(
            url,
            timeout=12,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36"
            },
        )
        response.raise_for_status()
    except Exception as error:
        raise RuntimeError(f"URL fetch failed: {error}")

    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "header", "footer", "nav", "aside", "form"]):
        element.decompose()

    article = soup.find("article")
    if article:
        text = " ".join(paragraph.get_text(separator=" ") for paragraph in article.find_all("p"))
    else:
        text = " ".join(paragraph.get_text(separator=" ") for paragraph in soup.find_all("p"))

    if not text.strip():
        text = soup.get_text(separator=" ")

    return clean_text(text)
