"""Stage 3 - Read a PDF and extract text page by page."""
from pypdf import PdfReader


def load_pdf(path):
    """Return a list of {"page": number, "text": text} for every page that has text."""
    try:
        reader = PdfReader(path)
    except Exception as e:
        raise ValueError(f"Could not read the PDF: {e}")

    if reader.is_encrypted:
        raise ValueError("This PDF is password protected.")

    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"page": i + 1, "text": text})

    if len(pages) == 0:
        raise ValueError("No text found. The PDF may be a scanned image.")
    return pages
