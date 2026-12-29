"""Step 2 (input side): PDF / Word / text -> plain text."""
import os
from typing import List


def read_document(path: str) -> str:
    """Read a .pdf, .docx, .txt or .md file and return its plain text."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages).strip()
    if ext == ".docx":
        import docx
        d = docx.Document(path)
        parts: List[str] = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts).strip()
    if ext in (".txt", ".md", ".text", ""):
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    raise ValueError("Unsupported file type '%s' (use .pdf, .docx, .txt or .md)" % ext)


def load_sources(paths: List[str], extra_text: str = "") -> str:
    """Merge every resume file and any free text the user typed into one source string."""
    chunks = [read_document(p) for p in paths]
    if extra_text and extra_text.strip():
        chunks.append(extra_text.strip())
    return "\n\n".join(c for c in chunks if c)
