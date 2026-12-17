"""Extract plain text from uploaded TXT, PDF, or DOCX resume files."""

from __future__ import annotations

import io
from pathlib import Path


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Extract plain text from uploaded file bytes based on extension.

    Supports `.txt`, `.md`, `.pdf`, and `.docx`.
    Raises ValueError for unsupported file formats or empty/unreadable payloads.
    """
    if not data:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()

    if ext in {".txt", ".md"}:
        try:
            return data.decode("utf-8").strip()
        except UnicodeDecodeError:
            return data.decode("latin-1", errors="ignore").strip()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        if not text:
            raise ValueError("Could not extract readable text from this PDF.")
        return text

    if ext == ".docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        text = "\n".join(parts).strip()
        if not text:
            raise ValueError("Could not extract readable text from this DOCX file.")
        return text

    raise ValueError(f"Unsupported file format '{ext or 'unknown'}'. Use .txt, .pdf, or .docx.")
