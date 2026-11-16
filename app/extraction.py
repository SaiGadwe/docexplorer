"""Text extraction — PDF via pdfplumber, DOCX via python-docx."""
import json
import logging

logger = logging.getLogger(__name__)


def _extract_pdf(path):
    import pdfplumber
    pages = []
    with pdfplumber.open(path) as pdf:
        total = len(pdf.pages)
        for i, p in enumerate(pdf.pages, 1):
            pages.append({"page": i, "text": (p.extract_text() or "").strip()})
    full = "\n\n".join(p["text"] for p in pages if p["text"])
    return {"pages": pages, "full_text": full,
            "page_count": total, "word_count": len(full.split())}


def _extract_docx(path):
    from docx import Document as D
    doc = D(path)
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                parts.append(row_text)
    full = "\n\n".join(parts)
    wc   = len(full.split())
    return {"pages": [{"page": 1, "text": full}], "full_text": full,
            "page_count": max(1, round(wc / 250)), "word_count": wc}


def extract(document):
    """Extract text from a Document instance. Returns True on success."""
    from .models import DocumentText, Document as Doc
    document.status = Doc.STATUS_PROCESSING
    document.save(update_fields=['status'])
    try:
        path = document.file.path
        result = _extract_pdf(path) if document.file_type == Doc.TYPE_PDF else _extract_docx(path)

        DocumentText.objects.update_or_create(
            document=document,
            defaults={
                "full_text":  result["full_text"],
                "pages_json": json.dumps(result["pages"], ensure_ascii=False),
                "word_count": result["word_count"],
            },
        )
        document.page_count = result["page_count"]
        document.status     = Doc.STATUS_READY
        document.save(update_fields=['page_count', 'status'])
        return True
    except Exception as e:
        logger.error("Extraction failed pk=%s: %s", document.pk, e, exc_info=True)
        document.status = Doc.STATUS_FAILED
        document.save(update_fields=['status'])
        return False
