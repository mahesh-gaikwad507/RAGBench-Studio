"""Text extraction for PDF, DOCX and TXT. Page numbers are preserved (1-based).

Page-number provenance is recorded because it differs by format:
  pdf  -> "native"                 real page numbers
  docx -> "explicit_page_breaks"   approximate: only hard page breaks start a new page
  txt  -> "single_page" / "form_feed"
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

from .errors import UnreadableDocument


@dataclass
class ParsedPage:
    page_number: int
    text: str


@dataclass
class ParsedDocument:
    file_type: str
    pages: list[ParsedPage]
    page_number_source: str
    warnings: list[str] = field(default_factory=list)
    extraction_time_ms: float = 0.0


def parse_document(file_type: str, data: bytes) -> ParsedDocument:
    parsers = {"pdf": _parse_pdf, "docx": _parse_docx, "txt": _parse_txt}
    started = time.perf_counter()
    parsed = parsers[file_type](data)
    parsed.extraction_time_ms = round((time.perf_counter() - started) * 1000, 2)
    return parsed


def _parse_pdf(data: bytes) -> ParsedDocument:
    from pypdf import PdfReader

    warnings: list[str] = []
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise UnreadableDocument("PDF is password-protected.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                text = ""
                warnings.append(f"Page {number}: text extraction failed ({type(exc).__name__}).")
            pages.append(ParsedPage(number, text))
    except UnreadableDocument:
        raise
    except Exception as exc:
        raise UnreadableDocument(f"PDF could not be read ({type(exc).__name__}).") from exc
    if not pages:
        raise UnreadableDocument("PDF contains no pages.")
    return ParsedDocument("pdf", pages, "native", warnings)


_PAGE_BREAK = object()


def _paragraph_tokens(p) -> list:
    from docx.oxml.ns import qn

    tokens: list = []
    ppr = p.find(qn("w:pPr"))
    if ppr is not None:
        pbb = ppr.find(qn("w:pageBreakBefore"))
        if pbb is not None and pbb.get(qn("w:val")) not in ("0", "false"):
            tokens.append(_PAGE_BREAK)
    buf: list[str] = []
    for el in p.iter():
        if el.tag == qn("w:t"):
            buf.append(el.text or "")
        elif el.tag == qn("w:tab") and el.getparent().tag == qn("w:r"):
            buf.append("\t")
        elif el.tag == qn("w:br"):
            if el.get(qn("w:type")) == "page":
                tokens.append("".join(buf))
                buf = []
                tokens.append(_PAGE_BREAK)
            else:
                buf.append("\n")
    tokens.append("".join(buf))
    return tokens


def _table_lines(table) -> list[str]:
    lines = []
    for row in table.rows:
        seen, cells = set(), []
        for cell in row.cells:
            if id(cell._tc) in seen:  # merged cells repeat
                continue
            seen.add(id(cell._tc))
            cells.append(cell.text.strip())
        line = " | ".join(c for c in cells if c)
        if line:
            lines.append(line)
    return lines


def _parse_docx(data: bytes) -> ParsedDocument:
    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.table import Table

        doc = Document(io.BytesIO(data))
        pages: list[list[str]] = [[]]
        for child in doc.element.body.iterchildren():
            if child.tag == qn("w:p"):
                for tok in _paragraph_tokens(child):
                    if tok is _PAGE_BREAK:
                        pages.append([])
                    else:
                        pages[-1].append(tok)
            elif child.tag == qn("w:tbl"):
                pages[-1].extend(_table_lines(Table(child, doc)))
    except Exception as exc:
        raise UnreadableDocument(f"DOCX could not be read ({type(exc).__name__}).") from exc
    texts = ["\n".join(lines) for lines in pages]
    while len(texts) > 1 and not texts[-1].strip():
        texts.pop()
    parsed = [ParsedPage(i, t) for i, t in enumerate(texts, start=1)]
    return ParsedDocument("docx", parsed, "explicit_page_breaks")


def _parse_txt(data: bytes) -> ParsedDocument:
    warnings: list[str] = []
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
        warnings.append("File is not UTF-8; decoded as Windows-1252. Some characters may be wrong.")
    chunks = text.split("\f")
    source = "form_feed" if len(chunks) > 1 else "single_page"
    return ParsedDocument("txt", [ParsedPage(i, c) for i, c in enumerate(chunks, 1)], source, warnings)
