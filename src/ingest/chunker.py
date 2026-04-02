"""Phase B – Heading-aware chunking of FDA guidance corpus pages.

Strategy
--------
1. Concatenate all pages of a document, tracking per-page char offsets.
2. Detect FDA-style headings (Roman numerals, all-caps titles, dotted
   numbers, capital-letter sections, plain numbered sections).
3. Split the document text at heading boundaries; build a hierarchical
   ``section_path`` (e.g. "II. SCOPE > A. Definitions").
4. Any section that exceeds CHUNK_MAX is sub-split with LangChain's
   RecursiveCharacterTextSplitter (overlap ≈ 13 %).
5. Tiny fragments (< CHUNK_MIN) are merged with their neighbours or
   discarded so they don't pollute retrieval.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Tunables ────────────────────────────────────────────────────────────

CHUNK_TARGET = 1500
CHUNK_MAX = 3000
CHUNK_OVERLAP = 200  # ~13 % of target
CHUNK_MIN = 100

# ── Noise filter (common FDA repeated lines) ───────────────────────────

_NOISE_RE = re.compile(
    r"Contains Nonbinding Recommendations"
    r"|Draft.{0,5}Not for Implementation"
    r"|Guidance for Industry"
    r"|^\s*\d{1,3}\s*$"
    r"|^Page \d+"
    r"|Table of Contents"
    r"|U\.S\. Department of Health and Human Services"
    r"|Food and Drug Administration"
    r"|Center for .{5,60}$",
    re.IGNORECASE,
)

# ── Heading patterns (level, compiled regex) ───────────────────────────
# Level 0 → top-level   (Roman numerals, all-caps titles)
# Level 1 → mid-level   (dotted numbers, capital-letter items)
# Level 2 → sub-level   (plain numbered items)

_HEADING_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (0, re.compile(r"^([IVX]{1,5})\.\s{1,4}(\S.{2,120})$", re.M)),
    (0, re.compile(r"^([A-Z][A-Z][A-Z][A-Z \-,/&()]{6,100})$", re.M)),
    (1, re.compile(r"^(\d{1,2}(?:\.\d{1,2})+)\s{1,4}([A-Z]\S.{2,120})$", re.M)),
    (1, re.compile(r"^([A-Z])\.\s{1,4}([A-Z].{2,120})$", re.M)),
    (2, re.compile(r"^(\d{1,2})\.\s{1,4}([A-Z].{2,120})$", re.M)),
]

# ── Internal data holders ──────────────────────────────────────────────


class _Heading:
    __slots__ = ("offset", "level", "text")

    def __init__(self, offset: int, level: int, text: str) -> None:
        self.offset = offset
        self.level = level
        self.text = text


class _PageSpan:
    __slots__ = ("page_num", "char_start", "char_end")

    def __init__(self, page_num: int, char_start: int, char_end: int) -> None:
        self.page_num = page_num
        self.char_start = char_start
        self.char_end = char_end


# ── Helpers ─────────────────────────────────────────────────────────────


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _detect_headings(text: str) -> list[_Heading]:
    seen: set[int] = set()
    out: list[_Heading] = []
    for level, pat in _HEADING_PATTERNS:
        for m in pat.finditer(text):
            if _NOISE_RE.search(m.group(0)):
                continue
            off = m.start()
            if off in seen:
                continue
            seen.add(off)
            out.append(_Heading(off, level, m.group(0).strip()))
    out.sort(key=lambda h: h.offset)
    return out


def _concatenate_pages(
    pages: list[dict[str, Any]],
) -> tuple[str, list[_PageSpan]]:
    """Join page texts with ``\\n\\n`` separators and track char offsets."""
    parts: list[str] = []
    spans: list[_PageSpan] = []
    offset = 0
    for i, p in enumerate(pages):
        txt = p["page_text"]
        start = offset
        parts.append(txt)
        offset += len(txt)
        if i < len(pages) - 1:
            parts.append("\n\n")
            offset += 2
        spans.append(_PageSpan(p["page_num"], start, offset))
    return "".join(parts), spans


def _page_range(
    c_start: int, c_end: int, spans: list[_PageSpan],
) -> tuple[int, int]:
    """Map a character range back to (page_start, page_end)."""
    ps = spans[0].page_num
    pe = spans[-1].page_num
    for s in spans:
        if s.char_end > c_start:
            ps = s.page_num
            break
    for s in reversed(spans):
        if s.char_start < c_end:
            pe = s.page_num
            break
    return ps, pe


def _section_path(stack: list[_Heading]) -> str:
    return " > ".join(h.text for h in stack)


# ── Fallback splitter (module singleton) ───────────────────────────────

_fallback = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_TARGET,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
    strip_whitespace=True,
)

# ── Record builder ─────────────────────────────────────────────────────


def _make_record(
    meta: dict[str, Any],
    page_start: int,
    page_end: int,
    section_path: str,
    chunk_index: int,
    chunk_text: str,
) -> dict[str, Any]:
    anchor = chunk_text[:300]
    return {
        "stable_id": meta["stable_id"],
        "version_id": meta["version_id"],
        "source_filename": meta["source_filename"],
        "title": meta.get("title", ""),
        "published_date": meta.get("published_date", ""),
        "page_start": page_start,
        "page_end": page_end,
        "section_path": section_path,
        "chunk_index": chunk_index,
        "chunk_text": chunk_text,
        "anchor_text": anchor,
        "anchor_sha256": _sha256(anchor),
    }


# ── Public API ──────────────────────────────────────────────────────────


def chunk_document(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chunk a single document (all page records sharing one *stable_id*).

    Returns a list of chunk dicts ready for JSONL / Chroma ingestion.
    """
    if not pages:
        return []

    pages = sorted(pages, key=lambda p: p["page_num"])
    meta = pages[0]
    full_text, spans = _concatenate_pages(pages)
    headings = _detect_headings(full_text)

    # ── Build raw sections from heading boundaries ──────────────────
    Section = tuple[str, str, int, int]  # (path, text, char_start, char_end)
    raw_sections: list[Section] = []
    heading_stack: list[_Heading] = []

    if len(headings) >= 2:
        if headings[0].offset > 0:
            pre = full_text[: headings[0].offset]
            if pre.strip():
                raw_sections.append(("", pre, 0, headings[0].offset))

        for i, h in enumerate(headings):
            while heading_stack and heading_stack[-1].level >= h.level:
                heading_stack.pop()
            heading_stack.append(h)

            start = h.offset
            end = (
                headings[i + 1].offset
                if i + 1 < len(headings)
                else len(full_text)
            )
            raw_sections.append(
                (_section_path(heading_stack), full_text[start:end], start, end)
            )
    else:
        raw_sections = [("", full_text, 0, len(full_text))]

    # ── Merge tiny consecutive sections ─────────────────────────────
    merged: list[Section] = []
    for sec in raw_sections:
        path, text, s, e = sec
        if merged and len(merged[-1][1].strip()) < CHUNK_MIN:
            prev_path, prev_text, prev_s, _ = merged.pop()
            merged.append((prev_path or path, prev_text + text, prev_s, e))
        else:
            merged.append(sec)

    # ── Produce chunk records ───────────────────────────────────────
    chunks: list[dict[str, Any]] = []
    idx = 0

    for path, text, sec_s, sec_e in merged:
        stripped = text.strip()
        if len(stripped) < CHUNK_MIN:
            continue

        if len(stripped) <= CHUNK_MAX:
            ps, pe = _page_range(sec_s, sec_e, spans)
            chunks.append(_make_record(meta, ps, pe, path, idx, stripped))
            idx += 1
        else:
            sub_texts = _fallback.split_text(stripped)
            cursor = sec_s
            for st in sub_texts:
                st = st.strip()
                if len(st) < CHUNK_MIN:
                    continue
                pos = full_text.find(st[:80], max(cursor - CHUNK_OVERLAP, 0))
                if pos == -1:
                    pos = cursor
                c_end = min(pos + len(st), len(full_text))
                ps, pe = _page_range(pos, c_end, spans)
                chunks.append(_make_record(meta, ps, pe, path, idx, st))
                idx += 1
                cursor = c_end

    return chunks
