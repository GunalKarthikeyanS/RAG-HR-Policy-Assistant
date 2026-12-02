"""Turn a PDF handbook into searchable chunks that remember their section and page.

Headings are detected from the PDF's own formatting: lines in a larger or bold font
than the body text are treated as headings, so every chunk knows which section it
belongs to (e.g. "On the Job > Work Schedules /Flexible Arrangements > Procedure").
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from pypdf import PdfReader


@dataclass
class Chunk:
    id: str
    text: str
    section: str          # heading path, e.g. "On the Job > Telecommuting"
    page: int             # page where the chunk starts (1 for web pages)
    pages: list[int] = field(default_factory=list)
    source: str = ""      # file name or URL

    def cite(self) -> str:
        if self.source.startswith("http"):
            return f"{self.section} ({self.source})"
        return f"{self.section} (p. {self.page})"


# ---------- 1. read styled lines from the PDF ----------
def _styled_lines(reader: PdfReader):
    """Yields (page_no, size, bold, text) for every visual line in the PDF."""
    for page_no, page in enumerate(reader.pages, start=1):
        runs = []

        def visit(text, cm, tm, font_dict, font_size):
            if not text.strip():
                return
            scale = abs(tm[3]) or abs(tm[0]) or 1
            size = round(font_size * scale * (abs(cm[3]) or 1), 1)
            font = str((font_dict or {}).get("/BaseFont", "")) if font_dict else ""
            y = round(tm[5] * (abs(cm[3]) or 1) + cm[5], 1)
            for part in text.split("\n"):
                if part.strip():
                    runs.append((y, size, "bold" in font.lower(), part.strip()))

        page.extract_text(visitor_text=visit)

        # merge runs that sit on the same line
        line = None
        for y, size, bold, text in runs:
            if line and abs(line[0] - y) < 1.5:
                line[3].append(text)
                line[1] = max(line[1], size)
                line[2] = line[2] and bold
            else:
                if line:
                    yield page_no, line[1], line[2], " ".join(line[3])
                line = [y, size, bold, [text]]
        if line:
            yield page_no, line[1], line[2], " ".join(line[3])


# ---------- 2. classify lines as heading / body / page furniture ----------
def _is_heading(size, bold, text, body_size):
    words = text.split()
    if not words or len(words) > 12 or text.endswith((".", ",", ";", ":")):
        return False
    if text.startswith(("•", "-", "–")) or re.match(r"^(\d+|[a-z])[.)]\s", text):
        return False
    return size >= body_size + 2 or (bold and size >= body_size)


def _sections(reader: PdfReader):
    lines = list(_styled_lines(reader))
    body_size = Counter(round(s) for _, s, b, _ in lines if not b).most_common(1)[0][0]

    # page headers/footers repeat on many pages, e.g. "15 YU EMPLOYEE HANDBOOK"
    norm = lambda t: re.sub(r"\d+", "", t).strip().lower()
    repeats = Counter(norm(t) for _, _, _, t in lines)
    n_pages = len(reader.pages)
    furniture = {k for k, v in repeats.items() if v >= max(3, n_pages // 3)}

    levels = sorted({round(s) for p, s, b, t in lines
                     if _is_heading(s, b, t, body_size) and norm(t) not in furniture},
                    reverse=True)           # biggest font = top level
    path: dict[int, str] = {}
    current = {"path": "", "page": 1, "pages": set(), "lines": []}
    sections, pending = [], []          # pending = heading lines seen since the last body line

    def level_of(size, bold):
        if size < body_size + 2 and bold:            # bold body-size headings are the lowest level
            return len(levels)
        return levels.index(round(size)) if round(size) in levels else len(levels)

    def add_body(page_no, text):
        if not current["lines"]:
            current["page"] = page_no
        current["pages"].add(page_no)
        current["lines"].append(text)
        current.setdefault("line_pages", []).append(page_no)

    def flush_pending():
        nonlocal path, current
        if len(pending) >= 3:                         # 3+ "headings" in a row = a styled table
            for page_no, _, text in pending:
                add_body(page_no, text)
        else:
            merged = []
            for page_no, level, text in pending:      # a heading wrapped onto two lines
                if merged and merged[-1][1] == level and merged[-1][0] == page_no:
                    merged[-1] = (page_no, level, merged[-1][2] + " " + text)
                else:
                    merged.append((page_no, level, text))
            for page_no, level, text in merged:
                if current["lines"]:
                    sections.append(current)
                path = {k: v for k, v in path.items() if k < level}
                path[level] = text
                current = {"path": " > ".join(path[k] for k in sorted(path)),
                           "page": page_no, "pages": set(), "lines": []}
        pending.clear()

    nav, nav_heads = False, []      # inside a table of contents / index page
    for page_no, size, bold, text in lines:
        if norm(text) in furniture:
            continue
        # A "Table of Contents" / "Index" heading starts navigation pages: skip their entries
        # (they are not policy text, and the heading must not become every later section's parent)
        # until real body text appears again (a long, non-heading line).
        if re.fullmatch(r"(table of )?contents|index", text.strip(), re.I):
            nav, nav_heads = True, []
            pending.clear()
            continue
        if nav:
            if _is_heading(size, bold, text, body_size):
                nav_heads.append((page_no, level_of(size, bold), text))
                continue
            if (len(re.findall(r"[A-Za-z]{2,}", text)) < 10              # short line
                    or re.search(r"(\.\s?){4,}", text)                     # dotted leaders
                    or re.match(r"^([ivxlc]+|[A-Za-z]|\d+)\.\s", text)):  # numbered entry
                continue
            nav = False
            # headings on the same page as the first body line belong to the real content
            pending.extend(h for h in nav_heads[-3:] if h[0] == page_no)

        # table of contents ("Vacation . . . . 22"), index ("Vacation · 22") and index letters ("V")
        if re.search(r"(\.\s?){4,}|·\s*[\d\s]+$", text) or re.fullmatch(r"[A-Z]", text):
            pending.clear()
            continue
        if _is_heading(size, bold, text, body_size):
            pending.append((page_no, level_of(size, bold), text))
            continue
        if pending:
            flush_pending()
        add_body(page_no, text)
    if pending:
        flush_pending()
    if current["lines"]:
        sections.append(current)

    # A "heading" followed by only a few words is really a styled table row
    # (e.g. the holiday table): fold it back into the section before it.
    merged = []
    for sec in sections:
        words = sum(len(l.split()) for l in sec["lines"])
        prev_last = max(merged[-1]["pages"] or {merged[-1]["page"]}) if merged else 0
        if merged and words <= 10 and sec["page"] - prev_last <= 1:
            merged[-1]["lines"] += [sec["path"].split(" > ")[-1]] + sec["lines"]
            merged[-1]["line_pages"] += [sec["page"]] + sec["line_pages"]
            merged[-1]["pages"] |= sec["pages"]
        else:
            merged.append(sec)
    return merged


# ---------- 3. split sections into chunks ----------
def _join(lines, line_pages):
    """Re-join wrapped lines into paragraphs (bullets and numbered items start a new line).
    Returns the text and, for every character, the page it came from."""
    text, pages = "", []
    for line, page in zip(lines, line_pages):
        line = re.sub(r"\s+", " ", line).strip()
        new_item = line.startswith("•") or re.match(r"^(\d+|[a-z])[.)]\s", line)
        if not text:
            sep = ""
        elif new_item:
            sep = "\n"
        elif text.endswith("-"):
            text, pages, sep = text[:-1], pages[:-1], ""
        else:
            sep = " "
        text += sep + line
        pages += [page] * (len(sep) + len(line))
    return text, pages


def _split(text, max_words=220):
    """Split at sentence boundaries into pieces of at most max_words, repeating the last
    sentence of each piece at the start of the next. Returns (piece, start_offset) pairs."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+?(?:[.!?](?=\s)|$)", text, re.M)]
    spans = [(a, b) for a, b in spans if text[a:b].strip()]
    pieces, cur = [], []
    for span in spans:
        words = lambda sp: len(text[sp[0]:sp[1]].split())
        if cur and sum(words(x) for x in cur) + words(span) > max_words:
            pieces.append(cur)
            cur = cur[-1:]
        cur.append(span)
    if cur:
        pieces.append(cur)
    out = []
    for piece in pieces:
        start, end = piece[0][0], piece[-1][1]
        out.append((re.sub(r"\s*\n\s*", " ", text[start:end]).strip(), start, end))
    return out


def _chunks_from_sections(sections, source: str, max_words: int) -> list[Chunk]:
    chunks = []
    for s in sections:
        if re.search(r"(^|> )(table of contents|contents|index)$", s["path"], re.I):
            continue                                    # navigation pages, not policy text
        body, char_pages = _join(s["lines"], s["line_pages"])
        for piece, start, end in _split(body, max_words):
            pages = sorted(set(char_pages[start:end])) or [s["page"]]
            chunks.append(Chunk(id=f"c{len(chunks):04d}", text=piece, section=s["path"] or "Untitled",
                                page=char_pages[start] if char_pages else s["page"], pages=pages,
                                source=source))
    return chunks


def _page_sections(reader: PdfReader) -> list[dict]:
    """Fallback without heading detection: one section per page."""
    out = []
    for n, page in enumerate(reader.pages, start=1):
        lines = [l.strip() for l in (page.extract_text() or "").splitlines() if l.strip()]
        if lines:
            out.append({"path": f"Page {n}", "page": n, "pages": {n}, "lines": lines,
                        "line_pages": [n] * len(lines)})
    return out


class NoTextError(ValueError):
    """The PDF has (almost) no text layer, e.g. a scanned document."""


def load_pdf(path: str, max_words: int = 220) -> list[Chunk]:
    reader = PdfReader(path)
    source = str(path).replace("\\", "/").split("/")[-1]
    total_words = sum(len((p.extract_text() or "").split()) for p in reader.pages)
    if total_words < 20 * len(reader.pages):
        raise NoTextError("This PDF has almost no selectable text (it may be scanned). "
                          "Please upload a text-based PDF.")
    chunks = _chunks_from_sections(_sections(reader), source, max_words)
    # Safety net: if heading detection lost a large part of the text (an unusual layout),
    # fall back to simple page-by-page passages so nothing is silently missing.
    kept = sum(len(c.text.split()) for c in chunks)
    if kept < 0.6 * total_words:
        chunks = _chunks_from_sections(_page_sections(reader), source, max_words)
    return chunks


# ---------- 4. web pages ----------
_SKIP_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form",
              "button", "svg", "iframe"]


def load_html(html: str, url: str, max_words: int = 220) -> list[Chunk]:
    """Main text of a web page, split into sections by its <h1>-<h4> headings."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_SKIP_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    title = soup.title.get_text(" ", strip=True) if soup.title else url

    sections, path = [], {}
    current = {"path": title, "page": 1, "pages": {1}, "lines": [], "line_pages": []}
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr", "dt", "dd", "pre"]):
        if el.find_parent(["li", "tr", "dd"]) and el.name in ("p", "li"):
            continue                                    # already included via its parent item
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
        if not text:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            if current["lines"]:
                sections.append(current)
            level = int(el.name[1])
            path = {k: v for k, v in path.items() if k < level}
            path[level] = text
            current = {"path": " > ".join(path[k] for k in sorted(path)), "page": 1, "pages": {1},
                       "lines": [], "line_pages": []}
            continue
        if el.name == "li":
            text = "• " + text
        elif el.name == "tr":
            text = " | ".join(c.get_text(" ", strip=True) for c in el.find_all(["th", "td"]))
        current["lines"].append(text)
        current["line_pages"].append(1)
    if current["lines"]:
        sections.append(current)
    return _chunks_from_sections(sections, url, max_words)


_SKIP_EXT = re.compile(r"\.(jpe?g|png|gif|svg|webp|mp4|mp3|zip|docx?|xlsx?|pptx?|ics)(\?|$)", re.I)


def _site(host: str) -> str:
    """Registrable domain: policies.columbia.edu -> columbia.edu, www.gov.uk -> gov.uk."""
    parts = host.lower().split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {"co", "ac", "gov", "com", "org", "edu", "net"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _links(html: str, base: str) -> list[str]:
    """Links in the page's main content (not menus or footers) that stay on the same site."""
    from urllib.parse import urldefrag, urljoin, urlparse

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_SKIP_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    site, out = _site(urlparse(base).netloc), []
    for a in root.find_all("a", href=True):
        url = urldefrag(urljoin(base, a["href"]))[0]
        parsed = urlparse(url)
        if (parsed.scheme in ("http", "https") and _site(parsed.netloc) == site
                and url.rstrip("/") != base.rstrip("/") and not _SKIP_EXT.search(parsed.path)
                and url not in out):
            out.append(url)
    return out

# Standard browser headers: many sites refuse requests that don't look like a browser.
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

def _fetch(url: str):
    import requests

    r = requests.get(url, timeout=30, headers=_HEADERS)
    r.raise_for_status()
    kind = r.headers.get("content-type", "html").lower()
    return r, ("pdf" if "pdf" in kind else "html" if "html" in kind else None)


def _page_chunks(url: str, max_words: int) -> list[Chunk]:
    """Passages of one linked page: a web page or a PDF. Unreadable pages are skipped."""
    import tempfile

    try:
        r, kind = _fetch(url)
        if kind == "html":
            return load_html(r.text, url, max_words)
        if kind == "pdf":
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(r.content)
            chunks = load_pdf(f.name, max_words)
            for c in chunks:
                c.source = f"{url}#page={c.page}"      # browsers open a PDF at this page
            return chunks
    except Exception:
        pass
    return []


def load_url(url: str, max_words: int = 220, follow_links: bool = True,
             max_pages: int = 100) -> tuple[list[Chunk], bytes]:
    """Read a web page and, optionally, every page or PDF it links to on the same site
    (one level deep), e.g. a policy index page plus all the policies it lists."""
    from concurrent.futures import ThreadPoolExecutor

    r, kind = _fetch(url)
    if kind is None:
        raise ValueError("That link does not point to a web page or a PDF.")
    if kind == "pdf":
        chunks = _page_chunks(url, max_words)
        links = []
    else:
        chunks = load_html(r.text, url, max_words)
        links = _links(r.text, url)[:max_pages] if follow_links else []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in pool.map(lambda u: _page_chunks(u, max_words), links):
            chunks.extend(page)
    if not chunks:
        raise NoTextError("No readable text was found on that page. It may need JavaScript "
                          "to display its content, or require a login.")
    for i, c in enumerate(chunks):
        c.id = f"c{i:04d}"
    return chunks, r.content + "\n".join(links).encode()