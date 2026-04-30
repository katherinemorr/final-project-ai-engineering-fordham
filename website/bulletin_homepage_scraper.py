"""
bulletin_scraper.py
────────────────────────────────────────────────────────────────────────────────
Scrapes a Fordham (CourseLeaf) course-bulletin page and writes a clean
Markdown file suitable for a RAG knowledge base.

Works with any program page on bulletin.fordham.edu that uses the standard
tab layout:  Overview | Admissions | Requirements | Tracks

Usage
─────
    # Scrape a single URL
    python bulletin_scraper.py

    # Or import and call from your own pipeline
    from bulletin_scraper import scrape_bulletin
    scrape_bulletin("https://bulletin.fordham.edu/gabelli-graduate/ms/finance/")

Dependencies
────────────
    pip install requests beautifulsoup4
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

# ── Configuration ─────────────────────────────────────────────────────────────

PARSE_DIR = Path("data/parse")          # where .md files are written
REQUEST_DELAY = 1.0                     # polite delay (seconds) between requests
REQUEST_TIMEOUT = 15                    # seconds before giving up on a request

HEADERS = {
    # Identify yourself — many servers block the default "python-requests" UA
    "User-Agent": (
        "Mozilla/5.0 (compatible; BulletinScraper/1.0; "
        "for academic research; contact: you@example.com)"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


# ── URL → filename ─────────────────────────────────────────────────────────────

def url_to_filename(url: str) -> str:
    """
    Convert any URL into a safe, human-readable .md filename.

    Strategy
    ────────
    1. Strip the scheme  (https://)
    2. Replace every non-alphanumeric character (except hyphens) with _
    3. Collapse runs of underscores to a single _
    4. Append .md

    Examples
    ────────
    https://bulletin.fordham.edu/gabelli-graduate/ms/finance/
        → bulletin_fordham_edu_gabelli-graduate_ms_finance_.md

    https://example.edu/programs/cs/?id=42
        → example_edu_programs_cs_-id-42.md
    """
    safe = re.sub(r"^https?://", "", url)          # drop scheme
    safe = re.sub(r"[^a-zA-Z0-9\-]", "_", safe)   # non-alnum → _
    safe = re.sub(r"_+", "_", safe).strip("_")     # collapse _
    return safe + ".md"


# ── HTTP fetch ─────────────────────────────────────────────────────────────────

def fetch_html(url: str) -> str:
    """
    Download a page and return its HTML as a string.

    Raises
    ──────
    requests.HTTPError  if the server returns 4xx / 5xx
    requests.Timeout    if the server is too slow
    """
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()                  # raises on 4xx / 5xx
    resp.encoding = resp.apparent_encoding   # honour charset from response
    return resp.text


# ── Course-table parsing ───────────────────────────────────────────────────────

def parse_course_table(table: Tag) -> list[dict]:
    """
    Parse one <table class="sc_courselist"> element.

    CourseLeaf tables have three row types:
      • <th> rows     → column headers, skip them
      • areaheader    → section label (e.g. "Foundational Courses")
      • normal rows   → code | title | credits

    Returns a list of dicts, each with a "type" key:
      {"type": "section", "title": "..."}
      {"type": "course",  "code": "AIGB 6205", "title": "...", "credits": "3"}
    """
    items: list[dict] = []

    for row in table.find_all("tr"):
        # ── Skip column-header rows ──────────────────────────────────────────
        if row.find("th"):
            continue

        cols = row.find_all("td")
        if not cols:
            continue

        # ── Section-header rows (bold group labels inside the table) ─────────
        comment_span = row.find("span", class_="courselistcomment")
        if comment_span:
            classes = comment_span.get("class", [])
            if "areaheader" in classes:
                items.append({
                    "type": "section",
                    "title": comment_span.get_text(strip=True),
                })
            # other courselistcomment spans are footnotes / instructions → skip
            continue

        # ── Skip summary rows ("Total Credits") ──────────────────────────────
        if "listsum" in row.get("class", []):
            continue

        # ── Normal course rows ────────────────────────────────────────────────
        if len(cols) >= 3:
            # The course code lives in an <a data-code="AIGB 6205"> element
            code_tag = cols[0].find("a")
            code = (
                code_tag.get("data-code") or code_tag.get_text(strip=True)
                if code_tag
                else cols[0].get_text(strip=True)
            )
            title   = cols[1].get_text(strip=True)
            credits = cols[2].get_text(strip=True)

            if code and title:
                items.append({
                    "type": "course",
                    "code": code,
                    "title": title,
                    "credits": credits,
                })

    return items


def courses_to_markdown(items: list[dict]) -> str:
    """
    Render a list produced by parse_course_table() as Markdown.

    Section headers become bold lines; courses become bullet-list items.

    Example output
    ──────────────
    **Foundational Courses**

    - **AIGB 6205** – Artificial Intelligence (3 cr)
    - **AIGB 6206** – Machine Learning for Business (3 cr)
    """
    lines: list[str] = []
    for item in items:
        if item["type"] == "section":
            lines.append(f"\n**{item['title']}**\n")
        else:
            cred_str = f" ({item['credits']} cr)" if item.get("credits") else ""
            lines.append(f"- **{item['code']}** – {item['title']}{cred_str}")
    return "\n".join(lines)


# ── Section parsers ────────────────────────────────────────────────────────────

def _tags_to_markdown(container: Tag, seen: set[str] | None = None) -> str:
    """
    Walk direct and nested <p>, <h2>, <h3>, <li> tags inside *container*
    and convert them to Markdown text, deduplicating with *seen*.
    """
    if seen is None:
        seen = set()
    parts: list[str] = []

    for tag in container.find_all(["p", "h2", "h3", "li"]):
        text = tag.get_text(" ", strip=True)
        if not text or text in seen:
            continue
        seen.add(text)

        if tag.name in ("h2", "h3"):
            parts.append(f"\n### {text}\n")
        elif tag.name == "li":
            parts.append(f"- {text}")
        else:
            parts.append(text)

    return "\n".join(parts)


def parse_overview(soup: BeautifulSoup) -> str:
    """Extract the Overview tab content."""
    div = soup.find("div", id="overviewtextcontainer")
    if not div:
        return ""
    return _tags_to_markdown(div)


def parse_admissions(soup: BeautifulSoup) -> str:
    """Extract the Admissions tab content."""
    div = soup.find("div", id="admissionstextcontainer")
    if not div:
        return ""
    return _tags_to_markdown(div)


def parse_requirements(soup: BeautifulSoup) -> str:
    """
    Extract the Requirements tab content.

    Structure on the Fordham bulletin:
      • Intro paragraph
      • First sc_courselist  → program structure (foundational + capstone)
      • <h2> heading         → "Electives"
      • Second sc_courselist → full elective menu
    """
    div = soup.find("div", id="requirementstextcontainer")
    if not div:
        return ""

    parts: list[str] = []

    # Intro sentence
    intro = div.find("p")
    if intro:
        parts.append(intro.get_text(strip=True))

    tables = div.find_all("table", class_="sc_courselist")

    # Program structure table
    if tables:
        parts.append("\n### Program Structure\n")
        parts.append(courses_to_markdown(parse_course_table(tables[0])))

    # Electives heading
    elec_h2 = div.find("h2")
    if elec_h2:
        parts.append(f"\n### {elec_h2.get_text(strip=True)}\n")

    # Electives table
    if len(tables) > 1:
        parts.append(courses_to_markdown(parse_course_table(tables[1])))

    return "\n".join(parts)


def parse_tracks(soup: BeautifulSoup) -> str:
    """
    Extract the Tracks tab content.

    Iterates over direct children of the tracks container so that track
    headings, descriptive paragraphs, bullet lists, and course tables
    are rendered in document order.
    """
    div = soup.find("div", id="trackstextcontainer")
    if not div:
        return ""

    parts: list[str] = []

    for child in div.children:
        # NavigableString (raw text / whitespace) — skip
        if not isinstance(child, Tag):
            continue

        if child.name in ("h2", "h3"):
            parts.append(f"\n### {child.get_text(strip=True)}\n")

        elif child.name == "p":
            text = child.get_text(" ", strip=True)
            if text:
                parts.append(text)

        elif child.name == "ul":
            for li in child.find_all("li"):
                parts.append(f"- {li.get_text(' ', strip=True)}")

        elif child.name == "div":
            text = child.get_text(strip=True)
            if text:
                parts.append(text)

        elif child.name == "table" and "sc_courselist" in child.get("class", []):
            parts.append(courses_to_markdown(parse_course_table(child)))

    return "\n".join(parts)


# ── Metadata helpers ───────────────────────────────────────────────────────────

def extract_page_title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1", class_="page-title")
    return h1.get_text(strip=True) if h1 else soup.title.get_text(strip=True) if soup.title else "Unknown Program"


def extract_school(soup: BeautifulSoup) -> str:
    """
    Try to infer the school name from breadcrumb navigation.
    Falls back to a generic label if not found.
    """
    breadcrumb = soup.find("div", id="breadcrumb")
    if breadcrumb:
        links = breadcrumb.find_all("a")
        # Typically: Home / School / Program type / Program name
        if len(links) >= 2:
            return links[1].get_text(strip=True)
    return "Unknown School"


# ── Main assembler ─────────────────────────────────────────────────────────────

def build_markdown(url: str, soup: BeautifulSoup) -> str:
    """
    Combine all parsed sections into a single Markdown document.

    The SOURCE_URL line at the top is intentionally plain text (not a
    Markdown link) so your ingestion pipeline can strip it with a simple
    split on ': ', e.g.:

        key, value = line.split(': ', 1)   # → key='SOURCE_URL', value=url
    """
    title  = extract_page_title(soup)
    school = extract_school(soup)

    overview     = parse_overview(soup)
    admissions   = parse_admissions(soup)
    requirements = parse_requirements(soup)
    tracks       = parse_tracks(soup)

    # Only include sections that have content
    section_blocks: list[str] = []

    if overview:
        section_blocks += ["## Overview", "", overview, ""]

    if admissions:
        section_blocks += ["---", "", "## Admissions", "", admissions, ""]

    if requirements:
        section_blocks += ["---", "", "## Degree Requirements", "", requirements, ""]

    if tracks:
        section_blocks += ["---", "", "## Elective Tracks", "", tracks, ""]

    header = "\n".join([
        f"SOURCE_URL: {url}",
        "",
        f"# {title}",
        "",
        f"**School:** {school}  ",
        "",
        "---",
        "",
    ])

    return header + "\n".join(section_blocks)


# ── Public API ─────────────────────────────────────────────────────────────────

def scrape_bulletin(
    url: str,
    parse_dir: Path = PARSE_DIR,
    html: str | None = None,
) -> Path:
    """
    Scrape one bulletin page and write a Markdown file to *parse_dir*.

    Parameters
    ──────────
    url        : The canonical URL of the bulletin page.
    parse_dir  : Directory to write the .md file into.
    html       : Optional — pass raw HTML to skip the HTTP request.
                 Useful for testing with locally saved pages.

    Returns
    ───────
    Path to the written .md file.

    Example
    ───────
    >>> path = scrape_bulletin(
    ...     "https://bulletin.fordham.edu/gabelli-graduate/ms/finance/"
    ... )
    >>> print(path)
    data/parse/bulletin_fordham_edu_gabelli-graduate_ms_finance_.md
    """
    # Fetch HTML if not supplied
    if html is None:
        print(f"  Fetching {url} …")
        html = fetch_html(url)

    soup = BeautifulSoup(html, "html.parser")
    md   = build_markdown(url, soup)

    parse_dir.mkdir(parents=True, exist_ok=True)
    out_path = parse_dir / url_to_filename(url)
    out_path.write_text(md, encoding="utf-8")

    print(f"  ✓ Written → {out_path}  ({len(md):,} chars)")
    return out_path


def scrape_many(urls: list[str], parse_dir: Path = PARSE_DIR) -> list[Path]:
    """
    Scrape a list of bulletin URLs with a polite delay between requests.

    Example
    ───────
    >>> urls = [
    ...     "https://bulletin.fordham.edu/gabelli-graduate/ms/finance/",
    ...     "https://bulletin.fordham.edu/gabelli-graduate/ms/business-analytics/",
    ...     "https://bulletin.fordham.edu/gabelli-graduate/ms/information-technology/",
    ... ]
    >>> paths = scrape_many(urls)
    """
    paths: list[Path] = []
    for i, url in enumerate(urls):
        print(f"[{i+1}/{len(urls)}] {url}")
        try:
            path = scrape_bulletin(url, parse_dir=parse_dir)
            paths.append(path)
        except Exception as exc:
            print(f"  ✗ Failed: {exc}")
        if i < len(urls) - 1:
            time.sleep(REQUEST_DELAY)   # be polite to the server
    return paths


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Single-page example ───────────────────────────────────────────────────
    TARGET_URL = (
        "https://bulletin.fordham.edu/gabelli-graduate/ms/"
        "artificial-intelligence-in-business/"
    )
    scrape_bulletin(TARGET_URL)

    # ── Batch example (uncomment to use) ─────────────────────────────────────
    # ALL_MS_PROGRAMS = [
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/artificial-intelligence-in-business/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/business-analytics/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/finance/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/information-technology/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/management/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/marketing-intelligence/",
    #     "https://bulletin.fordham.edu/gabelli-graduate/ms/quantitative-finance/",
    # ]
    # scrape_many(ALL_MS_PROGRAMS)
