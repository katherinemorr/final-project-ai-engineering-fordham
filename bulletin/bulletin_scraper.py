#uv run bulletin/bulletin_scraper.py
"""
website_scraper.py
Scrapes the Fordham Gabelli AI in Business bulletin page, saves course data as .md files,
and loads them into a pandas DataFrame.
"""

import re
import time
import requests
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

BASE_URL = "https://bulletin.fordham.edu"
PROGRAM_URL = f"{BASE_URL}/gabelli-graduate/ms/artificial-intelligence-in-business/"
DATA_DIR = Path(__file__).parent / "data"

# ---------------------------------------------------------------------------
# Part 1: Scraping and Parsing
# ---------------------------------------------------------------------------

def get_soup(url: str) -> BeautifulSoup:
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    return BeautifulSoup(response.text, "html.parser")


def get_bubble_links(program_url: str) -> list[dict]:
    """Return list of dicts with 'code' and 'url' for every bubble link on the page."""
    soup = get_soup(program_url)
    links = []
    seen = set()
    for tag in soup.find_all("a", class_="bubblelink code"):
        code = tag.get("data-code", "").strip()
        href = tag.get("href", "")
        if code and href and code not in seen:
            seen.add(code)
            full_url = BASE_URL + href if href.startswith("/") else href
            links.append({"code": code, "url": full_url})
    return links


def parse_course_page(url: str, code: str) -> dict | None:
    """Scrape a single course search-result page and return structured data."""
    soup = get_soup(url)
    article = soup.find("article", class_="searchresult")
    if not article:
        return None

    # Title line: "AIGB 7261.  Judgment and Decision Making.  (3 Credits)"
    h3 = article.find("h3")
    raw_title = h3.get_text(" ", strip=True) if h3 else ""

    # Parse credits
    credits_match = re.search(r"\((\d+(?:\.\d+)?)\s+Credits?\)", raw_title, re.IGNORECASE)
    credits = credits_match.group(1) if credits_match else ""

    # Parse title (everything between first period-space and credits)
    title_match = re.match(r"^[^.]+\.\s+(.+?)\s+\(\d", raw_title)
    title = title_match.group(1).strip() if title_match else raw_title

    # Description
    desc_tag = article.find("p", class_="courseblockdesc")
    description = desc_tag.get_text(" ", strip=True) if desc_tag else ""

    # Attributes
    attributes = ""
    for p in article.find_all("p", class_="courseblockextra"):
        text = p.get_text(" ", strip=True)
        if "Attributes" in text:
            attributes = re.sub(r"^Attributes:\s*", "", text).strip()

    return {
        "course_code": code,
        "title": title,
        "credits": credits,
        "description": description,
        "attributes": attributes,
        "url": url,
    }


def save_as_markdown(course: dict, output_dir: Path) -> Path:
    """Save a course dict as a .md file and return the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_code = course["course_code"].replace(" ", "_")
    filepath = output_dir / f"{safe_code}.md"

    lines = [
        f"# {course['course_code']}: {course['title']}",
        "",
        f"**Credits:** {course['credits']}",
        "",
        f"**URL:** {course['url']}",
        "",
        "## Description",
        "",
        course["description"],
        "",
    ]
    if course["attributes"]:
        lines += ["## Attributes", "", course["attributes"], ""]

    filepath.write_text("\n".join(lines), encoding="utf-8")
    return filepath


def scrape_and_save() -> list[dict]:
    """
    Part 1 entry point.
    Scrapes the program page, visits every bubble link, saves .md files.
    Returns a list of course dicts.
    """
    print(f"Fetching program page: {PROGRAM_URL}")
    links = get_bubble_links(PROGRAM_URL)
    print(f"Found {len(links)} unique course links.")

    courses = []
    for i, link in enumerate(links, 1):
        print(f"  [{i}/{len(links)}] Scraping {link['code']} ...")
        try:
            course = parse_course_page(link["url"], link["code"])
            if course:
                save_as_markdown(course, DATA_DIR)
                courses.append(course)
        except Exception as e:
            print(f"    ERROR scraping {link['code']}: {e}")
        time.sleep(0.3)  # be polite to the server

    print(f"Saved {len(courses)} course files to {DATA_DIR}")
    return courses


# ---------------------------------------------------------------------------
# Part 2: Chunking / DataFrame
# ---------------------------------------------------------------------------

def load_courses_from_md(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Load saved .md files into a DataFrame.
    Columns: url, course_number, content
    """
    records = []
    for md_file in sorted(data_dir.glob("*.md")):
        text = md_file.read_text(encoding="utf-8")
        course_number = md_file.stem.replace("_", " ")
        url_match = re.search(r"\*\*URL:\*\*\s*(https?://\S+)", text)
        url = url_match.group(1).strip() if url_match else ""
        records.append({"url": url, "course_number": course_number, "content": text.strip()})

    return pd.DataFrame(records, columns=["url", "course_number", "content"])


def build_dataframe_from_courses(courses: list[dict]) -> pd.DataFrame:
    """Build DataFrame directly from scraped course dicts (no disk round-trip)."""
    records = [
        {
            "url": c["url"],
            "course_number": c["course_code"],
            "content": (
                f"# {c['course_code']}: {c['title']}\n\n"
                f"**Credits:** {c['credits']}\n\n"
                f"## Description\n\n{c['description']}\n\n"
                + (f"## Attributes\n\n{c['attributes']}\n" if c["attributes"] else "")
            ),
        }
        for c in courses
    ]
    return pd.DataFrame(records, columns=["url", "course_number", "content"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Part 1: scrape + save .md files
    courses = scrape_and_save()

    # Part 2: build DataFrame
    df = build_dataframe_from_courses(courses)
    print("\nDataFrame preview:")
    print(df[["course_number", "url"]].to_string())
    print(f"\nTotal rows: {len(df)}")

    # Also save as CSV for reference
    csv_path = DATA_DIR / "courses.csv"
    df.to_csv(csv_path, index=False)
    print(f"DataFrame saved to {csv_path}")