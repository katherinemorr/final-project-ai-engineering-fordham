"""
analyze_queries.py
==================
Companion script for the Gabelli RAG Chatbot query log.

Usage
-----
    python analyse_queries.py                        # full report to stdout
    python analyse_queries.py --export gaps.csv      # also export low-confidence rows
    python analyse_queries.py --db /custom/path.db   # custom DB location

The script prints:
  1. Overview stats (total queries, sessions, date range)
  2. Confidence distribution (score buckets)
  3. Top 20 queries that triggered low confidence (max_score < 0.5)
  4. Fallback rate — how often the agent gave up entirely
  5. Most-retrieved sources — what the RAG covers well
  6. Most common query terms — useful for spotting missing topics
"""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd

# ── Default DB path — keep in sync with app.py ───────────────────────────────
BASE       = "/Users/kmorris22/final-project-ai-engineering-fordham"
OUTPUT_DIR = f"{BASE}/RAG/data"
DEFAULT_DB = f"{OUTPUT_DIR}/query_log.db"


# =============================================================================
# Helpers
# =============================================================================

def load_log(db_path: str) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df  = pd.read_sql("SELECT * FROM query_log ORDER BY ts", con)
    con.close()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def parse_sources(df: pd.DataFrame) -> pd.Series:
    """Flatten top_sources JSON column into a Series of source labels."""
    all_labels = []
    for raw in df["top_sources"].dropna():
        try:
            sources = json.loads(raw)
            all_labels.extend(s.get("label", "unknown") for s in sources)
        except (json.JSONDecodeError, TypeError):
            pass
    return pd.Series(all_labels)


def top_query_terms(df: pd.DataFrame, n: int = 30) -> pd.Series:
    """Simple unigram frequency over the query column (stopwords removed)."""
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "need", "dare", "ought",
        "used", "in", "on", "at", "to", "for", "of", "and", "or", "but",
        "if", "as", "with", "about", "i", "me", "my", "you", "your", "what",
        "how", "when", "where", "which", "who", "that", "this", "it", "its",
        "there", "their", "they", "we", "our", "please", "tell", "get", "give",
        "find", "show", "list", "any", "more", "much", "many", "some", "all",
    }
    words: list[str] = []
    for q in df["query"].dropna():
        words.extend(
            w.lower().strip("?.!,;:'\"")
            for w in q.split()
            if w.lower().strip("?.!,;:'\"") not in STOPWORDS and len(w) > 2
        )
    return pd.Series(Counter(words)).sort_values(ascending=False).head(n)


# =============================================================================
# Report sections
# =============================================================================

def section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def overview(df: pd.DataFrame) -> None:
    section("Overview")
    print(f"  Total interactions : {len(df):,}")
    print(f"  Unique sessions    : {df['session_id'].nunique():,}")
    if len(df):
        print(f"  Date range         : {df['ts'].min().date()}  →  {df['ts'].max().date()}")
        print(f"  Avg turns/session  : {df.groupby('session_id')['turn'].max().mean():.1f}")


def confidence_distribution(df: pd.DataFrame) -> None:
    section("Retrieval confidence distribution")
    scores = df["max_score"].dropna()
    if scores.empty:
        print("  No score data yet.")
        return

    bins   = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
    labels = ["<0.3 (very low)", "0.3–0.5 (low)", "0.5–0.7 (medium)", "0.7–0.9 (good)", "0.9–1.0 (excellent)"]
    cut    = pd.cut(scores, bins=bins, labels=labels, right=False)
    counts = cut.value_counts().sort_index()

    for label, count in counts.items():
        pct = count / len(scores) * 100
        bar = "█" * int(pct / 2)
        print(f"  {label:<22}  {count:>5} ({pct:5.1f}%)  {bar}")

    print(f"\n  Mean score  : {scores.mean():.3f}")
    print(f"  Median score: {scores.median():.3f}")
    print(f"  Low-conf (<0.5): {df['low_confidence'].sum()} ({df['low_confidence'].mean()*100:.1f}%)")


def low_confidence_queries(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    section(f"Top {n} low-confidence queries  (max_score < 0.5)")
    low = (
        df[df["low_confidence"] == 1]
        .sort_values("max_score")
        [["ts", "session_id", "query", "max_score", "fallback"]]
        .head(n)
    )
    if low.empty:
        print("  None found — great coverage!")
    else:
        low_display = low.copy()
        low_display["query"] = low_display["query"].str[:80]
        low_display["session_id"] = low_display["session_id"].str[:8] + "…"
        print(low_display.to_string(index=False))
    return low


def fallback_analysis(df: pd.DataFrame) -> None:
    section("Fallback rate (agent gave up)")
    total    = len(df)
    fallbacks = df["fallback"].sum()
    if total == 0:
        print("  No data yet.")
        return
    print(f"  Fallback interactions : {fallbacks} / {total} ({fallbacks/total*100:.1f}%)")
    if fallbacks:
        print("\n  Queries that triggered fallback:")
        fb_queries = df[df["fallback"] == 1]["query"].str[:100].tolist()
        for q in fb_queries[:20]:
            print(f"    • {q}")


def source_coverage(df: pd.DataFrame, n: int = 20) -> None:
    section(f"Top {n} retrieved sources  (what the RAG covers well)")
    labels = parse_sources(df)
    if labels.empty:
        print("  No source data yet.")
        return
    top = labels.value_counts().head(n)
    for label, count in top.items():
        print(f"  {count:>5}  {label[:70]}")


def query_terms(df: pd.DataFrame) -> None:
    section("Most common query terms  (signals for missing topics)")
    terms = top_query_terms(df)
    if terms.empty:
        print("  No data yet.")
        return
    for term, count in terms.items():
        bar = "▪" * min(count, 40)
        print(f"  {term:<25} {count:>4}  {bar}")


# =============================================================================
# Entry point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Analyse Gabelli RAG query log")
    parser.add_argument("--db",     default=DEFAULT_DB, help="Path to query_log.db")
    parser.add_argument("--export", default=None,       help="Export low-conf rows to this CSV path")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"❌  Database not found: {db_path}")
        print("    Run the Streamlit app first to create it.")
        return

    df = load_log(str(db_path))
    print(f"\n{'═' * 60}")
    print(f"  Gabelli RAG — Query Log Analysis")
    print(f"  DB: {db_path}")
    print(f"{'═' * 60}")

    overview(df)
    confidence_distribution(df)
    low_conf = low_confidence_queries(df)
    fallback_analysis(df)
    source_coverage(df)
    query_terms(df)

    print(f"\n{'═' * 60}\n")

    if args.export and not low_conf.empty:
        low_conf.to_csv(args.export, index=False)
        print(f"  ✅  Low-confidence rows exported to: {args.export}\n")


if __name__ == "__main__":
    main()
