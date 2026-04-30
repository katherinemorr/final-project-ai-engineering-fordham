#streamlit run app.py
"""
Gabelli RAG Chatbot — Streamlit App
====================================


Prerequisites
-------------
1. Install dependencies:
       pip install streamlit openai-agents litellm rank_bm25 numpy pandas python-dotenv

2. Make sure the following files exist (produced by RAG_system_copy.ipynb):
       <OUTPUT_DIR>/combined_embeddings.npy
       <OUTPUT_DIR>/combined_meta.csv

3. Set OPENAI_API_KEY in a .env file or as an environment variable.

4. Update BASE / OUTPUT_DIR below to match your local paths.

Run
---
    streamlit run app.py

Query Log
---------
Every interaction is logged to <OUTPUT_DIR>/query_log.db (SQLite).
Run the companion script analyse_queries.py to inspect the log.
"""

import asyncio
import json
import os
import sqlite3
import uuid
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# ── Silence noisy warnings ────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
load_dotenv()

# ── Paths — update these to match your environment ───────────────────────────
BASE       = "/Users/kmorris22/final-project-ai-engineering-fordham"
OUTPUT_DIR = f"{BASE}/RAG/data"
LOG_DB     = f"{OUTPUT_DIR}/query_log.db"

# =============================================================================
# Query logging (SQLite)
# =============================================================================

def init_log_db(db_path: str) -> None:
    """Create the query_log table if it doesn't already exist."""
    con = sqlite3.connect(db_path)
    con.execute("""
        CREATE TABLE IF NOT EXISTS query_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts              TEXT    NOT NULL,           -- ISO-8601 UTC timestamp
            session_id      TEXT    NOT NULL,           -- UUID per browser session
            turn            INTEGER NOT NULL,           -- 1-based turn index in session
            query           TEXT    NOT NULL,           -- user's raw message
            answer          TEXT    NOT NULL,           -- agent's final response
            max_score       REAL,                       -- highest hybrid retrieval score
            top_sources     TEXT,                       -- JSON list of {label, url}
            num_chunks      INTEGER,                    -- total chunks returned
            low_confidence  INTEGER NOT NULL DEFAULT 0, -- 1 if max_score < 0.5
            clarification   INTEGER NOT NULL DEFAULT 0, -- 1 if agent asked for clarification
            fallback        INTEGER NOT NULL DEFAULT 0  -- 1 if agent used the fallback reply
        )
    """)
    con.commit()
    con.close()


def log_interaction(
    db_path: str,
    session_id: str,
    turn: int,
    query: str,
    answer: str,
    retrieval_meta: dict,
) -> None:
    """Append one query/answer pair to the log."""
    max_score      = retrieval_meta.get("max_score")
    top_sources    = json.dumps(retrieval_meta.get("sources", []), ensure_ascii=False)
    num_chunks     = retrieval_meta.get("num_chunks", 0)
    low_confidence = 1 if (max_score is not None and max_score < 0.5) else 0
    clarification  = 1 if "__CLARIFICATION_NEEDED__" in answer else 0
    fallback       = 1 if "admissionsgb@fordham.edu" in answer else 0

    con = sqlite3.connect(db_path)
    con.execute(
        """
        INSERT INTO query_log
            (ts, session_id, turn, query, answer,
             max_score, top_sources, num_chunks,
             low_confidence, clarification, fallback)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            session_id,
            turn,
            query,
            answer,
            max_score,
            top_sources,
            num_chunks,
            low_confidence,
            clarification,
            fallback,
        ),
    )
    con.commit()
    con.close()


# =============================================================================
# Cached resource loading
# =============================================================================

@st.cache_resource(show_spinner="Loading knowledge base…")
def load_knowledge_base():
    """Load embeddings, metadata, and BM25 index once per session."""
    import litellm
    from rank_bm25 import BM25Okapi

    combined_embeddings = np.load(f"{OUTPUT_DIR}/combined_embeddings.npy")
    combined_meta       = pd.read_csv(f"{OUTPUT_DIR}/combined_meta.csv")

    corpus           = combined_meta["enriched_text"].fillna("").tolist()
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25             = BM25Okapi(tokenized_corpus)

    return combined_embeddings, combined_meta, bm25


# =============================================================================
# Retrieval helpers
# =============================================================================

def embed_query(query: str) -> np.ndarray:
    import litellm
    response = litellm.embedding(model="text-embedding-3-small", input=[query])
    return np.array(response.data[0]["embedding"])


def retrieve_hybrid(
    query: str,
    combined_embeddings: np.ndarray,
    combined_meta: pd.DataFrame,
    bm25,
    top_k: int = 5,
    alpha: float = 0.7,
) -> pd.DataFrame:
    """
    Hybrid semantic + BM25 retrieval.
    alpha=1.0 → pure semantic | alpha=0.0 → pure BM25 | alpha=0.7 → recommended
    """
    query_vec       = embed_query(query)
    semantic_scores = combined_embeddings @ query_vec
    s_min, s_max    = semantic_scores.min(), semantic_scores.max()
    semantic_norm   = (semantic_scores - s_min) / (s_max - s_min + 1e-10)

    tokenized_query = query.lower().split()
    bm25_scores     = bm25.get_scores(tokenized_query)
    b_min, b_max    = bm25_scores.min(), bm25_scores.max()
    bm25_norm       = (bm25_scores - b_min) / (b_max - b_min + 1e-10)

    hybrid_scores = alpha * semantic_norm + (1 - alpha) * bm25_norm
    top_indices   = np.argsort(hybrid_scores)[::-1][:top_k]
    results       = combined_meta.iloc[top_indices].copy()
    results["score"]          = hybrid_scores[top_indices]
    results["semantic_score"] = semantic_norm[top_indices]
    results["bm25_score"]     = bm25_norm[top_indices]
    return results


# =============================================================================
# Agent setup (cached so tools close over the loaded data)
# =============================================================================

@st.cache_resource(show_spinner="Initialising agent…")
def build_agent(_combined_embeddings, _combined_meta, _bm25):
    """Build the openai-agents Agent, binding retrieval data via closure."""
    from agents import Agent, function_tool

    @function_tool
    def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """
        Search the Fordham Gabelli knowledge base using hybrid retrieval
        (semantic + BM25). Returns the most relevant chunks together with
        source labels and URLs so the agent can cite them.

        Call this tool up to 3 times with progressively refined queries if
        the initial results have a max_score below 0.5 or do not answer the question.

        Args:
            query:  The student's question or search terms.
            top_k:  Number of chunks to retrieve (default 5).

        Returns:
            A JSON string with keys:
              - chunks:     list of {rank, label, url, score, content}
              - sources:    deduplicated list of {label, url, markdown_link}
              - max_score:  highest hybrid score in this result set (0-1).
        """
        results = retrieve_hybrid(query, _combined_embeddings, _combined_meta, _bm25, top_k=top_k)

        chunks: list    = []
        seen_urls: set  = set()
        sources: list   = []

        for rank, (_, row) in enumerate(results.iterrows(), start=1):
            label = (
                row["course_title"]
                if pd.notna(row.get("course_title"))
                else row["title"]
            )
            url = row["url"]

            chunks.append({
                "rank"   : rank,
                "label"  : label,
                "url"    : url,
                "score"  : round(float(row["score"]), 4),
                "content": row["chunk_content"],
            })

            if url not in seen_urls:
                seen_urls.add(url)
                sources.append({
                    "label"        : label,
                    "url"          : url,
                    "markdown_link": f"[{label}]({url})",
                })

        max_score = round(float(results["score"].max()), 4) if len(results) else 0.0

        return json.dumps(
            {"chunks": chunks, "sources": sources, "max_score": max_score},
            ensure_ascii=False,
        )

    @function_tool
    def ask_user_for_clarification(question: str) -> str:
        """
        Ask the student a clarifying question when their query is too vague
        to retrieve useful results. Use this BEFORE searching if the question
        lacks enough specificity.

        Args:
            question: A concise, specific follow-up question for the student.

        Returns:
            A placeholder string; in the Streamlit UI the clarification is
            handled by st.chat_input on the next turn.
        """
        return f"__CLARIFICATION_NEEDED__: {question}"

    SYSTEM_PROMPT = """
You are a helpful and accurate assistant for the Masters of 
Science in Artificial Intelligence in Business (MSAIB) program at Fordham 
University's Gabelli School of Business.


## Answering strategy — follow this order every time:

1. **Check conversation history first.**
   Review any prior messages in this conversation. If the student has already
   provided relevant context (e.g. their program, track, or interests), use
   that context to make your search query more specific — do not ask again
   for information they have already given.

2. **Clarify before searching if the query is too vague.**
   If the question lacks enough specificity to search effectively (e.g.
   "tell me about courses" with no subject area, track, or course code),
   call `ask_user_for_clarification` with one concise follow-up question.
   Incorporate the student's reply into your search query.
   Do NOT ask for clarification when the question is already specific enough,
   or when conversation history already supplies the missing context.

3. **Search the knowledge base.**
   Call `search_knowledge_base` with the best query you can construct,
   using any context from history or the clarification reply.

4. **Re-search if results are weak.**
   After receiving results, inspect `max_score`:
   - If `max_score` < 0.5, or the chunks do not directly address the question,
     call `search_knowledge_base` again with a rephrased or more specific query.
   - You may search up to **3 times** in total before concluding the
     information is unavailable.
   - Each retry must use a meaningfully different query.

5. **Compose your answer from the retrieved chunks only.**
   Never invent or assume information not present in the returned context.

6. **Fallback — only if all searches fail.**
   If no search returned relevant context after up to 3 attempts, respond:
   "I'm sorry, I don't have that information. Please contact
   admissionsgb@fordham.edu for more details."

## Source citation
At the end of every substantive answer include a **Sources** section listing
every unique source as a numbered Markdown hyperlink using the page title or
course title as link text, e.g.:

**Sources**
1. [Large Language Models and Generative AI.](https://bulletin.fordham.edu/search/?P=AIGB%207294)
2. [Graduate Admissions Requirements](https://www.fordham.edu/...)
""".strip()

    agent = Agent(
        name         = "Gabelli RAG Assistant",
        instructions = SYSTEM_PROMPT,
        model        = "gpt-4o-mini",
        tools        = [search_knowledge_base, ask_user_for_clarification],
    )
    return agent


# =============================================================================
# Async chat helper — now also extracts retrieval metadata from tool outputs
# =============================================================================

async def run_agent(agent, history: list[dict]) -> tuple[str, dict]:
    """
    Run the agent and return (final_answer, retrieval_meta).

    retrieval_meta = {
        "max_score":  float | None,
        "sources":    list[{label, url}],
        "num_chunks": int,
    }
    """
    from agents import Runner

    result = await Runner.run(agent, input=history)

    # Collect retrieval metadata from all search tool calls in this run
    retrieval_meta: dict = {"max_score": None, "sources": [], "num_chunks": 0}
    seen_urls: set = set()

    for item in result.new_items:
        # openai-agents exposes tool outputs as ToolCallOutputItem
        raw = getattr(item, "output", None)
        if not isinstance(raw, str):
            continue
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        if "chunks" not in parsed:
            continue

        # Update running max_score
        ms = parsed.get("max_score", 0.0)
        if retrieval_meta["max_score"] is None or ms > retrieval_meta["max_score"]:
            retrieval_meta["max_score"] = ms

        retrieval_meta["num_chunks"] += len(parsed.get("chunks", []))

        for src in parsed.get("sources", []):
            if src["url"] not in seen_urls:
                seen_urls.add(src["url"])
                retrieval_meta["sources"].append(
                    {"label": src["label"], "url": src["url"]}
                )

    return result.final_output, retrieval_meta


def chat_sync(agent, history: list[dict]) -> tuple[str, dict]:
    """Run the async agent in a new event loop (safe for Streamlit threads)."""
    return asyncio.run(run_agent(agent, history))


# =============================================================================
# Streamlit UI
# =============================================================================

def main():
    st.set_page_config(
        page_title="Gabelli RAG Chatbot",
        page_icon="🎓",
        layout="centered",
    )

    st.title("🎓 Gabelli School of Business — AI Assistant")
    st.caption(
        "Ask me anything about programs, courses, admissions, or requirements "
        "at Fordham's Gabelli School of Business."
    )

    # ── Initialise the log DB once ────────────────────────────────────────────
    try:
        init_log_db(LOG_DB)
    except Exception as exc:
        st.warning(f"⚠️ Could not initialise query log: {exc}")

    # ── Load resources ────────────────────────────────────────────────────────
    try:
        combined_embeddings, combined_meta, bm25 = load_knowledge_base()
        agent = build_agent(combined_embeddings, combined_meta, bm25)
    except FileNotFoundError as exc:
        st.error(
            f"**Knowledge base not found.**\n\n"
            f"Please run `RAG_system_copy.ipynb` first to generate the required files, "
            f"then update `OUTPUT_DIR` in this script.\n\n`{exc}`"
        )
        st.stop()

    # ── Session state ─────────────────────────────────────────────────────────
    if "messages" not in st.session_state:
        st.session_state.messages = []   # list of {"role": str, "content": str}

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())

    if "turn" not in st.session_state:
        st.session_state.turn = 0

    # ── Sidebar controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Controls")
        if st.button("🗑️ Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())  # new session
            st.session_state.turn = 0
            st.rerun()

        st.divider()
        st.markdown(
            "**Tip:** The assistant remembers the full conversation, so you can "
            "ask follow-up questions naturally."
        )
        st.divider()
        st.caption(f"Model: `gpt-4o-mini`")
        st.caption(f"Retrieval: hybrid semantic + BM25")
        st.caption(f"Session: `{st.session_state.session_id[:8]}…`")

    # ── Render existing messages ──────────────────────────────────────────────
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about Gabelli programs or courses…"):
        # Show user message immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Build history for the agent (openai-agents format)
        agent_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        # Run agent
        retrieval_meta: dict = {}
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer, retrieval_meta = chat_sync(agent, agent_history)
                    if "__CLARIFICATION_NEEDED__:" in answer:
                        answer = answer.replace("__CLARIFICATION_NEEDED__:", "").strip()
                except Exception as exc:
                    answer = f"⚠️ An error occurred: `{exc}`"

            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})

        # ── Log the interaction ───────────────────────────────────────────────
        st.session_state.turn += 1
        try:
            log_interaction(
                db_path        = LOG_DB,
                session_id     = st.session_state.session_id,
                turn           = st.session_state.turn,
                query          = prompt,
                answer         = answer,
                retrieval_meta = retrieval_meta,
            )
        except Exception as exc:
            # Never let logging break the chat UI
            st.warning(f"⚠️ Query logging failed: {exc}")


if __name__ == "__main__":
    main()
