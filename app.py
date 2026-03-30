#streamlit run app.py


import os
import streamlit as st
import numpy as np
import pandas as pd
import litellm
from rank_bm25 import BM25Okapi

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fordham Gabelli Assistant",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 MSAIB Program Chatbot")
st.caption("Ask me anything about admissions, courses, or programs.")

# ── API key from Streamlit secrets ─────────────────────────────────────────────
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

# ── Load data and build BM25 index (cached — runs once on startup) ─────────────
@st.cache_resource
def load_data():
    BASE = os.path.dirname(__file__)
    OUTPUT_DIR = os.path.join(BASE, "RAG", "data")

    embeddings = np.load(os.path.join(OUTPUT_DIR, "combined_embeddings.npy"))
    meta = pd.read_csv(os.path.join(OUTPUT_DIR, "combined_meta.csv"))

    corpus = meta["enriched_text"].fillna("").tolist()
    tokenized_corpus = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    return embeddings, meta, bm25

embeddings, meta, bm25 = load_data()

# ── Embedding ──────────────────────────────────────────────────────────────────
def embed_query(query: str) -> np.ndarray:
    response = litellm.embedding(model="text-embedding-3-small", input=[query])
    return np.array(response.data[0]["embedding"])

# ── Hybrid retrieval ───────────────────────────────────────────────────────────
def retrieve_hybrid(query: str, top_k: int = 5, alpha: float = 0.7) -> pd.DataFrame:
    """
    alpha=1.0  → pure semantic
    alpha=0.0  → pure BM25
    alpha=0.7  → recommended (semantic-leaning)
    """
    # Semantic scores
    query_vec = embed_query(query)
    semantic_scores = embeddings @ query_vec
    s_min, s_max = semantic_scores.min(), semantic_scores.max()
    semantic_norm = (semantic_scores - s_min) / (s_max - s_min + 1e-10)

    # BM25 scores
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    b_min, b_max = bm25_scores.min(), bm25_scores.max()
    bm25_norm = (bm25_scores - b_min) / (b_max - b_min + 1e-10)

    # Combine
    hybrid_scores = alpha * semantic_norm + (1 - alpha) * bm25_norm
    top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

    results = meta.iloc[top_indices].copy()
    results["score"] = hybrid_scores[top_indices]
    results["semantic_score"] = semantic_norm[top_indices]
    results["bm25_score"] = bm25_norm[top_indices]
    return results

# ── Generation ─────────────────────────────────────────────────────────────────
def generate_answer(query: str, results: pd.DataFrame) -> str:
    # Build context
    context_items = []
    for i, (_, row) in enumerate(results.iterrows()):
        label = row["course_title"] if pd.notna(row.get("course_title")) else row["title"]
        context_items.append(
            f"Source {i+1} [{label} | URL: {row['url']}]:\n{row['chunk_content']}"
        )
    context_text = "\n\n".join(context_items)

    # Deduplicate URLs
    seen, unique_urls = set(), []
    for _, row in results.iterrows():
        if row["url"] not in seen:
            seen.add(row["url"])
            unique_urls.append(row["url"])
    sources_list = "\n".join(f"{i+1}. {url}" for i, url in enumerate(unique_urls))

    system_prompt = """You are a helpful and accurate assistant for the Masters of Science in Artificial Intelligence in Business at Fordham University's Gabelli School of Business.
    Answer the student's question using ONLY the provided context.
    - Summarize the answer clearly based on the context.
    - If the answer is NOT in the context, say: "I'm sorry, I don't have that information. Please contact admissionsgb@fordham.edu for more information."
    - Do NOT list sources yourself — they will be appended automatically."""

    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"

    response = litellm.completion(
        model="openai/gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2
    )

    answer_text = response.choices[0].message.content.strip()
    return f"{answer_text}\n\n**Sources:**\n{sources_list}"

# ── Chat UI ────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new input
if prompt := st.chat_input("Ask a question about Gabelli's MSAIB Program..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate and show assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            try:
                results = retrieve_hybrid(prompt, top_k=5)
                answer = generate_answer(prompt, results)
            except Exception as e:
                answer = f"⚠️ Something went wrong: {str(e)}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
