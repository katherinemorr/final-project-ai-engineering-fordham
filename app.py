#streamlit run app_7.1.py
"""
Gabelli MSAIB RAG Chatbot — Streamlit App
Converted from RAG_system_for_claude.ipynb
"""

import os
import json
import asyncio
import warnings
import streamlit as st

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gabelli MSAIB Assistant",
    page_icon="🎓",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Maroon accent for Fordham branding */
:root { --fordham: #8B1A2B; }

.stApp { background: #f9f8f6; }

h1 { color: var(--fordham) !important; }

/* Chat bubbles */
.user-bubble {
    background: var(--fordham);
    color: white;
    border-radius: 16px 16px 4px 16px;
    padding: 10px 14px;
    margin: 4px 0 4px 15%;
    word-wrap: break-word;
}
.assistant-bubble {
    background: white;
    border: 1px solid #e0dbd3;
    border-radius: 16px 16px 16px 4px;
    padding: 10px 14px;
    margin: 4px 15% 4px 0;
    word-wrap: break-word;
}
.source-tag {
    display: inline-block;
    background: #f0ece6;
    border: 1px solid #ccc;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.78em;
    margin: 2px;
    color: #444;
}
.status-badge {
    font-size: 0.75em;
    color: #888;
    padding: 2px 0;
}
</style>
""", unsafe_allow_html=True)

# ── Defaults (no longer user-configurable in sidebar) ─────────────────────────
openai_key = os.environ.get("OPENAI_API_KEY", "")
#base_dir   = "/Users/kmorris22/final-project-ai-engineering-fordham/RAG/data"
alpha      = 0.7
top_k      = 5

# This looks for the "data" folder 
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(current_dir, "RAG", "data")





# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Gabelli MSAIB Assistant")
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.rerun()

    st.caption("Gabelli School of Business · Fordham University")

# ── Load heavy dependencies only once ─────────────────────────────────────────
@st.cache_resource(show_spinner="Loading knowledge base…")
def load_index(data_dir: str):
    import numpy as np
    import pandas as pd
    from rank_bm25 import BM25Okapi

    embeddings = np.load(f"{data_dir}/combined_embeddings.npy")
    meta = pd.read_csv(f"{data_dir}/combined_meta.csv")
    corpus = meta["enriched_text"].fillna("").tolist()
    tokenized = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    return embeddings, meta, bm25


def get_retriever(data_dir: str):
    """Returns retrieve_hybrid bound to the loaded index."""
    import numpy as np
    import pandas as pd
    import litellm

    embeddings, meta, bm25 = load_index(data_dir)

    def embed_query(query: str) -> "np.ndarray":
        resp = litellm.embedding(model="text-embedding-3-small", input=[query])
        return np.array(resp.data[0]["embedding"])

    def retrieve_hybrid(query: str, k: int = 5, a: float = 0.7) -> "pd.DataFrame":
        qv = embed_query(query)
        sem = embeddings @ qv
        sem = (sem - sem.min()) / (sem.max() - sem.min() + 1e-10)

        tok = query.lower().split()
        bm = bm25.get_scores(tok)
        bm = (bm - bm.min()) / (bm.max() - bm.min() + 1e-10)

        hybrid = a * sem + (1 - a) * bm
        top = np.argsort(hybrid)[::-1][:k]
        res = meta.iloc[top].copy()
        res["score"] = hybrid[top]
        res["semantic_score"] = sem[top]
        res["bm25_score"] = bm[top]
        return res

    return retrieve_hybrid


# ── Build / rebuild the agent when settings change ────────────────────────────
@st.cache_resource(show_spinner="Initialising agent…")
def build_agent(openai_key: str, data_dir: str):
    """Returns (gabelli_agent, retrieve_hybrid_fn)."""
    os.environ["OPENAI_API_KEY"] = openai_key

    from agents import Agent, function_tool
    import pandas as pd

    retrieve_hybrid = get_retriever(data_dir)

    # We store retrieve_hybrid in closure so tools can access it
    @function_tool
    def search_knowledge_base(query: str, top_k: int = 5) -> str:
        """
        Search the Fordham Gabelli knowledge base using hybrid retrieval
        (semantic + BM25).  Returns the most relevant chunks together with
        source labels and URLs so the agent can cite them.

        Call this tool up to 3 times with progressively refined queries if
        the initial results have a max_score below 0.5 or do not answer the question.

        Args:
            query:  The student's question or search terms.
            top_k:  Number of chunks to retrieve (default 5).

        Returns:
            A JSON string with keys chunks, sources, and max_score.
        """
        results = retrieve_hybrid(query, k=top_k)
        chunks, sources, seen = [], [], set()

        for rank, (_, row) in enumerate(results.iterrows(), 1):
            label = row["course_title"] if pd.notna(row.get("course_title")) else row["title"]
            url = row["url"]
            chunks.append({"rank": rank, "label": label, "url": url,
                            "score": round(float(row["score"]), 4),
                            "content": row["chunk_content"]})
            if url not in seen:
                seen.add(url)
                sources.append({"label": label, "url": url,
                                 "markdown_link": f"[{label}]({url})"})

        max_score = round(float(results["score"].max()), 4) if len(results) else 0.0
        return json.dumps({"chunks": chunks, "sources": sources, "max_score": max_score},
                          ensure_ascii=False)

    @function_tool
    def ask_user_for_clarification(question: str) -> str:
        """
        Ask the student a clarifying question when their query is too vague
        to retrieve useful results.  Use this BEFORE searching if the question
        lacks enough specificity.

        Args:
            question: A concise, specific follow-up question for the student.

        Returns:
            A placeholder — the Streamlit UI handles actual clarification.
        """
        # In Streamlit, clarification is surfaced to the user via session state.
        # We return a sentinel so the agent can continue; the UI handles display.
        st.session_state["pending_clarification"] = question
        return f"[Awaiting clarification: {question}]"

    SYSTEM_PROMPT = """
You are a helpful and accurate assistant for the Masters of Science in Artificial
Intelligence in Business (MSAIB) program at Fordham University's Gabelli School of Business.

## Answering strategy — follow this order every time:

1. **Check conversation history first.**
   If the student has already provided relevant context, use it for your search query.

2. **Clarify before searching if the query is too vague.**
   If the question lacks enough specificity call `ask_user_for_clarification` with
   one concise follow-up question. Incorporate the reply into your search query.
   Do NOT ask if the question is already specific or history already provides context.

3. **Search the knowledge base.**
   Call `search_knowledge_base` with the best query you can construct.

4. **Re-search if results are weak.**
   Research with a custom query if you need more info to answer the question. 
   If `max_score` < 0.5 or results don't answer the question, search again with a
   rephrased query. You may search up to 3 times in total.

5. **Compose your answer from the retrieved chunks only.**
   Do NOT invent information not present in the returned context. 

6. **Fallback — only if all searches fail.**
   Respond: "I'm sorry, I don't have that information. Please contact
   admissionsgb@fordham.edu for more details."

## Source citation
End every substantive answer with a **Sources** section listing unique sources as
numbered Markdown hyperlinks, e.g.:

**Sources**
1. [Large Language Models and Generative AI](https://bulletin.fordham.edu/...)
2. [Graduate Admissions Requirements](https://www.fordham.edu/...)
""".strip()

    agent = Agent(
        name="Gabelli RAG Assistant",
        instructions=SYSTEM_PROMPT,
        model="gpt-5-mini",
        tools=[search_knowledge_base, ask_user_for_clarification],
    )
    return agent, retrieve_hybrid


# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # display messages
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []   # agent context
if "pending_clarification" not in st.session_state:
    st.session_state.pending_clarification = None

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🎓 Gabelli MSAIB Assistant")
st.caption("Ask anything about the MS in AI in Business program at Fordham University.")

# ── Guard: require API key & valid path ───────────────────────────────────────
if not openai_key:
    st.info("👈 Enter your OpenAI API key in the sidebar to get started.")
    st.stop()

if not os.path.isdir(base_dir):
    st.warning(f"Data directory not found: `{base_dir}`\n\nUpdate the path in the sidebar.")
    st.stop()

# ── Load resources ─────────────────────────────────────────────────────────────
try:
    agent, retrieve_hybrid = build_agent(openai_key, base_dir)
except Exception as e:
    st.error(f"Failed to initialise agent: {e}")
    st.stop()

# ── Render chat history ────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="assistant-bubble">{msg["content"]}</div>', unsafe_allow_html=True)
        if msg.get("sources"):
            cols = st.columns(len(msg["sources"]) if len(msg["sources"]) <= 4 else 4)
            for i, src in enumerate(msg["sources"][:4]):
                with cols[i % 4]:
                    st.markdown(f'<span class="source-tag">🔗 {src["label"][:28]}</span>',
                                unsafe_allow_html=True)

# ── Pending clarification banner ──────────────────────────────────────────────
if st.session_state.pending_clarification:
    st.info(f"🤔 **The assistant needs clarification:** {st.session_state.pending_clarification}")

# ── Chat input ─────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask about courses, admissions, requirements…")

if user_input:
    # Clear any previous clarification
    st.session_state.pending_clarification = None

    # Display user bubble immediately
    st.markdown(f'<div class="user-bubble">{user_input}</div>', unsafe_allow_html=True)
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.conversation_history.append({"role": "user", "content": user_input})

    # ── Run agent ──────────────────────────────────────────────────────────────
    from agents import Runner

    async def run_agent():
        return await Runner.run(agent, input=st.session_state.conversation_history)

    with st.spinner("Searching knowledge base…"):
        try:
            result = asyncio.run(run_agent())
        except Exception as e:
            st.error(f"Agent error: {e}")
            st.stop()

    answer = result.final_output
    st.session_state.conversation_history.append({"role": "assistant", "content": answer})

    # ── Extract sources from tool outputs ──────────────────────────────────────
    from agents.items import ToolCallOutputItem
    sources = []
    search_count = 0
    for item in result.new_items:
        if isinstance(item, ToolCallOutputItem):
            try:
                parsed = json.loads(item.output)
                if "sources" in parsed:
                    search_count += 1
                    for s in parsed["sources"]:
                        if s["url"] not in {x["url"] for x in sources}:
                            sources.append(s)
            except (json.JSONDecodeError, AttributeError):
                pass

    # ── Display assistant response ─────────────────────────────────────────────
    st.markdown(f'<div class="assistant-bubble">{answer}</div>', unsafe_allow_html=True)
    if sources:
        cols = st.columns(min(len(sources), 4))
        for i, src in enumerate(sources[:4]):
            with cols[i % 4]:
                st.markdown(f'<span class="source-tag">🔗 {src["label"][:28]}</span>',
                            unsafe_allow_html=True)

    # ── Persist to session ─────────────────────────────────────────────────────
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

    # Show clarification if agent triggered it
    if st.session_state.pending_clarification:
        st.info(f"🤔 **Clarification needed:** {st.session_state.pending_clarification}")
