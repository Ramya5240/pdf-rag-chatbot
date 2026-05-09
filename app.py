"""
PDF RAG Chatbot — Streamlit UI

Run with: streamlit run app.py
"""

import os
import re
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag.pdf_loader import load_pdf
from rag.vector_store import VectorStore
from rag.chain import RAGChain

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

st.markdown("""
<style>
    .stApp { max-width: 1100px; margin: 0 auto; }
    .source-box {
        background: #f8f9ff;
        border: 1px solid #e0e4ff;
        border-left: 3px solid #534AB7;
        border-radius: 6px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 13px;
    }
    .page-badge {
        background: #534AB7;
        color: white;
        border-radius: 4px;
        padding: 1px 8px;
        font-size: 11px;
        font-weight: 600;
    }
    .score-badge {
        background: #e8f5e9;
        color: #2e7d32;
        border-radius: 4px;
        padding: 1px 8px;
        font-size: 11px;
        margin-left: 4px;
    }
    .stat-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 PDF RAG Chatbot")
    st.caption("Powered by Claude + ChromaDB")

    st.divider()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        st.error("No API key found. Add it to ~/.ai-keys/.env")
        st.stop()
    st.success("API key loaded ✅")

    st.divider()
    st.markdown("**Upload a PDF**")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if uploaded_file and api_key:
        if st.button("📥 Process PDF", type="primary", use_container_width=True):
            with st.spinner("Processing PDF..."):
                try:
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    # Load and chunk
                    st.caption("📄 Extracting text...")
                    chunks = load_pdf(tmp_path)

                    # Build vector store
                    st.caption("🔢 Embedding chunks...")
                    collection_name = re.sub(r"[^a-z0-9]", "_", uploaded_file.name.lower())[:50]
                    store = VectorStore(collection_name)
                    store.clear()
                    store.add_chunks(chunks)

                    # Build RAG chain
                    st.session_state.rag_chain = RAGChain(store, api_key=api_key)
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.chunk_count = len(chunks)
                    st.session_state.chat_history = []
                    st.session_state.messages = []

                    os.unlink(tmp_path)
                    st.success(f"✅ Ready! {len(chunks)} chunks indexed.")

                except Exception as e:
                    st.error(f"Error: {str(e)}")

    st.divider()

    if st.session_state.pdf_name:
        st.markdown("**Document loaded**")
        st.markdown(f"📄 `{st.session_state.pdf_name}`")
        st.markdown(f"🧩 `{st.session_state.chunk_count}` chunks indexed")

        if st.button("🗑 Clear & upload new", use_container_width=True):
            st.session_state.rag_chain = None
            st.session_state.pdf_name = None
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()

    st.divider()
    st.markdown("**How RAG works**")
    st.markdown("""
1. PDF → text → chunks
2. Chunks → embeddings (vectors)
3. Stored in ChromaDB
4. Your question → embedding
5. Find similar chunks
6. Claude answers from chunks
    """)

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("📚 Chat with your PDF")

if not st.session_state.rag_chain:
    st.info("👈 Upload a PDF and add your API key in the sidebar to get started.")
    st.stop()

# Display chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📎 {len(msg['sources'])} source chunks used"):
                for src in msg["sources"]:
                    st.markdown(
                        f'<div class="source-box">'
                        f'<span class="page-badge">Page {src["page_num"]}</span>'
                        f'<span class="score-badge">relevance {src["score"]}</span>'
                        f'<br><br>{src["text"][:300]}...'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# Chat input
question = st.chat_input("Ask anything about your PDF...")

if question:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching document and generating answer..."):
            result = st.session_state.rag_chain.ask(
                question,
                chat_history=st.session_state.chat_history,
            )

        st.markdown(result["answer"])

        if result["sources"]:
            with st.expander(f"📎 {len(result['sources'])} source chunks used"):
                for src in result["sources"]:
                    st.markdown(
                        f'<div class="source-box">'
                        f'<span class="page-badge">Page {src["page_num"]}</span>'
                        f'<span class="score-badge">relevance {src["score"]}</span>'
                        f'<br><br>{src["text"][:300]}...'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    # Update history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
    st.session_state.chat_history.append({"role": "user", "content": question})
    st.session_state.chat_history.append({"role": "assistant", "content": result["answer"]})
