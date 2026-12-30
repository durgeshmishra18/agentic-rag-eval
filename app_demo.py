import os
import requests
import streamlit as st

API_BASE = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Evaluated Agentic RAG",
    page_icon="🧠",
    layout="wide",
)


def get_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        r.raise_for_status()
        return r.json(), None
    except Exception as e:
        return None, str(e)


def list_documents():
    try:
        r = requests.get(f"{API_BASE}/v1/documents", timeout=10)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list):
            return data, None
        return data.get("documents", data.get("items", [])), None
    except Exception as e:
        return [], str(e)


def ingest_file(uploaded_file):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    r = requests.post(f"{API_BASE}/v1/documents/ingest", files=files, timeout=120)
    r.raise_for_status()
    return r.json()


def delete_document(doc_id: str):
    r = requests.delete(f"{API_BASE}/v1/documents/{doc_id}", timeout=30)
    r.raise_for_status()
    return r.json() if r.text else {"status": "deleted"}


def query_rag(question: str, top_k: int = 5):
    payload = {"query": question, "top_k": top_k}
    r = requests.post(f"{API_BASE}/v1/query", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def retrieve_chunks(question: str, top_k: int = 5):
    payload = {"query": question, "top_k": top_k}
    r = requests.post(f"{API_BASE}/v1/retrieve", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.title("⚙️ System & Docs")
    health, health_err = get_health()

    if health:
        st.success(f"API Online · {health.get('status', 'ok').upper()}")
        col = health.get("collection", {})
        c1, c2 = st.columns(2)
        c1.metric("Qdrant", "OK" if health.get("qdrant_ok") else "Down")
        c2.metric("Indexed Chunks", col.get("points_count", 0))
        st.caption(
            f"**LLM:** `{health.get('llm_provider')}` / `{health.get('llm_model')}`  \n"
            f"**Reranker:** `{health.get('reranker_model') if health.get('reranker_enabled') else 'Disabled'}`"
        )
    else:
        st.error("API Offline")
        st.caption(f"Could not reach `{API_BASE}`: {health_err}")

    st.divider()
    st.subheader("📄 Upload Document")
    uploaded = st.file_uploader("PDF, Markdown, or TXT", type=["pdf", "md", "txt"])
    if uploaded and st.button("Ingest Document", use_container_width=True, type="primary"):
        with st.spinner(f"Ingesting {uploaded.name}..."):
            try:
                res = ingest_file(uploaded)
                st.success(f"Ingested **{uploaded.name}**")
                with st.expander("Ingestion response"):
                    st.json(res)
                st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()
    st.subheader("📚 Indexed Documents")
    docs, docs_err = list_documents()
    if docs_err:
        st.caption(f"Unable to list documents: {docs_err}")
    elif not docs:
        st.info("No documents indexed yet. Upload one above to start.")
    else:
        for d in docs:
            doc_id = d.get("doc_id") or d.get("id") or ""
            name = d.get("filename") or d.get("source") or doc_id or "document"
            cols = st.columns([4, 1])
            cols[0].write(f"• `{name}`")
            if doc_id and cols[1].button("🗑️", key=f"del_{doc_id}", help="Delete document"):
                try:
                    delete_document(doc_id)
                    st.rerun()
                except Exception as e:
                    st.error(f"Delete failed: {e}")

    st.divider()
    top_k = st.slider("Top-K Retrieval Chunks", min_value=1, max_value=10, value=5)


st.title("Evaluated Agentic RAG Service")
st.caption(
    "Hybrid Qdrant Search (Dense + BM25 RRF) · Cross-Encoder Reranking · Claim-Level Citation Verification"
)

tab_chat, tab_retrieve = st.tabs(["💬 Ask (Agentic RAG)", "🔍 Retrieval Inspector"])

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander(f"Verified Citations ({len(msg['citations'])})"):
                    for i, c in enumerate(msg["citations"], 1):
                        if isinstance(c, str):
                            st.markdown(f"**[{i}]** `{c}`")
                        else:
                            st.markdown(f"**[{i}]**")
                            st.json(c)
            if msg.get("raw"):
                with st.expander("Raw API Response"):
                    st.json(msg["raw"])

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving, reranking, generating & verifying citations..."):
                try:
                    data = query_rag(prompt, top_k=top_k)
                    answer = data.get("answer") or data.get("response") or str(data)
                    citations = data.get("citations") or data.get("sources") or []
                    st.markdown(answer)
                    if citations:
                        with st.expander(f"Verified Citations ({len(citations)})"):
                            for i, c in enumerate(citations, 1):
                                if isinstance(c, str):
                                    st.markdown(f"**[{i}]** {c}")
                                else:
                                    st.json(c)
                    with st.expander("Raw API Response"):
                        st.json(data)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "citations": citations, "raw": data}
                    )
                except Exception as e:
                    err_msg = f"Request failed: `{e}`"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})

with tab_retrieve:
    st.subheader("Inspect Hybrid Search + Reranking")
    q = st.text_input(
        "Test retrieval query", placeholder="e.g., How does RRF combine dense and sparse search?"
    )
    if st.button("Run Retrieval", type="primary") and q.strip():
        with st.spinner("Searching Qdrant..."):
            try:
                res = retrieve_chunks(q.strip(), top_k=top_k)
                chunks = res.get("results") or res.get("chunks") or res.get("documents") or []
                if not chunks:
                    st.warning("No chunks returned.")
                    st.json(res)
                else:
                    for idx, ch in enumerate(chunks, 1):
                        score = ch.get("score") or ch.get("rerank_score") or ch.get("rrf_score")
                        src = (
                            ch.get("source")
                            or ch.get("filename")
                            or ch.get("metadata", {}).get("source", "unknown")
                        )
                        title = f"#{idx} · {src}" + (
                            f" (score: {score:.4f})" if isinstance(score, (int, float)) else ""
                        )
                        with st.expander(title, expanded=(idx <= 2)):
                            text = ch.get("text") or ch.get("content") or ch.get("page_content")
                            if text:
                                st.write(text)
                            st.json(ch)
            except Exception as e:
                st.error(f"Retrieval failed: {e}")
