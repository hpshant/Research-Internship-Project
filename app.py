import hashlib
import importlib.util

import streamlit as st

from src.analysis import extract_answer, retrieve, summarize
from src.documents import chunk_pages, read_document

st.set_page_config(page_title="Document Intelligence", page_icon="📄", layout="wide")
st.title("Document Intelligence Studio")
st.write("Summarize documents and ask questions with passages you can trace back to the source.")

ai_available = all(importlib.util.find_spec(name) for name in ("sentence_transformers", "transformers", "torch"))

with st.sidebar:
    st.header("Workspace settings")
    summary_length = st.select_slider("Summary length", options=[3, 5, 8, 12], value=5)
    mode = st.radio("Question answering", ["Extractive", "AI generated"], disabled=not ai_available)
    if not ai_available:
        st.caption("For AI mode, install requirements-ai.txt locally. See README.")
    st.caption("AI mode downloads models on first use and needs additional memory.")
    st.caption("Supported files: PDF, DOCX, TXT. Maximum 20 MB.")


@st.cache_data(show_spinner=False)
def prepare(data: bytes, name: str):
    pages = read_document(data, name)
    return pages, chunk_pages(pages)


@st.cache_data(show_spinner=False)
def make_summary(pages, length):
    return summarize(pages, length)


uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"])
if uploaded is None:
    st.info("Upload a document to get started.")
    st.stop()
data = uploaded.getvalue()
if len(data) > 20 * 1024 * 1024:
    st.error("Please choose a file smaller than 20 MB.")
    st.stop()
try:
    with st.spinner("Reading document…"):
        pages, chunks = prepare(data, uploaded.name)
except Exception as exc:
    st.error(f"Could not read the document: {exc}")
    st.stop()

document_id = hashlib.sha256(data).hexdigest()
if st.session_state.get("document_id") != document_id:
    st.session_state.document_id = document_id
    st.session_state.messages = []

columns = st.columns(3)
columns[0].metric("Text sections", len(pages))
columns[1].metric("Words", f"{sum(len(p.text.split()) for p in pages):,}")
columns[2].metric("Passages", len(chunks))

summary_tab, qa_tab, preview_tab = st.tabs(["Summary", "Ask a question", "Document preview"])
with summary_tab:
    st.subheader("Extractive summary")
    summary = make_summary(pages, summary_length)
    for sentence in summary:
        st.write("• " + sentence)
    st.download_button("Download summary", "\n\n".join(summary), file_name="summary.txt", mime="text/plain")

with qa_tab:
    st.subheader("Ask about this document")
    if st.button("Clear conversation"):
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["text"])
            for source in message.get("sources", []):
                st.caption(source)
    question = st.chat_input("Enter a question about the document")
    if question:
        st.session_state.messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding supporting passages…"):
                    if mode == "AI generated" and ai_available:
                        from src.ai import semantic_retrieve, generate_answer
                        matches = semantic_retrieve(question, chunks)
                        answer = generate_answer(question, "\n".join(c.text for c, _ in matches)) if matches else "No supporting passage found."
                    else:
                        matches = retrieve(question, chunks)
                        excerpts = extract_answer(question, matches)
                        answer = "\n\n".join(f"{s} [Section {p}]" for p, s in excerpts) or "No matching answer found in the document."
                sources = [f"Section {c.page} · Passage {c.index + 1} · Score {score:.2f}\n{c.text[:300]}…" for c, score in matches]
                st.write(answer)
                for source in sources:
                    st.caption(source)
                st.session_state.messages.append({"role": "assistant", "text": answer, "sources": sources})
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")

with preview_tab:
    for page in pages:
        with st.expander(f"Section {page.number}"):
            st.write(page.text)
