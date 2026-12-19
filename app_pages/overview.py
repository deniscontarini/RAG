import pandas as pd
import streamlit as st

from rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLAUDE_MODEL,
    DOCS_DIR,
    OPENAI_EMBEDDING_MODEL,
    TOP_K,
    has_anthropic_key,
    has_openai_key,
)
from rag.state import get_chunks, get_documents, reset_index

st.caption("Chat interno da Xperiun em arquitetura RAG: Retrieval, Augmented e Generation, etapa por etapa.")

documents = get_documents()
chunks = get_chunks()

with st.container(horizontal=True):
    st.metric("Documentos (PDF)", len({d.metadata["source"] for d in documents}), border=True)
    st.metric("Páginas lidas", len(documents), border=True)
    st.metric("Caracteres extraídos", f"{sum(len(d.page_content) for d in documents):,}".replace(",", "."), border=True)
    st.metric("Chunks gerados", len(chunks), border=True)

st.subheader("Documentos em docs/", anchor=False)
if not documents:
    st.error(f"Nenhum PDF com texto foi encontrado em `{DOCS_DIR}`.", icon=":material/error:")
else:
    rows = {}
    for d in documents:
        row = rows.setdefault(d.metadata["source"], {"Arquivo": d.metadata["source"], "Páginas": 0, "Caracteres": 0, "Chunks": 0})
        row["Páginas"] += 1
        row["Caracteres"] += len(d.page_content)
    for c in chunks:
        rows[c.metadata["source"]]["Chunks"] += 1
    st.dataframe(pd.DataFrame(rows.values()), hide_index=True)

st.subheader("Configuração do pipeline", anchor=False)
st.table(
    pd.DataFrame(
        [
            ("Tamanho do chunk", f"{CHUNK_SIZE} caracteres"),
            ("Overlap", f"{CHUNK_OVERLAP} caracteres"),
            ("Modelo de embedding", OPENAI_EMBEDDING_MODEL),
            ("Banco vetorial", "Chroma em memória (some ao parar o app)"),
            ("Chunks retornados (K)", str(TOP_K)),
            ("Modelo de geração", CLAUDE_MODEL),
        ],
        columns=["Parâmetro", "Valor"],
    ).set_index("Parâmetro")
)

st.subheader("Credenciais", anchor=False)
with st.container(horizontal=True):
    if has_openai_key():
        st.success("`OPENAI_API_KEY` configurada", icon=":material/check_circle:")
    else:
        st.warning("`OPENAI_API_KEY` ausente no `.env` (necessária para embeddings)", icon=":material/key:")
    if has_anthropic_key():
        st.success("`ANTHROPIC_API_KEY` configurada", icon=":material/check_circle:")
    else:
        st.info(
            "`ANTHROPIC_API_KEY` ausente no `.env`. O chat ainda funciona se você tiver feito `ant auth login`.",
            icon=":material/key:",
        )

st.button("Reprocessar a pasta docs/", icon=":material/refresh:", on_click=reset_index)
