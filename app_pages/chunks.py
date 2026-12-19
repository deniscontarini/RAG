import pandas as pd
import streamlit as st

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE
from rag.state import get_chunks, get_vectorstore
from rag.ui import require_openai_key

st.caption(f"Chunks de até {CHUNK_SIZE} caracteres com overlap de {CHUNK_OVERLAP}, gerados com o RecursiveCharacterTextSplitter do LangChain.")

chunks = get_chunks()
if not chunks:
    st.error("Nenhum chunk foi gerado. Verifique se há PDFs com texto na pasta docs/.", icon=":material/error:")
    st.stop()

df = pd.DataFrame(
    [
        {
            "Chunk": c.metadata["chunk_id"],
            "Documento": c.metadata["source"],
            "Página": c.metadata["page"],
            "Caracteres": c.metadata["chars"],
            "Início": c.metadata.get("start_index"),
            "Texto": c.page_content,
        }
        for c in chunks
    ]
)

with st.container(horizontal=True):
    st.metric("Total de chunks", len(df), border=True)
    st.metric("Documentos", df["Documento"].nunique(), border=True)
    st.metric("Tamanho médio", f"{df['Caracteres'].mean():.0f} caracteres", border=True)
    st.metric("Maior chunk", f"{df['Caracteres'].max()} caracteres", border=True)

st.subheader("Chunks por documento", anchor=False)
st.bar_chart(
    df.groupby("Documento").size().rename("Chunks"),
    horizontal=True,
    alt="Quantidade de chunks gerados por documento PDF",
)

st.subheader("Explorar chunks", anchor=False)
docs = sorted(df["Documento"].unique())
selected_docs = st.pills("Filtrar por documento", docs, selection_mode="multi", default=docs)
search_text = st.text_input("Filtrar por texto", placeholder="Ex.: reajuste, IPCA, multa...")

view = df[df["Documento"].isin(selected_docs)]
if search_text:
    view = view[view["Texto"].str.contains(search_text, case=False, regex=False)]
st.caption(f"{len(view)} de {len(df)} chunks. Clique em uma linha para ver o chunk completo.")

event = st.dataframe(
    view,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "Chunk": st.column_config.NumberColumn(width="small"),
        "Página": st.column_config.NumberColumn(width="small"),
        "Caracteres": st.column_config.ProgressColumn(min_value=0, max_value=CHUNK_SIZE, format="%d", width="small"),
        "Início": st.column_config.NumberColumn("Posição na página", width="small"),
        "Texto": st.column_config.TextColumn(width="large"),
    },
    key="chunks_table",
)

if event.selection.rows:
    row = view.iloc[event.selection.rows[0]]
    with st.container(border=True):
        st.markdown(f"**Chunk {row['Chunk']}** · {row['Documento']} · página {row['Página']} · {row['Caracteres']} caracteres")
        st.text(row["Texto"])

st.subheader("Embeddings", anchor=False)
st.caption("Os embeddings são gerados com a OpenAI e guardados no Chroma em memória enquanto o app estiver rodando.")
if require_openai_key():
    if st.button("Gerar embeddings e carregar no Chroma", icon=":material/memory:"):
        store = get_vectorstore()
        st.success(f"{store._collection.count()} chunks indexados no Chroma.", icon=":material/check_circle:")
