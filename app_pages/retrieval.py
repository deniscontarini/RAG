import streamlit as st

from rag.config import MAX_QUESTION_CHARS, TOP_K
from rag.state import get_vectorstore
from rag.ui import chunks_to_records, render_retrieved_chunks, require_openai_key
from rag.vectorstore import search

st.caption(f"Digite uma pergunta para ver os {TOP_K} chunks mais similares no Chroma. Aqui ainda não há IA generativa, só busca semântica.")

if not require_openai_key():
    st.stop()

question = st.chat_input("Pergunte algo sobre os documentos da Xperiun", max_chars=MAX_QUESTION_CHARS)
if question:
    st.session_state.retrieval_last = {
        "question": question,
        "records": chunks_to_records(search(get_vectorstore(), question)),
    }

last = st.session_state.get("retrieval_last")
if last:
    with st.chat_message("user"):
        st.markdown(last["question"])
    with st.chat_message("assistant", avatar=":material/manage_search:"):
        st.markdown(f"**{len(last['records'])} chunks mais similares** (similaridade de cosseno, de 0 a 1):")
        render_retrieved_chunks(last["records"])
else:
    st.info("Exemplo: *Qual é o índice de reajuste dos contratos com fornecedores?*", icon=":material/lightbulb:")
