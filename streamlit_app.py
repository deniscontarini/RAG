import streamlit as st

st.set_page_config(page_title="Xperiun RAG", page_icon=":material/hub:", layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Visão geral",
            icon=":material/home:",
            help="Etapa 0: documentos carregados de docs/, configurações do pipeline e status de cada onda do RAG.",
        ),
        st.Page(
            "app_pages/chunks.py",
            title="Chunks",
            icon=":material/view_agenda:",
            help="Ondas 2 e 3: chunks de 350 caracteres com overlap de 40. Filtre por documento e selecione um chunk para ver o detalhe.",
        ),
        st.Page(
            "app_pages/retrieval.py",
            title="Busca semântica",
            icon=":material/manage_search:",
            help="Onda 4: digite uma pergunta e veja os K chunks mais similares no Chroma. Sem IA generativa.",
        ),
        st.Page(
            "app_pages/chat.py",
            title="Chat",
            icon=":material/forum:",
            help="Onda 5: pergunta + K chunks enviados ao Claude Opus 5.5. Os chunks aparecem antes da resposta.",
        ),
    ],
    position="top",
)

st.title(page.title, anchor=False)
page.run()
