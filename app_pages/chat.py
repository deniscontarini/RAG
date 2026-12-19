import uuid

import anthropic
import streamlit as st

from rag.config import CLAUDE_MODEL, MAX_QUESTION_CHARS, TOP_K
from rag.generation import RefusalError, stream_answer
from rag.state import get_claude_client, get_vectorstore
from rag.ui import chunks_to_records, render_retrieved_chunks, require_openai_key
from rag.vectorstore import search

st.caption(f"Sua pergunta e os {TOP_K} chunks recuperados vão para o {CLAUDE_MODEL}. Os chunks aparecem primeiro para você conferir a busca.")

if not require_openai_key():
    st.stop()

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
messages = st.session_state.chat_messages

with st.sidebar:
    st.button("Nova conversa", icon=":material/edit_square:", width="stretch", on_click=messages.clear)


def render_chunks_step(records: list[dict], expanded: bool) -> None:
    with st.expander(f"{len(records)} chunks recuperados", icon=":material/manage_search:", expanded=expanded):
        render_retrieved_chunks(records)


for msg in messages:
    with st.chat_message(msg["role"]):
        if msg.get("chunks"):
            render_chunks_step(msg["chunks"], expanded=False)
        st.markdown(msg["content"])

question = st.chat_input(
    "Pergunte sobre contratos, preços, fornecedores...", max_chars=MAX_QUESTION_CHARS, submit_mode="disable"
)
if question:
    messages.append({"id": uuid.uuid4().hex, "role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        # 1) Retrieval: os K chunks são exibidos antes da resposta (requisito do PRD).
        results = search(get_vectorstore(), question)
        records = chunks_to_records(results)
        render_chunks_step(records, expanded=True)

        # 2) Generation: system prompt + pergunta + K chunks para o Claude.
        try:
            answer = st.write_stream(stream_answer(get_claude_client(), question, results))
        except RefusalError as exc:
            answer = f"O modelo não respondeu a esta pergunta: {exc}"
            st.warning(answer, icon=":material/block:")
        except anthropic.AuthenticationError:
            answer = "Falha de autenticação na API do Claude. Confira `ANTHROPIC_API_KEY` no `.env`."
            st.error(answer, icon=":material/key:")
        except anthropic.RateLimitError:
            answer = "Limite de requisições da API do Claude atingido. Tente de novo em instantes."
            st.error(answer, icon=":material/hourglass:")
        except anthropic.APIStatusError as exc:
            answer = f"Erro da API do Claude ({exc.status_code}): {exc.message}"
            st.error(answer, icon=":material/error:")
        except anthropic.APIConnectionError:
            answer = "Não foi possível conectar à API do Claude. Verifique sua conexão."
            st.error(answer, icon=":material/wifi_off:")

    messages.append({"id": uuid.uuid4().hex, "role": "assistant", "content": answer, "chunks": records})
