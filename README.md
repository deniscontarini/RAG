# Xperiun RAG

Chat interno da Xperiun em arquitetura RAG (LangChain + Chroma em memória + Claude), com uma página Streamlit para cada etapa.

## Como rodar

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env   # preencha OPENAI_API_KEY e ANTHROPIC_API_KEY
.venv\Scripts\streamlit.exe run streamlit_app.py
```

Para o Claude, em vez de `ANTHROPIC_API_KEY` você pode usar `ant auth login`.

## Páginas

| Página | Onda | O que mostra |
|---|---|---|
| Visão geral | 0 | PDFs lidos de `docs/`, configuração e credenciais |
| Chunks | 2 e 3 | Total de chunks (350 / overlap 40), filtros, seleção de um chunk e geração dos embeddings |
| Busca semântica | 4 | Pergunta → 3 chunks mais similares (sem IA) |
| Chat | 5 | Pergunta → 3 chunks exibidos primeiro → resposta do `claude-opus-5-5` |

O Chroma não grava nada em disco: o índice existe só enquanto o app estiver rodando.
