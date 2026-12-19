# Segurança - Xperiun RAG

Revisão feita em 2026-12-19 na branch `seguranca/verificar-vulnerabilidades`.

## Corrigido

| # | Risco | Correção |
|---|---|---|
| 1 | App acessível na rede local/externa (qualquer pessoa usaria as chaves de API pelo chat) | `.streamlit/config.toml` com `server.address = "127.0.0.1"` |
| 2 | Prompt injection: texto de um PDF ou da pergunta podia fechar as tags `<chunk>`/`<pergunta>` | Escape de `<`, `>`, `&` e aspas em `rag/generation.py` + regras de segurança no system prompt |
| 3 | Abuso de custo com perguntas gigantes | `max_chars` nos campos de pergunta (`MAX_QUESTION_CHARS`, padrão 1000) |
| 4 | Telemetria do Chroma enviando dados de uso para fora | `anonymized_telemetry=False` e cliente não persistente |
| 5 | Dependências sem versão fixa | `requirements.txt` com versões fixas e `requirements.lock.txt` com a árvore completa |
| 6 | Risco de versionar arquivos de segredo | `.gitignore` cobre `.env`, `.env.*`, `*.pem`, `*.key` e `.streamlit/secrets.toml` |

Verificado também: nenhuma chave de API está no histórico do git.

## Risco residual (sem correção publicada)

`pip-audit` aponta vulnerabilidades sem versão corrigida em 2026-12-19:

- **chromadb 1.5.9**: CVE-2026-45829, CVE-2026-45833, CVE-2026-45831, CVE-2026-45830. Todas afetam o **servidor HTTP** do Chroma (endpoints `/api/v2/...` e RBAC). Este projeto usa o Chroma **embutido no processo**, sem servidor, então elas não são exploráveis aqui. **Não rode `chroma run`** nem exponha o Chroma como serviço.
- **orjson 3.13.0** (dependência do chromadb): CVE-2026-111186, CVE-2026-111189, CVE-2026-111182, CVE-2026-120506. Exigem que um atacante controle o JSON processado; aqui os dados vêm dos PDFs internos e de usuários locais.

Rode `uvx pip-audit -r requirements.lock.txt` periodicamente e atualize quando houver versão corrigida.

## Boas práticas

- As chaves ficam só no `.env` (fora do git). Se alguma vazar, revogue no painel da OpenAI ou da Anthropic.
- Para compartilhar o app com o time, coloque-o atrás de autenticação (por exemplo `st.login`) antes de mudar `server.address`.
