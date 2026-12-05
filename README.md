# Simple AI Assistance

A Python command-line assistant for asking questions about the Zorvex Technologies knowledge base. It streams replies, searches the included policy documents, and saves conversations locally so you can resume them later.

## Quick start

Use Python 3.11 and run these commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell, use `py -3.11` to create the environment, `.venv\Scripts\Activate.ps1` to activate it, and `Copy-Item .env.example .env` to copy the template.

In `.env`, set `BASE_URL`, `API_KEY`, `MODEL`, and `EMBEDDING_MODEL` for your provider. You need a provider that supports OpenAI-compatible streaming chat completions with tool calling and an embeddings endpoint. The remaining defaults use the included documents and keep generated data local.

```bash
python simple_ai_assistant.py
```

On first launch, the assistant sends the included policy passages to the configured embeddings endpoint and writes the vectors to `vector_store.json`. Later launches reuse the cache. Delete that generated file and restart after editing the documents or switching embedding models.

## Try it

Ask “What does the leave policy say about annual leave?” or “What does the travel policy say about expense reimbursement?” The assistant is prompted to cite policy answers using the document filename and chunk ID, and to say when the excerpts don't answer the question.

- `/new` starts a new conversation.
- `/chats` lists saved conversations.
- `/resume` opens a saved conversation.
- `quit` exits the assistant.

## How it works

- `simple_ai_assistant.py` streams model responses and handles up to five rounds of tool calls.
- `tools.py` exposes knowledge-base search, time, and weather tools to the model.
- `rag.py` splits the text documents in `knowledge_base/` into sections and returns the three passages with the highest cosine similarity to the query.
- `memory.py` stores and reloads conversations from `CHAT_FOLDER`.
- `code snippets/` contains standalone experiments, including a Chroma example.

Search currently returns the top passages without a relevance cutoff. The model writes the citations and decides whether the retrieved text supports an answer.

The local configuration, chat history, vector cache, and experimental Chroma database are ignored by Git. Keep your provider key in `.env`.
