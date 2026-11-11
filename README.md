# Simple AI Assistance

A small Python project with two parts:

1. **AI assistant** (`simple_ai_assistant.py`): a command-line chat agent with streaming responses and tool calling. It can chain up to 5 tool calls per question.
2. **Chunk search** (`code snippets/chunk_search.py`): a simple RAG building block. It splits `.txt` files into chunks, creates embeddings, caches them in a JSON file, and finds the most relevant chunks for a query using cosine similarity.

It works with any OpenAI-compatible API through a custom `BASE_URL`.

## Project structure

```
Simple-AI-Assistance/
├── simple_ai_assistant.py   # CLI chat agent
├── tools.py                 # Tool definitions (TOOLS) and run_tool()
├── utilities/
│   └── utilities.py         # Helpers such as log()
├── code snippets/
│   └── chunk_search.py      # Embedding-based chunk search
├── .env                     # Your settings (not committed)
├── .env.example             # Template for .env
└── requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai python-dotenv numpy
```

Create a `.env` file (copy from `.env.example`) and fill it in:

```env
BASE_URL=https://your-provider.example/v1
API_KEY=your-api-key
MODEL=your-chat-model
EMBEDDING_MODEL=your-embedding-model
KB_FOLDER=knowledge_base
VECTOR_STORE_FILE=vector_store.json
```

## Usage

**Run the assistant**

```bash
python3 simple_ai_assistant.py
```

Type your question at the prompt. Type `exit`, `bye`, `goodbye` or `quit` to leave.

**Run chunk search**

1. Put your `.txt` files in the folder set as `KB_FOLDER`.
2. Run:

```bash
python3 "code snippets/chunk_search.py"
```

The first run creates embeddings and saves them to `VECTOR_STORE_FILE`. Later runs load the saved file. If you change the knowledge base, delete the vector store file so it is rebuilt.

## How it works

- **Assistant:** sends the conversation to the model with the tool list. If the model asks for a tool, the tool runs, its result is added to the conversation, and the model continues until it gives a final answer or reaches the step limit.
- **Chunk search:** each blank-line-separated section of a document becomes a chunk. Chunks and queries are embedded, and the top matches are ranked by cosine similarity.

## Notes

- Never commit `.env` or share your API key.
- The system prompt limits answers to under 20 words. Edit it in `simple_ai_assistant.py` to change that.

## Roadmap

- Use `search()` from chunk search as a tool in the assistant, so answers come from your documents.