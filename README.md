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

On the first policy question, the assistant embeds the included passages and caches the vectors in `vector_store.json`. The cache is rebuilt on the next run if the passages, chunking strategy, embedding model, or provider URL change.

## Try it

Try “How many days of earned leave can I carry forward?” or “How soon are approved travel claims paid?” Ordinary chat and greetings work directly. Policy questions are routed to the knowledge base automatically. Each policy answer is an excerpt with a filename and passage ID. You can find the excerpt in the named file under `knowledge_base/`. If the assistant cannot provide validated evidence, it says “I could not find this in the knowledge base.”

- `/policy <question>` explicitly searches the company knowledge base.
- `/general <question>` explicitly uses streaming general chat with the time and weather tools.
- `/new` starts a new conversation.
- `/chats` lists saved conversations.
- `/resume` opens a saved conversation.
- `quit` exits the assistant.

## How it works

- `simple_ai_assistant.py` routes policy questions through retrieval. It streams general chat and handles up to five tool-call rounds in that mode.
- `policy.py` resolves relevant follow-ups using the previous policy question, retrieves passages, and checks every selected sentence against its cited passage. The annual casual-leave allowance is read directly from its named policy section.
- `rag.py` ranks passages by cosine similarity. Set `KB_CHUNKING=section` to try heading-plus-sentence chunks. The default uses whole paragraphs.
- `tools.py` provides the time and weather tools for general chat.
- `memory.py` stores and reloads conversations from `CHAT_FOLDER`.
- `code snippets/` contains standalone experiments, including a Chroma example.

The citation check verifies that the quoted sentence belongs to a retrieved passage. The model judges whether that sentence answers the question, so a genuine citation can still be irrelevant.

The local configuration, chat history, vector cache, and experimental Chroma database are ignored by Git. Keep your provider key in `.env`.

## Evaluation

The labeled set in `evaluation/questions.tsv` contains 32 answerable questions and 8 unsupported questions. It includes paraphrases and four follow-ups. The answerable cases identify a source file and an expected sentence.

```bash
python -m unittest discover -s evaluation
python evaluate.py
python evaluate.py --embeddings-only
python evaluate.py --live --output /tmp/policy-evaluation.json
```

The offline run uses token-count cosine similarity. The embeddings-only run uses the configured embedding model. Both use the labeled standalone query for each follow-up and measure whether the expected sentence appears in the top three passages. The live run adds model-based follow-up rewriting, exact gold-sentence citation counts, and correct abstentions. The JSON report includes individual answers and citations for manual review of relevance and completeness.

| Chunking strategy | Offline token counts | Local `nomic-embed-text` |
| --- | --- | --- |
| Whole paragraph | 28/32 (87.5%) | 32/32 (100%) |
| Heading plus one sentence | 29/32 (90.6%) | 32/32 (100%) |

The default remains whole-paragraph retrieval because both strategies found the expected sentence for every answerable question with the local embedding model, and the paragraph strategy indexes 32 passages instead of 64.

For a provider that supports the optional `reasoning_effort` chat parameter, you can set `POLICY_REASONING_EFFORT` in `.env`. For example, Ollama accepts `none` to disable thinking for compatible models. [Ollama OpenAI compatibility reference](https://docs.ollama.com/api/openai-compatibility)
