import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re

from openai import OpenAI, OpenAIError

from policy import answer_question, complete_with
from rag import KnowledgeBase, STRATEGIES, load_documents

DATASET = Path(__file__).parent / "evaluation" / "questions.tsv"


def load_cases(documents):
    sources = {document["source"]: document["text"] for document in documents}
    with DATASET.open(encoding="utf-8", newline="") as dataset:
        cases = list(csv.DictReader(dataset, delimiter="\t"))
    for case in cases:
        if bool(case["source"]) != bool(case["evidence"]):
            raise ValueError(f"Incomplete evidence label for question {case['id']}")
        if case["evidence"] and case["evidence"] not in sources.get(case["source"], ""):
            raise ValueError(f"Evidence label missing from corpus for question {case['id']}")
    return cases


def lexical_encoder(documents):
    def tokens(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    vocabulary = sorted({token for document in documents for token in tokens(document["text"])})

    def encode(texts):
        vectors = []
        for text in texts:
            counts = Counter(tokens(text))
            vectors.append([counts[word] for word in vocabulary])
        return vectors

    return encode


def score_cases(cases, knowledge_base, complete=None):
    totals = Counter()
    details = []
    for case in cases:
        gold = case["evidence"]
        retrieved = []

        def search(query):
            retrieved.extend(knowledge_base.search(query))
            return retrieved

        if complete is None:
            search(case["standalone"] or case["question"])
            answer = []
        else:
            answer = answer_question(case["question"], search, complete, case["previous_question"])

        retrieved_gold = bool(gold) and any(
            passage["source"] == case["source"] and gold in passage["text"] for passage in retrieved
        )
        cited_gold = bool(gold) and any(
            item["citation"].startswith(case["source"] + "#") and item["quote"] == gold for item in answer
        )
        totals["supported" if gold else "unsupported"] += 1
        totals["gold_passage_in_top_3"] += retrieved_gold
        if complete is not None:
            totals["answers_with_gold_citation"] += cited_gold
            totals["correct_abstentions"] += not gold and not answer
        details.append({
            "id": case["id"],
            "question": case["question"],
            "gold_in_top_3": retrieved_gold if gold else None,
            "retrieved": [passage["citation_id"] for passage in retrieved],
            "answer": answer if complete is not None else None,
            "cited_gold": cited_gold if gold and complete is not None else None,
        })
    return dict(totals), details


def main():
    parser = argparse.ArgumentParser(description="Compare policy retrieval strategies on labeled questions.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Use configured embeddings and chat model.")
    mode.add_argument("--embeddings-only", action="store_true", help="Measure semantic retrieval without chat.")
    parser.add_argument("--output", type=Path, help="Save metrics and per-question results as JSON.")
    args = parser.parse_args()

    documents = load_documents(Path(__file__).parent / "knowledge_base")
    cases = load_cases(documents)
    report = {"mode": "offline token-count cosine", "strategies": {}}

    options = {}
    complete = None
    if args.live or args.embeddings_only:
        report["mode"] = "live answer evaluation" if args.live else "semantic retrieval only"
        report["embedding_model"] = os.getenv("EMBEDDING_MODEL")
    else:
        options["embed"] = lexical_encoder(documents)

    if args.live:
        client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"), timeout=60, max_retries=0)
        report["chat_model"] = os.getenv("MODEL")
        report["reasoning_effort"] = os.getenv("POLICY_REASONING_EFFORT")

        def complete(instruction, data):
            return complete_with(client, instruction, data)

    print(report["mode"], flush=True)
    for strategy in STRATEGIES:
        print(f"Evaluating {strategy} strategy...", flush=True)
        knowledge_base = KnowledgeBase(documents, strategy, **options)
        metrics, details = score_cases(cases, knowledge_base, complete)
        report["strategies"][strategy] = {"metrics": metrics, "questions": details}
        print(f"{strategy}: {len(knowledge_base.chunks)} chunks")
        print(f"  Gold passage in top 3: {metrics['gold_passage_in_top_3']}/{metrics['supported']}", flush=True)
        if args.live:
            print(f"  Answers citing the gold sentence: {metrics.get('answers_with_gold_citation', 0)}/{metrics['supported']}")
            print(f"  Unsupported questions declined: {metrics.get('correct_abstentions', 0)}/{metrics['unsupported']}")

    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except OpenAIError as error:
        raise SystemExit(f"Model provider request failed ({type(error).__name__}).") from error
