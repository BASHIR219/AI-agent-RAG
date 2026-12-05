import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from policy import (
    NO_EVIDENCE,
    answer_question,
    format_answer,
    is_policy_question,
    lookup_policy_fact,
    validate_selection,
)
from rag import KnowledgeBase, create_chunks

DOCUMENT = {"source": "policy.txt", "text": "Travel - Claims\nSubmit receipts. Approved claims are paid in seven days."}
PASSAGE = create_chunks([DOCUMENT], "paragraph")[0]
CITATION = PASSAGE["citation_id"]
QUOTE = "Approved claims are paid in seven days."


class PolicyTests(unittest.TestCase):
    def test_greeting_and_policy_questions_route_separately(self):
        self.assertFalse(is_policy_question("Hi, how are you ?"))
        self.assertTrue(is_policy_question("how many casual leave is provided per year"))
        self.assertTrue(is_policy_question("/policy How much is it?"))
        self.assertFalse(is_policy_question("/general How do I write a policy?"))

    def test_casual_leave_lookup_uses_policy_text_and_ignores_other_intents(self):
        document = {
            "source": "leave_policy.txt",
            "text": "Leave Policy - Casual Leave\nStaff get 15 days of casual leave per year.",
        }
        with patch("policy.load_documents", return_value=[document]):
            result = lookup_policy_fact("how many casual leave is provided per year")
            self.assertIn("Staff get 15 days of casual leave per year.", format_answer(result))
            self.assertIn("[leave_policy.txt#", format_answer(result))
            self.assertEqual(lookup_policy_fact("Can I carry casual leave forward?"), [])

    def test_standalone_question_skips_rewriting_even_with_previous_context(self):
        complete = Mock(return_value='{"evidence":[]}')
        search = Mock(return_value=[PASSAGE])
        question = "When are approved travel claims paid?"
        answer_question(question, search, complete, "How do I apply for leave?")
        search.assert_called_once_with(question)
        complete.assert_called_once()

    def test_retrieves_before_answering_and_renders_verified_evidence(self):
        calls = Mock()
        calls.search.return_value = [PASSAGE]
        calls.complete.return_value = json.dumps({"evidence": [{"citation": CITATION, "quote": QUOTE}]})
        result = answer_question("When are claims paid?", calls.search, calls.complete)
        self.assertEqual([call[0] for call in calls.mock_calls], ["search", "complete"])
        self.assertEqual(format_answer(result), f"{QUOTE} [{CITATION}]")

    def test_no_passages_skips_answer_generation(self):
        complete = Mock()
        result = answer_question("What is the dental policy?", lambda _: [], complete)
        complete.assert_not_called()
        self.assertEqual(format_answer(result), NO_EVIDENCE)

    def test_rejects_invented_citation_quote_and_partial_sentence(self):
        for citation, quote in [
            ("other.txt#123", QUOTE),
            (CITATION, "Claims are paid in one day."),
            (CITATION, "paid in seven days."),
        ]:
            with self.subTest(citation=citation, quote=quote):
                evidence = {"evidence": [{"citation": citation, "quote": quote}]}
                self.assertEqual(validate_selection(evidence, [PASSAGE]), [])

    def test_model_can_abstain_and_malformed_json_fails_closed(self):
        for response in ('{"evidence":[]}', 'Claims are generally paid promptly.'):
            with self.subTest(response=response):
                result = answer_question("What is the dental policy?", lambda _: [PASSAGE], Mock(return_value=response))
                self.assertEqual(format_answer(result), NO_EVIDENCE)

    def test_followup_is_resolved_before_search(self):
        complete = Mock(side_effect=["When are approved travel claims paid?", '{"evidence":[]}'])
        search = Mock(return_value=[PASSAGE])
        answer_question("And when are they paid?", search, complete, "How do I submit travel claims?")
        search.assert_called_once_with("When are approved travel claims paid?")

    def test_changing_unrelated_content_preserves_citation(self):
        updated = {**DOCUMENT, "text": "Other policy\nOther text.\n\n" + DOCUMENT["text"]}
        self.assertEqual(create_chunks([updated], "paragraph")[1]["citation_id"], CITATION)

    def test_old_cache_is_rebuilt_and_changed_chunks_invalidate_it(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "vector_store.json"
            cache.write_text("[]", encoding="utf-8")
            embed = Mock(side_effect=lambda texts: [[1, 0] for _ in texts])
            KnowledgeBase([DOCUMENT], cache_path=cache, embed=embed)
            KnowledgeBase([DOCUMENT], cache_path=cache, embed=embed)
            self.assertEqual(embed.call_count, 1)

            KnowledgeBase([DOCUMENT], strategy="section", cache_path=cache, embed=embed)
            self.assertEqual(embed.call_count, 2)


if __name__ == "__main__":
    unittest.main()
