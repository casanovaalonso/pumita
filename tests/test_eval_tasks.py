import unittest

from evaluation.tasks import (
    check_context,
    check_fresh_cache,
    option_tokens,
    parse_answer,
    render_prompt,
    score_generation,
)


class TaskTests(unittest.TestCase):
    def test_final_answer(self):
        self.assertEqual(parse_answer("work 4\n#### 1,024"), 1024)
        self.assertEqual(parse_answer("#### -12\n"), -12)
        for value in ("12", "#### 1,02", "#### 12 extra", "#### 12\nextra",
                      "#### 12\n#### 1", "#### invalid\n#### 1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_answer(value)

    def test_generation(self):
        answer = "#### 1"

        def score(text, reference, tokens, eos):
            return score_generation(reference, tokens, eos, decode=lambda ids: text if ids else "")

        self.assertEqual(score(answer, answer, [0], 0).status, "invalid")
        for tokens in ([False], [-1, 0], [1.5, 0], [None, 0], [151936, 0]):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                score(answer, answer, tokens, 0)
        with self.assertRaises(ValueError):
            score(answer, answer, [1, 151936], 151936)
        self.assertEqual(score(answer, answer, [10, 0], 0).status, "correct")
        incorrect = score("#### -2", answer, [10] * 511 + [0], 0)
        self.assertEqual((incorrect.status, incorrect.prediction, incorrect.stop_reason,
                          incorrect.token_count, incorrect.parser_version),
                         ("incorrect", -2, "eos", 512, "1"))
        self.assertEqual(score("bad", answer, [10, 0], 0).status, "invalid")
        self.assertEqual(score(answer, answer, [10] * 512, 0).status, "truncated")
        with self.assertRaises(ValueError):
            score(answer, "bad reference", [10, 0], 0)
        for tokens in ([10], [0, 10], [10] * 512 + [0]):
            with self.subTest(tokens=len(tokens)), self.assertRaises(ValueError):
                score(answer, answer, tokens, 0)

    def test_context_and_cache(self):
        check_context([1] * 4, limit=516, reserve=512)
        with self.assertRaises(ValueError):
            check_context([1] * 4, limit=515, reserve=512)
        with self.assertRaises(ValueError):
            check_context([None], limit=float("nan"), reserve=512)
        check_context([151935], limit=516, reserve=512)
        with self.assertRaises(ValueError):
            check_context([151936], limit=516, reserve=512)
        check_fresh_cache(0)
        with self.assertRaises(ValueError):
            check_fresh_cache(1)

    def test_option_token_order_and_parity(self):
        ids = {" A": [362], " B": [425], " C": [356], " D": [422]}
        self.assertEqual(option_tokens(ids.__getitem__, ids.__getitem__), (362, 425, 356, 422))
        for replacement in ([362], [425, 6], [6]):
            other = dict(ids, **{" B": replacement})
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                option_tokens(ids.__getitem__, other.__getitem__)

        for wrong in ((422, 425, 356, 362), (False, -1, 2, 3)):
            other = dict(zip(ids, ([token] for token in wrong), strict=True))
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                option_tokens(other.__getitem__, other.__getitem__)

    def test_synthetic_prompt_templates(self):
        self.assertEqual(render_prompt({"domain": "gsm8k", "question": "How many?"}),
                         "How many?\nEnd your answer with a single line of the form #### integer.")
        self.assertEqual(render_prompt({"domain": "mmlu", "question": "Which?",
                                        "subject": "abstract_algebra",
                                        "choices": ["One", "Two", "Three", "Four"]}),
                         "The following are multiple choice questions (with answers) about "
                         "abstract algebra.\n\nWhich?\nA. One\nB. Two\nC. Three\nD. Four\nAnswer:")


if __name__ == "__main__":
    unittest.main()
