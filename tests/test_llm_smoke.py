import unittest

from scripts.run_llm_smoke import parse_rate, sanitize_model_output


class TimingParserTests(unittest.TestCase):
    def test_prefill_rate(self):
        output = "llama_perf_context_print: prompt eval time = 20 ms / 10 tokens (2 ms per token, 500.00 tokens per second)"
        self.assertEqual(parse_rate(output, "prompt eval time"), 500.0)

    def test_decode_does_not_match_prompt_eval(self):
        output = "\n".join([
            "llama_perf_context_print: prompt eval time = 20 ms / 10 tokens (2 ms per token, 500.00 tokens per second)",
            "llama_perf_context_print: eval time = 100 ms / 10 runs (10 ms per token, 100.00 tokens per second)",
        ])
        self.assertEqual(parse_rate(output, "eval time"), 100.0)

    def test_missing_rate_is_null(self):
        self.assertIsNone(parse_rate("no timing metrics emitted", "eval time"))

    def test_strips_complete_reasoning_block(self):
        raw = "[Start thinking]private trace[End thinking]\\nFinal answer."
        safe = sanitize_model_output(raw)
        self.assertNotIn("private trace", safe)
        self.assertIn("Final answer.", safe)

    def test_strips_truncated_reasoning_block(self):
        raw = "[Start thinking]private trace without closing tag"
        self.assertEqual(sanitize_model_output(raw), "")


if __name__ == "__main__":
    unittest.main()
