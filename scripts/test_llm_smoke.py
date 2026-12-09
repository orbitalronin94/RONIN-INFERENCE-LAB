import unittest

from scripts.run_llm_smoke import extract_response, parse_rate, sanitize_model_output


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

    def test_compact_simple_io_summary(self):
        output = "[ Prompt: 274.9 t/s | Generation: 60.8 t/s ]"
        self.assertEqual(parse_rate(output, "prompt eval time"), 274.9)
        self.assertEqual(parse_rate(output, "eval time"), 60.8)

    def test_extract_response_removes_banner_and_footer(self):
        prompt = "Solve 1+1"
        raw = "Loading model...\n> " + prompt + "\n2\n[ Prompt: 20.0 t/s | Generation: 10.0 t/s ]\n\nExiting...\n"
        self.assertEqual(extract_response(raw, prompt), "2")

    def test_bracketed_reasoning_is_removed(self):
        raw = "visible answer\\n[Start thinking]private trace"
        self.assertEqual(sanitize_model_output(raw), "visible answer\\n")

    def test_standard_reasoning_is_removed(self):
        raw = "visible answer\\n<think>private trace</think> hidden"
        self.assertEqual(sanitize_model_output(raw), "visible answer\\n hidden")

    def test_missing_rate_is_null(self):
        self.assertIsNone(parse_rate("no timing metrics emitted", "eval time"))


if __name__ == "__main__":
    unittest.main()
