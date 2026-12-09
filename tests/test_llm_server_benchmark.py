import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scripts.run_llm_server_benchmark import build_server_command, rate_from_timings, sanitize, stream_chat


class _SSEHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "private trace"}}]},
            {"choices": [{"delta": {"content": "respuesta"}}]},
            {"choices": [{"delta": {"content": " correcta"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": {"prompt_n": 12, "prompt_ms": 24.0,
                                        "predicted_n": 2, "predicted_ms": 10.0}},
        ]
        for event in events:
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *_args):
        pass


class ServerBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def test_stream_chat_measures_ttft_and_ignores_reasoning(self):
        result = stream_chat(
            self.base_url,
            [{"role": "user", "content": "hola"}],
            max_tokens=8,
            seed=424242,
            timeout=3,
        )
        self.assertEqual(result["text"], "respuesta correcta")
        self.assertIsNotNone(result["ttft_seconds"])
        self.assertGreaterEqual(result["wall_seconds"], result["ttft_seconds"])
        self.assertEqual(result["timings"]["prompt_n"], 12)
        self.assertEqual(result["finish_reason"], "stop")

    def test_server_command_disables_thinking_and_separates_reasoning(self):
        command = build_server_command("server", "model.gguf", 8080, 4, 2048)
        self.assertIn("--reasoning", command)
        self.assertEqual(command[command.index("--reasoning") + 1], "off")
        self.assertEqual(command[command.index("--reasoning-format") + 1], "deepseek")
    def test_rate_uses_server_timings(self):
        self.assertEqual(
            rate_from_timings(
                {"prompt_n": 12, "prompt_ms": 24.0},
                "prompt_per_second", "prompt_n", "prompt_ms",
            ),
            500.0,
        )

    def test_sanitizer_removes_reasoning_wrappers(self):
        self.assertEqual(sanitize("<think>private</think>respuesta"), "respuesta")


if __name__ == "__main__":
    unittest.main()
