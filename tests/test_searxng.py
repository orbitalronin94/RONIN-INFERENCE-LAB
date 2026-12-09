import json
import unittest
from unittest.mock import patch

from research.searxng import SearchProviderError, web_search


class FakeResponse:
    status = 200
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def read(self, size=-1):
        return self.payload[:size]


class SearxngAdapterTests(unittest.TestCase):
    @patch("research.searxng.urlopen")
    def test_normalizes_and_filters_results(self, mocked):
        mocked.return_value = FakeResponse({"results": [
            {"url":"https://docs.example.org/a","title":"A","content":"Useful","publishedDate":"2026-12-01"},
            {"url":"javascript:alert(1)","title":"Bad","content":"Bad"},
            {"url":"http://localhost/admin","title":"Local","content":"Local"},
            {"url":"https://other.invalid/b","title":"Other","content":"Other"}
        ]})
        result = web_search("test", limit=5, domains=["example.org"], base_url="https://search.example.org")
        self.assertEqual(result["provider"], "searxng")
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["domain"], "docs.example.org")
        self.assertEqual(result["results"][0]["published_at"], "2026-12-01T00:00:00Z")

    def test_requires_configured_https_endpoint(self):
        with self.assertRaises(SearchProviderError):
            web_search("test", base_url="")
        with self.assertRaises(ValueError):
            web_search("test", base_url="http://search.example.org")

    def test_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            web_search("test", limit=11, base_url="https://search.example.org")


if __name__ == "__main__":
    unittest.main()
