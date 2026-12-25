import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from apdf.evaluation.generation import GenResult, HTTPBackend, summarize


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        reply = json.dumps(
            {"choices": [{"text": " echo " + body["prompt"]}], "usage": {"completion_tokens": 3}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def test_http_backend_round_trip():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        backend = HTTPBackend(f"http://127.0.0.1:{server.server_address[1]}", "demo", concurrency=4)
        results = backend.generate(["a", "b", "c"], max_new_tokens=4)
    finally:
        server.shutdown()
    assert [item.text for item in results] == [" echo a", " echo b", " echo c"]
    assert all(item.new_tokens == 3 for item in results)


def test_summarize_throughput():
    stats = summarize([GenResult("x", 1.0, 10), GenResult("y", 2.0, 10)], wall_s=2.0)
    assert stats["throughput_tokens_per_sec"] == pytest.approx(10.0)
    assert stats["requests"] == 2.0


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([], 1.0)
