"""Exercise the real AI HTTP transport against local, credential-free servers."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from waveform_sim.service.ai_log_analyzer import (
    DeepSeekConfig,
    analyze_log,
    chat_with_assistant,
)


@contextmanager
def _server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


class _QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass


def _respond(handler):
    body = json.dumps({"choices": [{"message": {"content": "local response"}}]}).encode()
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@pytest.mark.parametrize("call", [analyze_log, chat_with_assistant])
def test_ai_transport_posts_to_configured_endpoint(call, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    received = []

    class Endpoint(_QuietHandler):
        def do_POST(self):
            received.append((self.path, self.headers.get("Authorization"),
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            _respond(self)

    with _server(Endpoint) as server:
        config = DeepSeekConfig(f"http://127.0.0.1:{server.server_port}/v1", "test", "fake-local-key")
        assert call("simulation result", config) == "local response"

    assert len(received) == 1
    path, authorization, body = received[0]
    assert path == "/v1/chat/completions"
    assert authorization == "Bearer fake-local-key"
    assert body["model"] == "test"
    assert "simulation result" in body["messages"][-1]["content"]


@pytest.mark.parametrize("call", [analyze_log, chat_with_assistant])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("same_origin", [False, True])
def test_ai_transport_does_not_forward_authenticated_redirects(call, status, same_origin, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    received = []
    redirected = []

    class Destination(_QuietHandler):
        def do_GET(self):
            redirected.append(self.headers.get("Authorization"))
            _respond(self)

        do_POST = do_GET

    with _server(Destination) as destination:
        class Gateway(Destination):
            def do_POST(self):
                received.append(self.headers.get("Authorization"))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                target = "/redirected" if same_origin else f"http://localhost:{destination.server_port}/redirected"
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()

        with _server(Gateway) as gateway:
            config = DeepSeekConfig(f"http://127.0.0.1:{gateway.server_port}", "test", "fake-local-key")
            with pytest.raises(RuntimeError, match="重定向") as error:
                call("simulation result", config)
            assert "fake-local-key" not in str(error.value)

    assert received == ["Bearer fake-local-key"]
    assert redirected == []
