"""A stand-in for the OpenAI API that gives scripted replies, so tests need no key.

It answers ``POST /v1/responses`` as the real API does, and records each request. It is scripted
like the fake Claude, with the same replies and stop reasons; ``status`` makes it refuse instead.
"""

import json
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from fake_claude import DEFAULT_REPLIES, Reply


@dataclass
class OpenAiReply(Reply):
    status: int = 200
    cache_write_tokens: int = 0


@dataclass
class FakeOpenAi:
    url: str = ""
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    _script: dict[str, deque[Reply]] = field(default_factory=lambda: defaultdict(deque))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def script(self, node: str, *replies: Reply) -> None:
        """Queue replies for a node; once they run out, it gets its default reply."""
        with self._lock:
            self._script[node].extend(replies)

    def nodes(self) -> list[str]:
        with self._lock:
            return [node for node, _ in self.requests]

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()
            self.keys.clear()
            self._script.clear()

    def answer(self, body: dict[str, Any], key: str) -> tuple[int, dict[str, Any]]:
        properties = body["text"]["format"]["schema"]["properties"]
        node = "detect" if "findings" in properties else "baseline"
        with self._lock:
            self.requests.append((node, body))
            self.keys.append(key)
            reply = self._script[node].popleft() if self._script[node] else Reply()
        time.sleep(reply.delay_s)
        status = reply.status if isinstance(reply, OpenAiReply) else 200
        if status != 200:
            # The real API repeats the key, partly masked; repeating it all is the worst case.
            message = f"Incorrect API key provided: {key}."
            return status, {"error": {"message": message, "type": "invalid_request_error"}}
        content = DEFAULT_REPLIES[node] if reply.content is None else reply.content
        text = content if isinstance(content, str) else json.dumps(content)
        part: dict[str, Any] = {"type": "output_text", "text": text, "annotations": []}
        if reply.stop_reason == "refusal":
            part = {"type": "refusal", "refusal": "I can't help with that."}
        cut_off = reply.stop_reason == "max_tokens"
        state = "incomplete" if cut_off else "completed"
        written = reply.cache_write_tokens if isinstance(reply, OpenAiReply) else 0
        return 200, {
            "id": f"resp_{len(self.requests)}",
            "object": "response",
            "created_at": 0,
            "status": state,
            "error": None,
            "incomplete_details": {"reason": "max_output_tokens"} if cut_off else None,
            "model": body["model"],
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": state,
                    "content": [part],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": reply.input_tokens,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": written},
                "output_tokens": reply.output_tokens,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": reply.input_tokens + reply.output_tokens,
            },
        }


def serve() -> tuple[FakeOpenAi, ThreadingHTTPServer]:
    fake = FakeOpenAi()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/responses"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            key = self.headers["Authorization"].removeprefix("Bearer ")
            status, reply = fake.answer(body, key)
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return fake, server
