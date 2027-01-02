"""A stand-in for the Claude API that gives scripted replies, so tests need no key.

It answers ``POST /v1/messages`` as the real API does, and records each request. It tells the
nodes apart by the schema their request asks for.
"""

import json
import re
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DEFAULT_REPLIES: dict[str, dict[str, Any]] = {
    "detect": {"summary": "A small synthetic table.", "findings": []},
    "baseline": {"strategy": "most_frequent", "reason": "The simplest honest baseline."},
    "lead": {"action": "run", "proposal_id": "P1", "reason": "It tests the weak slice."},
    "diagnose": {
        "summary": "One slice is weak.",
        "failures": [{"finding_id": "F1", "likely_cause": "Too few examples."}],
    },
    "propose": {
        "proposals": [
            {
                "hypothesis": f"{model} helps",
                "change": {"type": "other", "description": f"Stack a {model}", "columns": []},
                "competing_explanation": "The gain may be luck.",
                "explanation_kind": "luck",
                "disproof": "No gain in the weak slice.",
                "finding_ids": ["F1"],
                "reason": f"A {model} errs in other places.",
            }
            for model in ("linear model", "nearest-neighbour model")
        ]
    },
    "critique": {
        "summary": "Nothing stands out.",
        "leakage": [
            {"check": check, "answer": "clear", "reason": "The code shows no sign of it."}
            for check in (
                "target_leakage",
                "held_out_fit",
                "inconsistent_prediction",
                "fold_shortcut",
                "evaluation_changed",
            )
        ],
        "concerns": [],
    },
    "engineer": {
        "summary": "Adds a note.",
        "reason": "A file of its own is the smallest change.",
        "missing": None,
        "files": [{"name": "note.py", "content": "NOTE = 1\n"}],
    },
    "manifest": {
        "behaviors": [
            {
                "file": "train.py",
                "start_line": 1,
                "end_line": 2,
                "behavior": "Selects columns conditionally",
                "assumption": "The function is called.",
            }
        ]
    },
    "diff_check": {"outside": []},
    "reflect": {"cause": "idea", "why": "The idea does not help.", "evidence_ids": ["E1"]},
}


def asked(body: dict[str, Any]) -> str:
    """The prompt of a request."""
    [message] = body["messages"]
    content = message["content"]
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def grounded(body: dict[str, Any], reply: dict[str, Any]) -> dict[str, Any]:
    """A proposer's reply in which each proposal that leaves out ``cites`` or ``slice`` has a valid
    one. Most tests are not about them, and what is valid depends on what the prompt has.
    """
    prompt = asked(body)
    slices = re.findall(r'^ +"name": "([a-z_]+(?:_[0-9a-f]{8}/P\d+)?)",\n +"what"', prompt, re.M)
    tries = re.findall(r"^([0-9a-f]{8}/P\d+) \(", prompt, re.M)
    lines = re.findall(r"^- (R\d+): ", prompt, re.M)
    usual: dict[str, Any] = {"cites": [*lines, *slices, *tries][:1]}
    if slices:
        usual |= {"slice": slices[0], "direction": "up"}
    return reply | {"proposals": [usual | proposal for proposal in reply["proposals"]]}


def audited(body: dict[str, Any], **unknown: str) -> dict[str, Any]:
    """The auditor's reply: every column that it was asked about is known at prediction time, but
    for those in ``unknown``, each with its answer.
    """
    text = asked(body)
    facts = json.loads(text[text.index("{") :])
    return {
        "answers": [
            {
                "column": column["name"],
                "known_at_prediction": unknown.get(column["name"], "yes"),
                "reason": "Its name says when it comes to exist.",
            }
            for column in facts["columns"]
        ]
    }


@dataclass
class Reply:
    """A reply to send. ``content`` is turned into JSON unless it is already text."""

    content: Any = None
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = "end_turn"
    delay_s: float = 0


@dataclass
class FakeClaude:
    url: str = ""
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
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
            self._script.clear()

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        properties = body["output_config"]["format"]["schema"]["properties"]
        if "answers" in properties:
            node = "audit"
        elif "proposal_id" in properties:
            node = "lead"
        elif "failures" in properties:
            node = "diagnose"
        elif "proposals" in properties:
            node = "propose"
        elif "concerns" in properties:
            node = "critique"
        elif "files" in properties:
            node = "engineer"
        elif "complete_evidence" in properties:
            node = "verify"
        elif "behaviors" in properties:
            node = "manifest"
        elif "outside" in properties:
            node = "diff_check"
        elif "evidence_ids" in properties:
            node = "reflect"
        else:
            node = "detect" if "findings" in properties else "baseline"
        with self._lock:
            self.requests.append((node, body))
            reply = self._script[node].popleft() if self._script[node] else Reply()
        time.sleep(reply.delay_s)
        content = reply.content
        if content is None:
            content = audited(body) if node == "audit" else DEFAULT_REPLIES[node]
        if node == "propose" and isinstance(content, dict) and "proposals" in content:
            content = grounded(body, content)
        text = content if isinstance(content, str) else json.dumps(content)
        return {
            "id": f"msg_{len(self.requests)}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": reply.stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens},
        }


def serve() -> tuple[FakeClaude, ThreadingHTTPServer]:
    fake = FakeClaude()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps(fake.answer(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    return fake, server
