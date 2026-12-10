#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A stand-in server for tests of the overlap client. It runs no model.

It speaks enough of the OpenAI chat API to stream tokens with time
between them. A prompt of the session client is answered with its
access code after a delay: long the first time (a cold prefill), short
later (a restore). A background prompt gets one token every 1/RATE
seconds. In the serialized mode no background token leaves while a
restore is pending; in the overlap mode background tokens keep their
pace. With --spans the server writes one line per restore with the
start and end of a pretended copy, on the monotonic clock, so the
table's use of engine-side spans can be tested.

This proves the client's clock, its interval marks and the table. It
proves nothing about a real engine, a GPU or a drive.
"""

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = re.compile(r"The access code for this record is ([A-Z]{8})\.")


class State:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.seen = set()
        self.pending = 0
        self.idle = threading.Event()
        self.idle.set()
        self.restores = 0
        self.tokens = 0

    def restore_begin(self):
        with self.lock:
            self.pending += 1
            self.idle.clear()

    def restore_end(self):
        with self.lock:
            self.pending -= 1
            self.restores += 1
            if self.pending == 0:
                self.idle.set()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        st = self.server.state
        if self.path == "/v1/models":
            self._send(200, json.dumps({"data": [{"id": "mock"}]}))
        elif self.path == "/metrics":
            self._send(
                200,
                f"mock_restores_total {st.restores}\n"
                f"mock_restores_pending {st.pending}\n"
                f"mock_tokens_total {st.tokens}\n",
                "text/plain",
            )
        else:
            self._send(404, "{}")

    def _chunk(self, obj):
        data = f"data: {json.dumps(obj)}\n\n".encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_POST(self):
        st = self.server.state
        a = st.a
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"]
        limit = int(body.get("max_tokens", 16))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        prompt_tokens = len(text.split())
        found = CODE.search(text)
        try:
            if found:
                with st.lock:
                    cold = text not in st.seen
                    st.seen.add(text)
                if cold:
                    time.sleep(a.fill_delay)
                else:
                    st.restore_begin()
                    t0 = time.monotonic_ns()
                    time.sleep(a.restore_delay * 0.4)
                    c0 = time.monotonic_ns()
                    time.sleep(a.restore_delay * 0.6)
                    c1 = time.monotonic_ns()
                    st.restore_end()
                    if a.spans:
                        with st.lock, open(a.spans, "a") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "span": "mock.copy",
                                        "t0": c0,
                                        "t1": c1,
                                        "request_t0": t0,
                                    }
                                )
                                + "\n"
                            )
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {
                        "cached_tokens": 0 if cold else prompt_tokens
                    },
                }
                self._chunk(
                    {
                        "choices": [{"delta": {"content": found.group(1)}}],
                        "usage": usage,
                    }
                )
                self._chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            else:
                # A prompt that the server has seen is in its cache, as
                # in an engine that keeps the KV of earlier requests.
                with st.lock:
                    cached = prompt_tokens if text in st.seen else 0
                    st.seen.add(text)
                for i in range(limit):
                    time.sleep(1.0 / a.rate)
                    if a.mode == "serialized":
                        st.idle.wait()
                    with st.lock:
                        st.tokens += 1
                    self._chunk(
                        {
                            "choices": [{"delta": {"content": f" w{i}"}}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": i + 1,
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        }
                    )
                self._chunk({"choices": [{"delta": {}, "finish_reason": "length"}]})
            data = b"data: [DONE]\n\n"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client closed a background stream


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass  # a client that closes a stream is not an error here


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--mode", choices=("overlap", "serialized"), default="overlap")
    ap.add_argument("--rate", type=float, default=100.0, help="tokens per second")
    ap.add_argument("--fill-delay", type=float, default=0.05)
    ap.add_argument("--restore-delay", type=float, default=0.2)
    ap.add_argument("--spans", help="file for the pretended copy spans")
    a = ap.parse_args()
    server = Server(("127.0.0.1", a.port), Handler)
    server.state = State(a)
    server.serve_forever()


if __name__ == "__main__":
    main()
