#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Loopback vLLM Semantic Router wiring check. No inference or real data."""

import argparse
import http.client
import json
import time
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from hierarchy import require

EXPECTED = dict(
    arc="emo-a", health="emo-a", psychology="emo-a", history="emo-b", politics="emo-b"
)
PATH = "/v1/chat/completions"


class Echo(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        if self.path != PATH or not 0 < n <= 65536:
            self.send_error(400)
            return
        try:
            body = json.loads(self.rfile.read(n))
            record = [self.server.alias, body["model"], body["messages"][-1]["content"]]
        except (ValueError, KeyError, TypeError, IndexError):
            self.send_error(400)
            return
        message = {"role": "assistant", "content": json.dumps(record)}
        data = json.dumps(
            dict(
                id="chatcmpl-probe",
                object="chat.completion",
                created=int(time.time()),
                model=self.server.alias,
                choices=[dict(index=0, message=message, finish_reason="stop")],
            )
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def serve(port, alias, handler=Echo):
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        server.alias = alias
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def probe(port, topic, alias, model="vllm-sr/auto"):
    text = "fixture-" + topic
    payload = dict(
        model=model, messages=[dict(role="user", content=text)], stream=False
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=35)
    try:
        conn.request(
            "POST", PATH, json.dumps(payload), {"Content-Type": "application/json"}
        )
        response = conn.getresponse()
        require(response.status == 200, f"HTTP {response.status}")
        record = json.loads(json.load(response)["choices"][0]["message"]["content"])
        require(
            record == [alias, alias, text],
            f"wrong destination, model or prompt for {topic}",
        )
        return record
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["echo", "probe"])
    args = ap.parse_args()
    if args.action == "echo":
        with ExitStack() as stack:
            stack.enter_context(serve(18081, "emo-a"))
            stack.enter_context(serve(18082, "emo-b"))
            print("Loopback echo backends ready", flush=True)
            try:
                while True:
                    time.sleep(60)
            except KeyboardInterrupt:
                pass
    else:
        for topic, alias in EXPECTED.items():
            print(probe(8899, topic, alias))


if __name__ == "__main__":
    main()
