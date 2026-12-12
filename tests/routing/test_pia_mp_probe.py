# SPDX-License-Identifier: GPL-2.0
"""The MP probe uses a local completions endpoint and requires separate traces."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from routing.prefix_integrity.mp_probe import main


def test_plan_without_network_and_cross_engine_order(capsys):
    assert (
        main(["--model", "tiny", "--chunk-size", "4", "--alternate-port", "8001"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "DRY_RUN"
    assert len(plan["requests"]) == 10
    for i in (0, 5):
        fresh, writer, first, second, last = plan["requests"][i : i + 5]
        assert first["port"] == writer["port"] == last["port"] == 8000
        assert fresh["port"] == second["port"] == 8001
        assert first["query"] != second["query"]
        assert fresh["query"] == second["query"]
    assert plan["requests"][2]["query"] != plan["requests"][7]["query"]


@pytest.mark.parametrize("changed", [False, True])
def test_response_parity_is_not_proof_of_cache_reuse(changed, capsys):
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/completions"
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(data)
            mismatch = changed and len(requests) == 4
            response = {
                "id": "cmpl-" + data["request_id"],
                "choices": [
                    {
                        "prompt_token_ids": data["prompt"],
                        "token_ids": [19, 20],
                        "logprobs": {
                            "token_logprobs": [-0.2 if mismatch else -0.1, -0.7]
                        },
                    }
                ],
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            code = main(
                [
                    "--model",
                    "tiny",
                    "--chunk-size",
                    "4",
                    "--port",
                    str(server.server_port),
                    "--execute",
                ]
            )
        finally:
            server.shutdown()
            thread.join()
    report = json.loads(capsys.readouterr().out)
    assert code == int(changed)
    assert report["status"] == ("MISMATCH" if changed else "OUTPUTS_MATCH")
    assert report["cache_hit_verified"] is False
    assert len(requests) == len({r["request_id"] for r in requests}) == 10
    for i in (0, 5):
        fresh, writer, first, second, last = requests[i : i + 5]
        assert fresh["prompt"] == second["prompt"]
        assert fresh["cache_salt"] != second["cache_salt"]
        assert writer["cache_salt"] == first["cache_salt"] == second["cache_salt"]
        assert writer["prompt"] == last["prompt"]
        assert writer["prompt"][:8] == first["prompt"][:8] == second["prompt"][:8]
        assert "lmcache.token_drop" not in writer["kv_transfer_params"]
        assert first["kv_transfer_params"]["lmcache.token_drop"]["config"] == {
            "budget_k": 8
        }
    assert requests[1]["cache_salt"] != requests[6]["cache_salt"]
    assert "cache_salt" not in json.dumps(report)
    assert report["comparisons"][0]["max_logprob_delta"] == (0.1 if changed else 0.0)


def test_malformed_selector_never_runs():
    with pytest.raises(SystemExit):
        main(
            [
                "--model",
                "tiny",
                "--selector",
                '{"algorithm":"bad","config":{}}',
                "--execute",
            ]
        )
