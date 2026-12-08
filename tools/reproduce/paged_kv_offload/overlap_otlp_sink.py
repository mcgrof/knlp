#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Receive OpenTelemetry traces over gRPC and write them as JSON lines.

Usage: overlap_otlp_sink.py --port 4317 --out FILE

The LMCache server (--enable-tracing --otlp-endpoint) and vLLM
(--otlp-traces-endpoint) send their spans here. One line per span:
service, name, start and end in nanoseconds since the epoch, and the
attributes. LMCache sends its metrics to the same endpoint when one is
set; the sink writes the latest value of each sum and gauge. It needs
the grpcio and opentelemetry-proto packages, which the environment of
LMCache has.
"""

import argparse
import json
import signal
import threading
from concurrent import futures

import grpc
from opentelemetry.proto.collector.metrics.v1 import (
    metrics_service_pb2,
    metrics_service_pb2_grpc,
)
from opentelemetry.proto.collector.trace.v1 import (
    trace_service_pb2,
    trace_service_pb2_grpc,
)


def value_of(any_value):
    kind = any_value.WhichOneof("value")
    return (
        getattr(any_value, kind)
        if kind
        in (
            "string_value",
            "bool_value",
            "int_value",
            "double_value",
        )
        else None
    )


def attrs_of(attributes):
    return {a.key: value_of(a.value) for a in attributes}


class Sink:
    def __init__(self, path):
        self.f = open(path, "a")
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()


class Traces(trace_service_pb2_grpc.TraceServiceServicer):
    def __init__(self, sink):
        self.sink = sink

    def Export(self, request, context):
        for resource in request.resource_spans:
            service = attrs_of(resource.resource.attributes).get("service.name")
            for scope in resource.scope_spans:
                for span in scope.spans:
                    self.sink.write(
                        {
                            "kind": "span",
                            "service": service,
                            "scope": scope.scope.name,
                            "name": span.name,
                            "trace_id": span.trace_id.hex(),
                            "span_id": span.span_id.hex(),
                            "parent_id": span.parent_span_id.hex(),
                            "start_unix_ns": span.start_time_unix_nano,
                            "end_unix_ns": span.end_time_unix_nano,
                            "attrs": attrs_of(span.attributes),
                        }
                    )
        return trace_service_pb2.ExportTraceServiceResponse()


class Metrics(metrics_service_pb2_grpc.MetricsServiceServicer):
    def __init__(self, sink):
        self.sink = sink

    def Export(self, request, context):
        for resource in request.resource_metrics:
            service = attrs_of(resource.resource.attributes).get("service.name")
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    kind = metric.WhichOneof("data")
                    if kind not in ("sum", "gauge"):
                        continue
                    for point in getattr(metric, kind).data_points:
                        number = point.WhichOneof("value")
                        self.sink.write(
                            {
                                "kind": "metric",
                                "service": service,
                                "name": metric.name,
                                "time_unix_ns": point.time_unix_nano,
                                "value": getattr(point, number) if number else None,
                                "attrs": attrs_of(point.attributes),
                            }
                        )
        return metrics_service_pb2.ExportMetricsServiceResponse()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=4317)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sink = Sink(a.out)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    trace_service_pb2_grpc.add_TraceServiceServicer_to_server(Traces(sink), server)
    metrics_service_pb2_grpc.add_MetricsServiceServicer_to_server(Metrics(sink), server)
    server.add_insecure_port(f"127.0.0.1:{a.port}")
    server.start()
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    done.wait()
    server.stop(grace=2)


if __name__ == "__main__":
    main()
