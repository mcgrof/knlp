# SPDX-License-Identifier: GPL-2.0
"""Cancellation must not allow overlapping CPU evaluation workers."""

import asyncio
from threading import Event, Lock

import pytest

pytest.importorskip("mcp")

from routing.prefix_integrity.mcp_server import create_server


class ControlledService:
    def __init__(self, fail_first=False):
        self.started = Event()
        self.release = Event()
        self.lock = Lock()
        self.calls = []
        self.active = 0
        self.maximum_active = 0
        self.fail_first = fail_first

    def _evaluate(self, operation):
        with self.lock:
            self.calls.append(operation)
            first = len(self.calls) == 1
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        try:
            if first:
                self.started.set()
                if not self.release.wait(timeout=5):
                    raise TimeoutError("test did not release the first evaluation")
                if self.fail_first:
                    raise RuntimeError("cancelled request's evaluation failed")
            return {"operation": operation}
        finally:
            with self.lock:
                self.active -= 1

    def run_compression(self, *args):
        return self._evaluate("run")

    def test_prefix_integrity(self, *args):
        return self._evaluate("test")

    def compare_algorithms(self, *args):
        return self._evaluate("compare")


ARGUMENTS = {"algorithm_id": "full", "fixture_id": "smoke", "budget_k": 8}
COMPARE_ARGUMENTS = {
    "algorithm_ids": ["full"],
    "fixture_id": "smoke",
    "budgets": [8],
}


@pytest.mark.parametrize("fail_first", [False, True])
def test_cancelled_active_request_keeps_serialization(fail_first):
    async def exercise():
        service = ControlledService(fail_first=fail_first)
        server = create_server(service)
        first = asyncio.create_task(server.call_tool("run_compression", ARGUMENTS))
        assert await asyncio.to_thread(service.started.wait, 2)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        later = [
            asyncio.create_task(server.call_tool("test_prefix_integrity", ARGUMENTS)),
            asyncio.create_task(
                server.call_tool("compare_algorithms", COMPARE_ARGUMENTS)
            ),
        ]
        try:
            # The original worker is still running after request cancellation.
            # Neither later method may enter its synchronous service function.
            done, _ = await asyncio.wait(later, timeout=0.1)
            assert not done
            assert service.calls == ["run"]
        finally:
            service.release.set()
            await asyncio.wait_for(asyncio.gather(*later), timeout=2)
        assert service.calls == ["run", "test", "compare"]
        assert service.maximum_active == 1

    asyncio.run(exercise())


def test_cancelled_waiting_request_does_not_start_work():
    async def exercise():
        service = ControlledService()
        server = create_server(service)
        first = asyncio.create_task(server.call_tool("run_compression", ARGUMENTS))
        assert await asyncio.to_thread(service.started.wait, 2)
        waiting = asyncio.create_task(
            server.call_tool("test_prefix_integrity", ARGUMENTS)
        )
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        service.release.set()
        await asyncio.wait_for(first, timeout=2)
        await server.call_tool("compare_algorithms", COMPARE_ARGUMENTS)
        assert service.calls == ["run", "compare"]
        assert service.maximum_active == 1

    asyncio.run(exercise())


def test_anyio_cancel_scope_keeps_worker_serialized():
    import anyio

    async def exercise():
        service = ControlledService()
        server = create_server(service)
        with anyio.CancelScope() as scope:
            async with anyio.create_task_group() as group:
                group.start_soon(server.call_tool, "run_compression", ARGUMENTS)
                assert await asyncio.to_thread(service.started.wait, 2)
                scope.cancel()
        later = asyncio.create_task(
            server.call_tool("test_prefix_integrity", ARGUMENTS)
        )
        try:
            done, _ = await asyncio.wait([later], timeout=0.1)
            assert not done
            assert service.calls == ["run"]
        finally:
            service.release.set()
            await asyncio.wait_for(later, timeout=2)
        assert service.calls == ["run", "test"]
        assert service.maximum_active == 1

    anyio.run(exercise)
