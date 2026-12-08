#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Copy step of LMCache between paged KV tensors and host memory.

Two tests run here. Each output line names its test.

primitive calls LMCache's own gather_paged_kv_to_cpu and
scatter_cpu_to_paged_kv, which launch its compiled
multi_layer_block_kv_transfer kernel between the engine's paged KV
tensors and pinned host chunks. It gives the cost of that kernel. The
LMCache server does not choose its copy path through these two calls.

dispatcher calls what the LMCache 0.5.8 server calls for each store and
each retrieve: the cache context's transfer_object_group, which is
transfer_kv_per_object_group. That function picks the copy path of each
run of chunks: a batched driver copy between the pinned host objects
and the pages (the direct path) when the build, the driver, the layout
and the size of a per-layer block allow it, and the block transfer
kernel through a GPU staging buffer otherwise. The test builds the same
objects that the server builds:

  - the cache context comes from create_cache_context, with the
    arguments that the server's register_kv_cache passes for vLLM;
  - the host objects come from L1MemoryManager with the server's
    default lazy pinned allocator, and have the layout that the
    server's get_layout_desc gives;
  - the GPU block numbers are staged by downsample_and_stage_block_ids
    and the host lists of block numbers go to the call, as in the
    server's store and retrieve handlers.

One part is not the server's: the server maps the engine's KV tensors
from another process, and this test hands the context tensors of its
own process, as LMCache's own GPU tests do, because a process cannot
map its own exported GPU memory.

The KV tensors have the layout of vLLM 0.33.0 in the serving runs: one
allocation that holds every layer, layers outermost, and for each layer
a view of shape (blocks, block tokens, heads, 2 x head dimension).
LMCache names it NL_X_NB_BS_NH_CS, with K and V in one plane. A
per-layer block is then block tokens x heads x 2 x head dimension x 2
bytes.

Each dispatcher cell runs three cases:

  auto           the call as the server makes it;
  forced_kernel  the same call with no host list of block numbers,
                 which is LMCache's documented way to keep the kernel;
  forced_direct  the same call with the 32 KiB floor of the direct path
                 set to zero in this process. A shape that the native
                 check refuses gives a skipped line, not another path.

Each line records the branch of the dispatcher that ran, counted at the
three functions it can call, and the native entry points that ran.

Checks, outside the timed part: after a store, every host object is
compared with the pages as plain tensor indexing reads them, and two
guard objects around the host objects must be unchanged. After a load,
the pages are compared with the host objects, and every page of the
pool that the sequence does not use must still hold its own fill
value, which differs from page to page. A load that skips a prefix
must leave the skipped pages as they were. A failed check marks the
line.

Environment, besides that of gcommon.py:
  GATHER_LMCACHE_TESTS   primitive,dispatcher (default: both)
  GATHER_LMCACHE_CASES   auto,forced_kernel,forced_direct (default: all)
  GATHER_DISPATCH_CELLS  block tokens:chunk tokens for the dispatcher,
                         default 16:256,8:256,4:256,64:256
  GATHER_SEEDS           seeds of the scattered and the clustered pages
                         for the dispatcher
  GATHER_DEVICE          cuda. The value cpu runs the dispatcher with
                         LMCache's CPU context, to test this script's
                         own logic; it gives no copy rate of a GPU.
"""

import collections
import ctypes
import os
import re
import sys
import time
import traceback

import torch

import gcommon as G

import lmcache
import lmcache.lmcache_native as lmcache_native
from lmcache import device_ops, torch_dev
from lmcache.utils import EngineType

DEVICE = os.environ.get("GATHER_DEVICE", "cuda")
ON_GPU = DEVICE != "cpu"
D2H = lmcache_native.TransferDirection.D2H
H2D = lmcache_native.TransferDirection.H2D

# The layout LMCache detected for vLLM 0.33.0 in the serving runs. It is
# named here because a bare 4-D tensor is ambiguous between this layout
# and the one with heads before block tokens.
KV_FORMAT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS
# What vLLM's connector sends for that layout.
LAYOUT_HINTS = {"kv_layout": "NHD"}

CASES = ("auto", "forced_kernel", "forced_direct")
BRANCHES = {
    "run_direct_transfer": "direct copy",
    "run_object_group_transfer_plan": "kernel, one native plan",
    "run_staged_loop": "kernel, one batch at a time",
}
NATIVE = (
    "execute_direct_copy_transfer",
    "execute_object_group_transfer",
    "multi_layer_block_kv_transfer",
    "lmcache_memcpy_async",
    "batched_memcpy",
)
SCRAMBLE = 0x7B7B
GUARD = 0x3C


def sync():
    if ON_GPU:
        torch.cuda.synchronize()


def lmcache_version():
    return lmcache.__version__ if hasattr(lmcache, "__version__") else "0.5.8"


# --------------------------------------------------------------------
# primitive: the block transfer kernel, called directly
# --------------------------------------------------------------------


def one(block_tokens, chunk_tokens):
    from lmcache.v1.client.transfer_context.base import (
        gather_paged_kv_to_cpu,
        scatter_cpu_to_paged_kv,
    )

    pool_blocks = G.POOL_TOKENS // block_tokens
    n_blocks = G.SEQ_TOKENS // block_tokens
    bpc = chunk_tokens // block_tokens
    kv = {}
    for layer in range(G.LAYERS):
        t = torch.empty(
            (pool_blocks, block_tokens, G.HEADS, 2 * G.HEAD_DIM),
            dtype=torch.bfloat16,
            device="cuda",
        )
        t.view(torch.int16).random_()
        kv[f"layer.{layer}"] = t
    layers = list(kv.values())

    for pattern in G.PATTERNS:
        ids = G.page_ids(pattern, n_blocks, pool_blocks)
        idl = [int(x) for x in ids]
        idt = torch.as_tensor(ids, device="cuda")
        ref = [t[idt].clone() for t in layers]
        holder = {}

        def store():
            holder["chunks"] = gather_paged_kv_to_cpu(
                kv,
                idl,
                bpc,
                engine_kv_format=KV_FORMAT,
                out=holder.get("chunks"),
            )

        def load():
            scatter_cpu_to_paged_kv(
                kv, idl, holder["chunks"], bpc, engine_kv_format=KV_FORMAT
            )

        common = dict(
            engine="lmcache",
            version=lmcache_version(),
            test="primitive",
            mechanism="block transfer kernel",
            page_tokens=block_tokens,
            unit_tokens=chunk_tokens,
            pattern=pattern,
            runs=G.runs(ids),
            pieces=n_blocks * G.LAYERS,
            piece_bytes=block_tokens * G.TOKEN_LAYER,
        )
        wall = G.timed(store, sync)
        chunks = holder["chunks"]
        G.emit(
            direction="gpu_to_host",
            wall=wall,
            verified=None,
            chunk_shape=list(chunks[0].shape),
            chunk_pinned=bool(chunks[0].is_pinned()),
            chunks=len(chunks),
            **common,
        )
        for t in layers:
            t[idt] = 0
        sync()
        wall = G.timed(load, sync)
        ok = all(
            bool(torch.equal(t[idt].view(torch.int16), r.view(torch.int16)))
            for t, r in zip(layers, ref)
        )
        G.emit(direction="host_to_gpu", wall=wall, verified=ok, **common)
        del ref, holder
    del kv, layers


# --------------------------------------------------------------------
# dispatcher: the call of the server's store and retrieve handlers
# --------------------------------------------------------------------


class LocalKV:
    """Hands the cache context a tensor of this process."""

    def __init__(self, tensor):
        self._tensor = tensor

    def to_tensor(self):
        return self._tensor

    def close(self):
        return None


class Probe:
    """Counts which branch of the dispatcher and which native call ran."""

    def __init__(self):
        self.branch = collections.Counter()
        self.native = collections.Counter()
        self.ops = 0

    def reset(self):
        self.branch.clear()
        self.native.clear()
        self.ops = 0

    def install(self, dispatch_mod):
        for name in BRANCHES:
            self._wrap(dispatch_mod, name, self.branch)
        for name in NATIVE:
            if hasattr(device_ops, name):
                self._wrap(device_ops, name, self.native)

    def _wrap(self, owner, name, counter):
        inner = getattr(owner, name)

        def counted(*args, **kwargs):
            counter[name] += 1
            out = inner(*args, **kwargs)
            # The direct copy returns the number of copy entries it issued.
            if name == "execute_direct_copy_transfer" and isinstance(out, int):
                self.ops += out
            return out

        setattr(owner, name, counted)


def to_int16(values):
    """Low 16 bits of int32 values, as int16."""
    low = values & 0xFFFF
    return (low - ((low & 0x8000) << 1)).to(torch.int16)


def page_fill(layer, blocks, elems):
    """Fill values of pool pages: they differ from page to page."""
    blocks = blocks.to(torch.int32)
    base = blocks * 40503 + (blocks >> 16) * 12289 + layer * 131 + 977
    return to_int16(base[:, None] + elems[None, :] * 31)


def host_fill(chunk, counter):
    """Fill values of one host object, other than any page fill."""
    return to_int16(counter * 31 + chunk * 7919 + 4242)


def object_view(obj):
    """The bytes of a host object as int16."""
    raw = obj.raw_tensor
    if raw is None:
        raise RuntimeError("host object has no memory")
    flat = raw.reshape(-1).view(torch.uint8)[: obj.get_size()]
    return flat.view(torch.int16)


def cuda_versions():
    """Runtime and driver versions of the CUDA library in this process."""
    out = {}
    try:
        path = None
        with open("/proc/self/maps") as maps:
            for line in maps:
                if "libcudart.so" in line:
                    path = line.split()[-1]
                    break
        if path:
            lib = ctypes.CDLL(path)
            value = ctypes.c_int(0)
            if lib.cudaRuntimeGetVersion(ctypes.byref(value)) == 0:
                out["cuda_runtime_version"] = value.value
            if lib.cudaDriverGetVersion(ctypes.byref(value)) == 0:
                out["cuda_driver_version"] = value.value
            out["cuda_runtime_library"] = os.path.basename(path)
    except Exception as e:
        out["cuda_version_error"] = repr(e)
    try:
        with open("/proc/driver/nvidia/version") as f:
            out["gpu_driver"] = f.readline().strip()
    except OSError:
        pass
    return out


def extension_runtime():
    """The CUDA runtime library that LMCache's extension was linked to."""
    try:
        import lmcache.cuda_ops as ext

        with open(ext.__file__, "rb") as f:
            found = re.search(rb"libcudart\.so\.[0-9.]+", f.read())
        return found.group(0).decode() if found else None
    except Exception:
        return None


class Cell:
    """One page size and chunk size: pool, context and host objects."""

    def __init__(self, block_tokens, chunk_tokens, mods, probe):
        from lmcache.v1.distributed.config import L1MemoryManagerConfig
        from lmcache.v1.distributed.error import L1Error
        from lmcache.v1.distributed.memory_manager.l1_memory_manager import (
            L1MemoryManager,
        )
        from lmcache.v1.memory_allocators.lazy_memory_allocator import (
            LazyMemoryAllocator,
        )
        from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
            get_layout_desc,
        )
        from lmcache.v1.platform.cache_context import create_cache_context

        self.mods = mods
        self.probe = probe
        self.bt = block_tokens
        self.ct = chunk_tokens
        self.ctx = self.l1 = None
        self.all_objs = []
        if G.SEQ_TOKENS % chunk_tokens or chunk_tokens % block_tokens:
            raise ValueError(
                "the sequence must be whole chunks and a chunk whole blocks"
            )
        try:
            self._build(
                create_cache_context,
                get_layout_desc,
                L1MemoryManager,
                L1MemoryManagerConfig,
                L1Error,
                LazyMemoryAllocator.PIN_CHUNK_SIZE,
            )
        except BaseException:
            self.close()
            raise

    def _build(
        self,
        create_cache_context,
        get_layout_desc,
        manager_cls,
        config_cls,
        errors,
        pin_chunk,
    ):
        block_tokens, chunk_tokens, mods = self.bt, self.ct, self.mods
        self.pool_blocks = G.POOL_TOKENS // block_tokens
        self.n_blocks = G.SEQ_TOKENS // block_tokens
        self.n_chunks = G.SEQ_TOKENS // chunk_tokens
        self.row = G.HEADS * 2 * G.HEAD_DIM
        self.block_elems = block_tokens * self.row

        # As vLLM 0.33.0 allocates it: one allocation, layers outermost.
        self.fused = torch.empty(
            (G.LAYERS, self.pool_blocks, block_tokens, G.HEADS, 2 * G.HEAD_DIM),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        self.fused16 = self.fused.view(torch.int16)
        self.elems = torch.arange(self.block_elems, dtype=torch.int32, device=DEVICE)
        all_blocks = torch.arange(self.pool_blocks, device=DEVICE)
        for layer in range(G.LAYERS):
            self.fused16[layer].view(self.pool_blocks, self.block_elems).copy_(
                page_fill(layer, all_blocks, self.elems)
            )
        self.layers = [self.fused[layer] for layer in range(G.LAYERS)]

        # The factory call of the server's register_kv_cache, with the
        # server's defaults for the two object-group options.
        sync()
        t_context = time.perf_counter()
        self.ctx = create_cache_context(
            [LocalKV(t) for t in self.layers],
            chunk_tokens,
            layout_hints=LAYOUT_HINTS,
            engine_group_infos=(),
            engine_type=EngineType.VLLM,
            separate_object_groups=True,
            full_sw_kv=False,
        )
        sync()
        t_context = time.perf_counter() - t_context
        manager = self.ctx.kv_layer_groups_manager
        self.format = self.ctx.get_engine_kv_format(0)
        self.sd = self.ctx.get_shape_desc(0)
        self.block_bytes = self.sd.bs * self.sd.nh * self.sd.hs * self.sd.element_size
        self.kernel_groups = manager.num_kernel_groups
        self.object_groups = manager.num_object_groups
        if self.format != KV_FORMAT or self.kernel_groups != 1:
            raise RuntimeError(
                f"LMCache detected {self.format.name} in {self.kernel_groups} "
                "kernel groups; this test is written for NL_X_NB_BS_NH_CS in one"
            )
        self.bpc = self.ctx.calculate_num_blocks(chunk_tokens, 0)

        layout = get_layout_desc(self.ctx, chunk_tokens, object_group_id=0)
        self.obj_shape = [list(s) for s in layout.shapes]
        want = [[self.sd.kv_size, G.LAYERS, chunk_tokens, self.row]]
        if self.obj_shape != want:
            raise RuntimeError(
                f"host object layout is {self.obj_shape}, expected {want}"
            )
        obj_bytes = chunk_tokens * G.TOKEN_BYTES
        self.pin_chunk = pin_chunk
        arena = (self.n_chunks + 2) * (obj_bytes + 4096) + self.pin_chunk
        arena = -(-arena // self.pin_chunk) * self.pin_chunk
        # The server's defaults: lazy pinned allocator, 4 KiB alignment.
        t_arena = time.perf_counter()
        self.l1 = manager_cls(
            config_cls(
                size_in_bytes=arena,
                use_lazy=True,
                init_size_in_bytes=arena,
                align_bytes=4096,
                shm_name="",
            )
        )
        t_arena = time.perf_counter() - t_arena
        err, objs = self.l1.allocate(layout, self.n_chunks + 2)
        if err != errors.SUCCESS or len(objs) != self.n_chunks + 2:
            raise RuntimeError(f"host objects were not allocated: {err}")
        self.all_objs = objs
        self.guards = [objs[0], objs[-1]]
        self.objs = objs[1:-1]
        for guard in self.guards:
            guard.raw_tensor.reshape(-1).view(torch.uint8)[: guard.get_size()].fill_(
                GUARD
            )
        self.obj_bytes = self.objs[0].get_size()
        parent = self.objs[0].parent()
        self.counter_dev = torch.arange(
            G.LAYERS * chunk_tokens * self.row, dtype=torch.int32, device=DEVICE
        )
        self.info = dict(
            engine="lmcache",
            version=lmcache_version(),
            test="dispatcher",
            device=DEVICE,
            page_tokens=block_tokens,
            unit_tokens=chunk_tokens,
            piece_bytes=self.block_bytes,
            pieces=self.n_blocks * G.LAYERS * self.sd.kv_size,
            engine_kv_format=self.format.name,
            kv_planes=self.sd.kv_size,
            k_and_v="one plane, combined in the last axis",
            kernel_groups=self.kernel_groups,
            object_groups=self.object_groups,
            shape_desc={
                name: int(getattr(self.sd, name))
                for name in (
                    "kv_size",
                    "nl",
                    "nb",
                    "bs",
                    "nh",
                    "hs",
                    "element_size",
                    "block_stride_elems",
                )
            },
            kv_allocation="one allocation, layers outermost",
            layer_pitch_bytes=self.layer_pitch(),
            chunks=self.n_chunks,
            blocks_per_chunk=self.bpc,
            host_object=type(self.objs[0]).__name__,
            host_allocator=type(parent).__name__ if parent is not None else None,
            host_object_bytes=self.obj_bytes,
            host_pin_chunk_bytes=self.pin_chunk,
            host_objects_over_a_pin_boundary=sum(
                o.meta.address // self.pin_chunk
                != (o.meta.address + self.obj_bytes - 1) // self.pin_chunk
                for o in self.objs
            ),
            gpu_staging_buffer_bytes=self.staging_bytes(),
            stream=self.stream_name(),
            direct_floor_bytes=mods["direct"]._DIRECT_COPY_MIN_BLOCK_BYTES,
            batch_copy_available=bool(mods["direct"].batch_memcpy_available()),
            native_plan_available=bool(mods["staged"].native_plan_available()),
            layout_direct_eligible=self.layout_eligible(),
            # Not part of any timed transfer: paid once for each engine.
            setup_context_s=round(t_context, 4),
            setup_host_arena_s=round(t_arena, 4),
            host_arena_bytes=arena,
        )

    def layer_pitch(self):
        """Bytes between the same block of two layers, if constant."""
        ptrs = self.ctx.get_kernel_group_kv_pointer_list(0)
        steps = {b - a for a, b in zip(ptrs, ptrs[1:])}
        return steps.pop() if len(steps) == 1 else None

    def staging_bytes(self):
        try:
            return int(self.ctx._temp_buffer.buffer.numel())
        except AttributeError:
            return None

    def stream_name(self):
        stream = self.ctx.stream
        name = type(stream).__name__
        if ON_GPU:
            own = stream.cuda_stream != torch.cuda.default_stream().cuda_stream
            name += ", the context's own" if own else ", the default stream"
        return name

    def layout_eligible(self):
        """The native check of layout and geometry, without the size floor."""
        check = getattr(device_ops, "direct_copy_format_supported", None)
        if check is None:
            return None
        return bool(check(self.format, self.sd))

    def close(self):
        if self.ctx is not None:
            self.ctx.stream.synchronize()
        if self.l1 is not None:
            if self.all_objs:
                self.l1.free(self.all_objs)
            self.l1.close()
        if self.ctx is not None:
            self.ctx.close()
        self.ctx = self.l1 = None
        self.all_objs = []

    # -- one call of the dispatcher ------------------------------------

    def transfer(self, ids, direction, case, skip=0, objs=None):
        """One store or one load; returns the times and what ran."""
        ctx = self.ctx
        direct = self.mods["direct"]
        objs = self.objs if objs is None else objs
        host_ids = [list(ids)]
        batch = 1 if direction == D2H else ctx.max_batch_size
        floor = direct._DIRECT_COPY_MIN_BLOCK_BYTES
        if case == "forced_direct":
            direct._DIRECT_COPY_MIN_BLOCK_BYTES = 0
        start = end = None
        if ON_GPU:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
        ctx.stream.synchronize()
        sync()
        self.probe.reset()
        try:
            t0 = time.perf_counter_ns()
            with torch_dev.device(ctx.device), torch_dev.stream(ctx.stream):
                if start is not None:
                    start.record()
                gpu_ids = self.mods["planning"].downsample_and_stage_block_ids(
                    ctx, host_ids
                )
                t1 = time.perf_counter_ns()
                ctx.transfer_object_group(
                    gpu_ids,
                    objs,
                    object_group_id=0,
                    batch_size=batch,
                    skip_first_n_tokens=skip,
                    direction=direction,
                    transfer_key=f"copy-test-{case}",
                    block_ids_host=[] if case == "forced_kernel" else host_ids,
                )
                t2 = time.perf_counter_ns()
                if end is not None:
                    end.record()
            ctx.stream.synchronize()
            t3 = time.perf_counter_ns()
        finally:
            direct._DIRECT_COPY_MIN_BLOCK_BYTES = floor
        event_us = None
        if start is not None:
            event_us = int(round(start.elapsed_time(end) * 1000))
        return dict(
            stage_ids_ns=t1 - t0,
            enqueue_ns=t2 - t0,
            wall_ns=t3 - t0,
            event_us=event_us,
            branch=dict(self.probe.branch),
            native=dict(self.probe.native),
            ops=self.probe.ops,
            batch=batch,
        )

    # -- contents and checks ---------------------------------------------

    def pages_now(self, idt):
        """The sequence's pages by plain indexing: (chunks, layers, tokens, row)."""
        got = self.fused16[:, idt]
        got = got.reshape(G.LAYERS, self.n_chunks, self.ct, self.row)
        return got.permute(1, 0, 2, 3)

    def fill_host(self, value=None):
        for chunk, obj in enumerate(self.objs):
            view = object_view(obj)
            if value is None:
                view.copy_(host_fill(chunk, self.counter_dev))
            else:
                view.fill_(value)

    def host_expected(self, chunk):
        """What fill_host wrote to one object: (layers, tokens, row), on DEVICE."""
        return host_fill(chunk, self.counter_dev).view(G.LAYERS, self.ct, self.row)

    def scramble(self, idt):
        for layer in range(G.LAYERS):
            self.fused16[layer][idt] = SCRAMBLE
        sync()

    def guards_ok(self):
        return all(
            bool(
                (g.raw_tensor.reshape(-1).view(torch.uint8)[: g.get_size()] == GUARD)
                .all()
                .item()
            )
            for g in self.guards
        )

    def unused_pages_ok(self, idt):
        """Every pool page outside the sequence still holds its fill."""
        unused = torch.ones(self.pool_blocks, dtype=torch.bool, device=DEVICE)
        unused[idt] = False
        blocks = torch.nonzero(unused).flatten()
        for layer in range(G.LAYERS):
            got = self.fused16[layer].view(self.pool_blocks, self.block_elems)[blocks]
            if not torch.equal(got, page_fill(layer, blocks, self.elems)):
                return False
        return True

    def store_fault(self, idt, want):
        """What is wrong after a store; want is pages_now(idt) before it."""
        for chunk, obj in enumerate(self.objs):
            if not torch.equal(object_view(obj), want[chunk].reshape(-1).cpu()):
                return f"host object {chunk} differs from the pages"
        if not self.guards_ok():
            return "a guard object next to the host objects changed"
        if not torch.equal(self.pages_now(idt), want):
            return "the pages changed during a store"
        return None

    def check_store(self, ids, idt, case, want):
        """Store once into cleared objects and compare every byte."""
        self.fill_host(value=0x25A5)
        result = self.transfer(ids, D2H, case)
        return result, self.store_fault(idt, want)

    def check_load(self, ids, idt, case, skip=0):
        """Load once into scrambled pages and compare every byte."""
        self.scramble(idt)
        result = self.transfer(ids, H2D, case, skip=skip)
        return result, self.load_fault(idt, skip)

    def load_fault(self, idt, skip=0):
        """What is wrong after a load that left the first skip tokens."""
        sync()
        got = self.pages_now(idt)
        bad = None
        for chunk in range(self.n_chunks):
            lo = min(max(skip - chunk * self.ct, 0), self.ct)
            part = got[chunk]
            if lo and not bool((part[:, :lo] == to_int16_scalar(SCRAMBLE)).all()):
                bad = f"chunk {chunk}: a skipped token was written"
                break
            if lo < self.ct and not torch.equal(
                part[:, lo:], self.host_expected(chunk)[:, lo:]
            ):
                bad = f"chunk {chunk}: pages differ from the host object"
                break
        del got
        if bad is None and not self.unused_pages_ok(idt):
            bad = "a pool page outside the sequence changed"
        if bad is None and not self.guards_ok():
            bad = "a guard object next to the host objects changed"
        return bad


def to_int16_scalar(value):
    return value - 0x10000 if value & 0x8000 else value


def branch_name(result):
    ran = [BRANCHES[name] for name, count in result["branch"].items() if count]
    return " + ".join(sorted(ran)) if ran else "none"


def branch_fault(case, result):
    """Why the branch that ran is not the branch the case asked for."""
    took_direct = result["branch"].get("run_direct_transfer", 0) > 0
    took_kernel = any(
        result["branch"].get(name, 0)
        for name in ("run_object_group_transfer_plan", "run_staged_loop")
    )
    if not (took_direct or took_kernel):
        return "the dispatcher called none of its copy paths"
    if case == "forced_kernel" and took_direct:
        return "the kernel was asked for and the direct copy ran"
    if case == "forced_direct" and took_kernel:
        return "the direct copy was asked for and the kernel ran"
    return None


def describe(cell, result, moved_blocks):
    """Fields of one line that say what ran."""
    one_d = cell.sd.kv_size * G.LAYERS * moved_blocks
    two_d = cell.sd.kv_size * moved_blocks
    kernel = "run_direct_transfer" not in result["branch"]
    chunks_moved = -(-moved_blocks // cell.bpc)
    out = dict(
        mechanism=branch_name(result),
        branch_calls=result["branch"],
        native_calls=result["native"],
        batch_size=result["batch"],
        uses_gpu_staging=kernel,
        # Bytes over the link are the useful bytes on both paths. The
        # kernel path moves them once more inside GPU memory.
        gpu_local_bytes=moved_blocks * cell.block_bytes * G.LAYERS if kernel else 0,
    )
    if kernel:
        # From the plan, not counted in the native code: one launch for
        # each batch of chunks and one staging copy for each chunk, more
        # where a host object lies over a pin boundary.
        out["kernel_launches_planned"] = -(-chunks_moved // result["batch"])
        out["staging_copies_planned"] = chunks_moved
    if result["native"].get("execute_direct_copy_transfer"):
        out["copy_entries"] = result["ops"]
        out["entries_if_one_per_layer_and_page"] = one_d
        out["entries_if_one_per_page_over_all_layers"] = two_d
        out["copy_entry_form"] = (
            "one entry per layer and page"
            if result["ops"] >= one_d
            else "one 2-D copy per page over all layers"
        )
    return out


def emit_timed(case, direction, samples, fault, extra):
    wall = [s["wall_ns"] / 1e9 for s in samples]
    events = [s["event_us"] for s in samples]
    G.emit(
        case=case,
        direction=direction,
        wall=wall,
        enqueue_s=[s["enqueue_ns"] / 1e9 for s in samples],
        wall_ns=[s["wall_ns"] for s in samples],
        enqueue_ns=[s["enqueue_ns"] for s in samples],
        stage_ids_ns=[s["stage_ids_ns"] for s in samples],
        event_us=events if events[0] is not None else None,
        wall_p50_s=round(G.pct(wall, 0.5), 6),
        wall_p95_s=round(G.pct(wall, 0.95), 6),
        wall_min_s=round(min(wall), 6),
        wall_max_s=round(max(wall), 6),
        enqueue_p50_s=round(G.pct([s["enqueue_ns"] / 1e9 for s in samples], 0.5), 6),
        trials=len(samples),
        verified=fault is None,
        fault=fault,
        **extra,
    )


def run_pattern(cell, pattern, seed, cases):
    ids_np = G.page_ids(pattern, cell.n_blocks, cell.pool_blocks, seed=seed)
    ids = [int(x) for x in ids_np]
    idt = torch.as_tensor(ids_np, device=DEVICE)
    base = dict(cell.info, pattern=pattern, runs=G.runs(ids_np), seed=seed)
    floor = cell.info["direct_floor_bytes"]
    rule = (
        "direct copy"
        if cell.info["batch_copy_available"]
        and cell.info["layout_direct_eligible"]
        and cell.block_bytes >= floor
        else "kernel"
    )
    live = []
    for case in cases:
        reason = None
        if case == "forced_direct":
            if not cell.info["batch_copy_available"]:
                reason = "this build or driver has no batched driver copy"
            elif not cell.info["layout_direct_eligible"]:
                reason = "the native check refuses this layout"
        if reason:
            G.emit(nbytes=0, case=case, skipped=True, reason=reason, **base)
        else:
            live.append(case)
    if not live:
        return

    faults = {}
    for direction, name in ((D2H, "gpu_to_host"), (H2D, "host_to_gpu")):
        want = None
        if direction == D2H:
            want = cell.pages_now(idt).contiguous()
        else:
            cell.fill_host()
        first = {}
        for case in live:
            if direction == D2H:
                result, bad = cell.check_store(ids, idt, case, want)
            else:
                result, bad = cell.check_load(ids, idt, case)
            bad = bad or branch_fault(case, result)
            faults[(case, name)] = bad
            first[case] = result
        samples = {case: [] for case in live}
        for trial in range(G.TRIALS):
            turn = trial % len(live)
            for case in live[turn:] + live[:turn]:
                samples[case].append(cell.transfer(ids, direction, case))
        # Every case wrote the same bytes; the state after the last
        # trial must still be right.
        if direction == D2H:
            after = cell.store_fault(idt, want)
        else:
            after = cell.load_fault(idt)
        del want
        if after:
            after = "after the timed trials: " + after
        for case in live:
            last = samples[case][-1] if samples[case] else first[case]
            bad = faults[(case, name)] or branch_fault(case, last) or after
            extra = dict(base, **describe(cell, last, cell.n_blocks))
            extra["rule_predicts"] = rule
            if case == "auto":
                extra["auto_follows_rule"] = extra["mechanism"].startswith(rule)
            if case == "forced_direct":
                extra["floor_override_bytes"] = 0
                extra["same_path_as_auto"] = rule == "direct copy"
            if samples[case]:
                emit_timed(case, name, samples[case], bad, extra)
            else:
                G.emit(
                    nbytes=0,
                    case=case,
                    direction=name,
                    verified=bad is None,
                    fault=bad,
                    **extra,
                )

    # A load that leaves a prefix alone: one chunk and one block, or one
    # block when the sequence has one chunk.
    skip = cell.ct + cell.bt if cell.n_chunks > 1 else cell.bt
    for case in live:
        result, bad = cell.check_load(ids, idt, case, skip=skip)
        bad = bad or branch_fault(case, result)
        G.emit(
            nbytes=0,
            case=case,
            direction="host_to_gpu",
            check="prefix_skip",
            skip_tokens=skip,
            verified=bad is None,
            fault=bad,
            **dict(base, **describe(cell, result, cell.n_blocks - skip // cell.bt)),
        )
    # Leave the pool as it was for the next pattern.
    all_blocks = torch.arange(cell.pool_blocks, device=DEVICE)
    for layer in range(G.LAYERS):
        cell.fused16[layer].view(cell.pool_blocks, cell.block_elems).copy_(
            page_fill(layer, all_blocks, cell.elems)
        )


def dispatcher(block_tokens, chunk_tokens, mods, probe, cases):
    cell = Cell(block_tokens, chunk_tokens, mods, probe)
    try:
        for pattern in G.PATTERNS:
            seeds = G.SEEDS if pattern != "contiguous" else G.SEEDS[:1]
            for seed in seeds:
                run_pattern(cell, pattern, seed, cases)
    finally:
        cell.close()


def main():
    name = torch.cuda.get_device_name(0) if ON_GPU else "cpu"
    print(f"# lmcache torch {torch.__version__} {name}", file=sys.stderr)
    tests = os.environ.get("GATHER_LMCACHE_TESTS", "primitive,dispatcher").split(",")
    cases = os.environ.get("GATHER_LMCACHE_CASES", ",".join(CASES)).split(",")
    unknown = [c for c in cases if c not in CASES] + [
        t for t in tests if t not in ("primitive", "dispatcher")
    ]
    if unknown:
        raise SystemExit(f"bench_lmcache.py: unknown test or case {unknown}")
    if ON_GPU:
        torch.cuda.init()
    has_direct = hasattr(device_ops, "execute_direct_copy_transfer")
    G.emit(
        nbytes=0,
        engine="lmcache",
        version=lmcache_version(),
        mechanism="capabilities",
        device=DEVICE,
        direct_copy_entry_point=has_direct,
        batch_memcpy_supported=bool(has_direct and device_ops.batch_memcpy_supported()),
        native_plan_entry_point=hasattr(device_ops, "execute_object_group_transfer"),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        extension_linked_runtime=extension_runtime(),
        **(cuda_versions() if ON_GPU else {}),
    )
    if "primitive" in tests and ON_GPU:
        for bt, ct in G.cells([(16, 256), (64, 256), (4, 256), (1, 256), (16, 64)]):
            try:
                one(bt, ct)
            except Exception as e:
                traceback.print_exc()
                G.fail(
                    engine="lmcache",
                    test="primitive",
                    page_tokens=bt,
                    unit_tokens=ct,
                    error=repr(e),
                )
            torch.cuda.empty_cache()
    if "dispatcher" in tests:
        from lmcache.v1.multiprocess.object_group_transfer import (
            direct_copy,
            dispatch,
            planning,
            staged,
        )

        mods = dict(direct=direct_copy, planning=planning, staged=staged)
        probe = Probe()
        probe.install(dispatch)
        default = [(16, 256), (8, 256), (4, 256), (64, 256)]
        for bt, ct in G.cells(default, "GATHER_DISPATCH_CELLS"):
            try:
                dispatcher(bt, ct, mods, probe, cases)
            except Exception as e:
                traceback.print_exc()
                G.fail(
                    engine="lmcache",
                    test="dispatcher",
                    page_tokens=bt,
                    unit_tokens=ct,
                    error=repr(e),
                )
            if ON_GPU:
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
