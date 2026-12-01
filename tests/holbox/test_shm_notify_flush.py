# SPDX-License-Identifier: Apache-2.0
"""The shm_broadcast notify flush: a quick second wake-up must reach the reader. CPU only.

The patch module is loaded from its file with stand-ins for ``vllm_neuron.envs`` and vLLM's
``shm_broadcast``, so this runs without vLLM installed. The stand-in ``SpinCondition`` uses the
same socket options as vLLM 0.29's: PUB with ``SNDHWM=1`` for the writer, SUB with
``CONFLATE=1`` for the reader.
"""

import importlib.util
import platform
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

zmq = pytest.importorskip("zmq")

REPO = Path(__file__).resolve().parents[2]
PATCH = REPO / "vllm_neuron/vllm/patches/shm_reader_spin_patch.py"
SHM = "vllm.distributed.device_communicators.shm_broadcast"


class SpinCondition:
    """vLLM 0.29's notify socket setup, without the reader's wait logic."""

    def __init__(self, is_reader, context, notify_address, busy_loop_s: float = 1):
        self.busy_loop_s = busy_loop_s
        if is_reader:
            self.local_notify_socket = context.socket(zmq.SUB)
            self.local_notify_socket.setsockopt(zmq.CONFLATE, 1)
            self.local_notify_socket.setsockopt_string(zmq.SUBSCRIBE, "")
            self.local_notify_socket.connect(notify_address)
        else:
            self.local_notify_socket = context.socket(zmq.PUB)
            self.local_notify_socket.setsockopt(zmq.SNDHWM, 1)
            self.local_notify_socket.bind(notify_address)

    def notify(self):
        self.local_notify_socket.send(b"\x00")


def _fresh_spin_condition() -> type:
    """A subclass with its own ``__init__``, since the patch rewrites ``__init__.__defaults__``."""

    def __init__(self, is_reader, context, notify_address, busy_loop_s=1):
        SpinCondition.__init__(self, is_reader, context, notify_address, busy_loop_s)

    return type("SpinCondition", (SpinCondition,), {"__init__": __init__})


def _load_patch(monkeypatch, spin: bool, flush: bool):
    """Fresh stand-ins and a fresh copy of the patch module, so every test starts unpatched."""
    cls = _fresh_spin_condition()
    shm = types.ModuleType(SHM)
    shm.SpinCondition = cls
    shm.SHM_READER_RECHECK_INTERVAL_MS = 5000
    envs = types.SimpleNamespace(
        VLLM_NEURON_SHM_READER_SPIN_PATCH=spin, VLLM_NEURON_SHM_NOTIFY_FLUSH=flush
    )
    pkg = types.ModuleType("vllm_neuron")
    pkg.envs = envs
    monkeypatch.setitem(sys.modules, "vllm_neuron", pkg)
    monkeypatch.setitem(sys.modules, "vllm_neuron.envs", envs)
    parts = SHM.split(".")
    for i in range(1, len(parts)):
        name = ".".join(parts[:i])
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        if i > 1:
            setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
    setattr(sys.modules[".".join(parts[:-1])], parts[-1], shm)
    monkeypatch.setitem(sys.modules, SHM, shm)

    spec = importlib.util.spec_from_file_location(
        "shm_reader_spin_patch_under_test", PATCH
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec.loader.exec_module(mod)
    mod.apply_shm_reader_spin_patch()
    return cls


def _quick_second_wakeups_delivered(cls, trials: int = 20, gap_s: float = 2e-4) -> int:
    """Send two wake-ups ``gap_s`` apart, the reader taking the first. Count second arrivals."""
    ctx = zmq.Context()
    addr = f"ipc://{tempfile.mkdtemp()}/notify"
    writer = cls(is_reader=False, context=ctx, notify_address=addr)
    reader = cls(is_reader=True, context=ctx, notify_address=addr)
    sub = reader.local_notify_socket
    try:
        deadline = time.monotonic() + 5
        while not sub.poll(10):  # wait until the subscription is live
            assert time.monotonic() < deadline, "reader never connected"
            writer.notify()
        sub.recv()
        time.sleep(0.02)
        while sub.poll(0):
            sub.recv()

        delivered = 0
        for _ in range(trials):
            t0 = time.perf_counter()
            writer.notify()
            assert sub.poll(1000), "first wake-up lost"
            sub.recv()
            while time.perf_counter() < t0 + gap_s:
                pass
            writer.notify()
            if sub.poll(50):
                sub.recv()
                delivered += 1
            time.sleep(0.005)
        return delivered
    finally:
        writer.local_notify_socket.close(0)
        sub.close(0)
        ctx.term()


@pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"),
    reason="libzmq throttles command processing by TSC, which it reads only on x86",
)
def test_quick_second_wakeup_is_dropped_without_flush(monkeypatch):
    """Why the flush exists. If this starts failing, libzmq changed and the flush may be moot."""
    cls = _load_patch(monkeypatch, spin=True, flush=False)
    assert _quick_second_wakeups_delivered(cls) == 0


def test_flush_delivers_quick_second_wakeup(monkeypatch):
    cls = _load_patch(monkeypatch, spin=True, flush=True)
    assert _quick_second_wakeups_delivered(cls) == 20


def test_flush_is_off_by_default_and_needs_the_spin_patch(monkeypatch):
    assert (
        _load_patch(monkeypatch, spin=True, flush=False).notify is SpinCondition.notify
    )
    assert (
        _load_patch(monkeypatch, spin=False, flush=True).notify is SpinCondition.notify
    )


def test_spin_patch_still_shortens_the_reader_spin(monkeypatch):
    cls = _load_patch(monkeypatch, spin=True, flush=True)
    assert cls.__init__.__defaults__ == (0.0002,)
    assert sys.modules[SHM].SHM_READER_RECHECK_INTERVAL_MS == 5
