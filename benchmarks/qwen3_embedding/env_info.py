# SPDX-License-Identifier: Apache-2.0
"""Record where a number came from: git commit, package versions, instance, env.

Every result file embeds this, so two runs can be compared only when they match.
Run directly to print it:  python env_info.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

_PACKAGES = [
    "vllm",
    "vllm-neuron",
    "torch",
    "libtorch-neuronx-lite",
    "neuronx-cc",
    "nki",
    "nkilib",
    "transformers",
]

_ENV_KEYS = [
    "NEURON_LOGICAL_NC_CONFIG",
    "VLLM_NEURON_BACKEND",
    "VLLM_CACHE_ROOT",
    "VLLM_NEURON_DISABLE_NKI_KERNELS",
    "NEURON_RT_VISIBLE_CORES",
]

_REPO = Path(__file__).resolve().parents[2]


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(
            cmd, cwd=_REPO, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _instance_type() -> str | None:
    """EC2 instance type via IMDSv2; None off EC2."""
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type",
            headers={"X-aws-ec2-metadata-token": token},
        )
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except OSError:
        return None


def _versions() -> dict[str, str | None]:
    out = {}
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _neuron_devices() -> int | None:
    if not shutil.which("neuron-ls"):
        return None
    raw = _run(["neuron-ls", "--json-output"])
    try:
        return len(json.loads(raw)) if raw else None
    except json.JSONDecodeError:
        return None


def collect() -> dict:
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {
            "commit": _run(["git", "rev-parse", "HEAD"]),
            "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "dirty": bool(_run(["git", "status", "--porcelain"])),
        },
        "host": {
            "instance_type": _instance_type(),
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "neuron_devices": _neuron_devices(),
        },
        "packages": _versions(),
        "env": {k: os.environ.get(k) for k in _ENV_KEYS},
    }


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))
