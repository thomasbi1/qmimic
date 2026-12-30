"""Settings of the process, to be made before JAX's first computation."""

from __future__ import annotations

import os
import time
from pathlib import Path

import jax


def configure_jax(preallocate: bool):
    """Set defaults for what the environment does not set, and check that there is a GPU."""
    flags = os.environ.get("XLA_FLAGS", "")
    for flag, value in (
        ("xla_gpu_enable_triton_gemm", "false"),  # cuBLAS for every matrix product: faster here than XLA's own kernels
        ("xla_gpu_enable_cublaslt", "true"),
    ):
        if flag not in flags:
            flags += f" --{flag}={value}"
    os.environ["XLA_FLAGS"] = flags.strip()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true" if preallocate else "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    if jax.config.jax_compilation_cache_dir is None:
        jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache" / "qmimic" / "jax"))
    if jax.default_backend() != "gpu":
        raise SystemExit("JAX finds no GPU. QMimic needs an NVIDIA GPU and a recent enough driver (see README.md).")


def seconds_since_process_start() -> float:
    ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    return time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf("SC_CLK_TCK")
