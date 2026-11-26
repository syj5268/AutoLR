from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

COMMIT_LENGTH = 12
_TIMEOUT_SEC = 20.0


def _run(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                              timeout=_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or proc.stderr or "").strip()
    return out if proc.returncode == 0 and out else None


def git_state(repo_root: Path) -> dict[str, Any]:
    head = _run(["git", "rev-parse", "HEAD"], repo_root)
    if head is None:
        return {}
    status = _run(["git", "status", "--porcelain"], repo_root)
    out: dict[str, Any] = {"commit": head[:COMMIT_LENGTH], "dirty": bool(status)}
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    if branch and branch != "HEAD":
        out["branch"] = branch
    return out


def _version(text: str | None) -> str | None:
    if not text:
        return None
    match = re.search(r"\d+\.\d+(?:\.\d+)*", text)
    return match.group(0) if match else text.splitlines()[0][:80]


@lru_cache(maxsize=1)
def _tool_versions(julia_bin: str, repo_root_str: str) -> dict[str, Any]:
    repo_root = Path(repo_root_str)
    out: dict[str, Any] = {"python": platform.python_version()}
    julia = _version(_run([julia_bin, "--version"]))
    if julia:
        out["julia"] = julia
    gurobi = _version(_run([
        julia_bin, "--project=" + str(repo_root / "lr_engine"),
        "-e", "using Gurobi; a=Ref{Cint}(); b=Ref{Cint}(); c=Ref{Cint}(); "
              "ccall((:GRBversion, Gurobi.libgurobi), Cvoid, "
              "(Ptr{Cint},Ptr{Cint},Ptr{Cint}), a, b, c); "
              "print(a[], '.', b[], '.', c[])",
    ])) or _version(_run(["gurobi_cl", "--version"]))
    if gurobi:
        out["gurobi"] = gurobi
    return out


def machine() -> dict[str, Any]:
    out: dict[str, Any] = {"host": socket.gethostname(), "cpu_count": os.cpu_count()}
    for name, key in (("PHASE1_SERVER", "server"), ("PHASE1_JOBS", "jobs_parallel")):
        value = os.environ.get(name)
        if value:
            out[key] = int(value) if key == "jobs_parallel" and value.isdigit() else value
    return out


def collect(cfg: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(cfg.get("repo_root") or Path(__file__).resolve().parents[3])
    julia_bin = str(cfg.get("julia_bin") or "julia")
    out: dict[str, Any] = {"machine": machine(), "versions": dict(_tool_versions(julia_bin, str(repo_root)))}
    git = git_state(repo_root)
    if git:
        out["git"] = git
    marker = ((cfg.get("lr") or {}).get("base_bundle_params") or {}).get("lr_code_version")
    if marker:
        out["lr_code_version"] = marker
    out["argv"] = [Path(sys.argv[0]).name, *sys.argv[1:]][:12]
    return out
