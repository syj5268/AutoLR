from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SMOKE_RUNNER_JL = os.path.join(REPO_ROOT, "primal_heuristic", "julia", "smoke_runner.jl")

ENV_WHITELIST_PREFIXES = ("JULIA_", "GRB_", "GUROBI_", "LC_", "XDG_")
ENV_WHITELIST_EXACT = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR",
                       "TEMP", "TMP", "LANG", "TERM")

TAIL_LIMIT = 8000


def restricted_env(base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    src = dict(os.environ if base_env is None else base_env)
    out: dict[str, str] = {}
    for k, v in src.items():
        if k in ENV_WHITELIST_EXACT or k.startswith(ENV_WHITELIST_PREFIXES):
            out[k] = v
    return out


def _tail(text: str, limit: int = TAIL_LIMIT) -> str:
    if text is None:
        return ""
    return text if len(text) <= limit else "…[truncated]\n" + text[-limit:]


@dataclass
class JuliaRunResult:
    returncode: Optional[int]
    timed_out: bool
    duration_sec: float
    stdout_tail: str = ""
    stderr_tail: str = ""
    output: Optional[dict[str, Any]] = None
    output_error: str = ""
    command: list[str] = field(default_factory=list)


class JuliaRunner:
    def __init__(
        self,
        *,
        julia_bin: str = "julia",
        repo_root: str = REPO_ROOT,
        runner_script: str = SMOKE_RUNNER_JL,
        timeout_sec: float = 900.0,
        spawn: Optional[Callable[..., tuple]] = None,
    ) -> None:
        self.julia_bin = julia_bin
        self.repo_root = repo_root
        self.runner_script = runner_script
        self.timeout_sec = timeout_sec
        self._spawn = spawn

    def _default_spawn(self, cmd: list[str], env: dict[str, str], cwd: str,
                       timeout: float) -> tuple:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, stdout, stderr, False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            stdout, stderr = proc.communicate()
            return None, stdout, stderr, True

    def run(self, config: dict[str, Any], *, config_path: str,
            timeout_sec: Optional[float] = None) -> JuliaRunResult:
        output_path = config["output_path"]
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        if os.path.exists(output_path):
            os.unlink(output_path)

        cmd = [self.julia_bin, "--startup-file=no", self.runner_script,
               config_path]
        env = restricted_env()
        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec

        t0 = time.monotonic()
        spawn = self._spawn or self._default_spawn
        returncode, stdout, stderr, timed_out = spawn(cmd, env, self.repo_root,
                                                      timeout)
        duration = time.monotonic() - t0

        result = JuliaRunResult(
            returncode=returncode,
            timed_out=timed_out,
            duration_sec=duration,
            stdout_tail=_tail(stdout or ""),
            stderr_tail=_tail(stderr or ""),
            command=cmd,
        )

        if os.path.isfile(output_path):
            try:
                with open(output_path, "r", encoding="utf-8") as f:
                    result.output = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                result.output_error = f"failed to read runner output: {e}"
        elif not timed_out:
            result.output_error = "runner produced no output JSON"

        return result
