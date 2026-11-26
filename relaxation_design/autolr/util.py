from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

MAX_CAPTURED_OUTPUT = 8000


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


_UMASK = _current_umask()


def _tail(text: str, limit: int = MAX_CAPTURED_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return "...[truncated]...\n" + text[-limit:]


def run_command(
    cmd: Sequence[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    try:
        proc = subprocess.run(  # noqa: S603
            [str(part) for part in cmd],
            cwd=str(cwd) if cwd is not None else None,
            timeout=timeout,
            env=merged_env,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "returncode": proc.returncode,
            "timed_out": False,
            "stdout": _tail(proc.stdout or ""),
            "stderr": _tail(proc.stderr or ""),
            "duration_sec": time.monotonic() - start,
            "cmd": [str(part) for part in cmd],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "timed_out": True,
            "stdout": _tail(exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            "stderr": _tail(exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")),
            "duration_sec": time.monotonic() - start,
            "cmd": [str(part) for part in cmd],
        }
    except OSError as exc:
        return {
            "returncode": -1,
            "timed_out": False,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "duration_sec": time.monotonic() - start,
            "cmd": [str(part) for part in cmd],
        }


def write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115
        "w",
        encoding="utf-8",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with tmp as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp.name, 0o666 & ~_UMASK)
        os.replace(tmp.name, target)
    except BaseException:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        raise
    return target


@contextlib.contextmanager
def file_lock(path: str | os.PathLike[str]) -> Iterator[None]:
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover
        yield
        return
    with lock_path.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def link_or_copy(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    src, dst = Path(source), Path(target)
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
    except OSError:
        import shutil

        shutil.copyfile(src, dst)
