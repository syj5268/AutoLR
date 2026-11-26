from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from .path_safety import is_safe_artifact_segment


_OPEN_SUPPORTS_DIR_FD = os.open in os.supports_dir_fd
_MKDIR_SUPPORTS_DIR_FD = os.mkdir in os.supports_dir_fd
_STAT_SUPPORTS_DIR_FD = os.stat in os.supports_dir_fd
_STAT_SUPPORTS_NOFOLLOW = os.stat in os.supports_follow_symlinks


@dataclass(frozen=True, slots=True)
class RunAttempt:
    run_group_id: str
    attempt_id: str
    group_dir: Path
    run_dir: Path


def _directory_open_flags() -> int:
    required = ("O_CLOEXEC", "O_DIRECTORY", "O_NOFOLLOW")
    if (
        any(not hasattr(os, name) for name in required)
        or not _OPEN_SUPPORTS_DIR_FD
        or not _MKDIR_SUPPORTS_DIR_FD
        or not _STAT_SUPPORTS_DIR_FD
        or not _STAT_SUPPORTS_NOFOLLOW
    ):
        raise OSError(
            errno.ENOTSUP, "descriptor-bound no-follow allocation unavailable"
        )
    return os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW


def _assert_group_owner(
    results_fd: int,
    run_group_id: str,
    owner_identity: tuple[int, int],
) -> None:
    try:
        current = os.stat(
            run_group_id,
            dir_fd=results_fd,
            follow_symlinks=False,
        )
    except OSError as error:
        raise RuntimeError("run group owner changed during attempt allocation") from error
    if (
        not stat.S_ISDIR(current.st_mode)
        or (current.st_dev, current.st_ino) != owner_identity
    ):
        raise RuntimeError("run group owner changed during attempt allocation")


def _directory_identity(fd: int) -> tuple[int, int]:
    info = os.fstat(fd)
    if not stat.S_ISDIR(info.st_mode):
        raise RuntimeError("attempt path owner changed at handoff")
    return (info.st_dev, info.st_ino)


def _verified_run_attempt_handoff(
    *,
    results_root: Path,
    results_identity: tuple[int, int],
    run_group_id: str,
    group_identity: tuple[int, int],
    attempt_id: str,
    attempt_identity: tuple[int, int],
    directory_flags: int,
) -> RunAttempt:
    group_dir = results_root / run_group_id
    run_dir = group_dir / attempt_id
    reopened_fds: list[int] = []
    try:
        canonical_results = results_root.resolve(strict=True)
        canonical_group = group_dir.resolve(strict=True)
        canonical_run = run_dir.resolve(strict=True)
        if (
            canonical_results != results_root
            or canonical_group.parent != canonical_results
            or canonical_run.parent != canonical_group
            or canonical_group != group_dir
            or canonical_run != run_dir
        ):
            raise RuntimeError("attempt path owner changed at handoff")

        for path, expected_identity in (
            (canonical_results, results_identity),
            (canonical_group, group_identity),
            (canonical_run, attempt_identity),
        ):
            reopened_fd = os.open(path, directory_flags)
            reopened_fds.append(reopened_fd)
            if _directory_identity(reopened_fd) != expected_identity:
                raise RuntimeError("attempt path owner changed at handoff")

        return RunAttempt(
            run_group_id=run_group_id,
            attempt_id=attempt_id,
            group_dir=canonical_group,
            run_dir=canonical_run,
        )
    except OSError as error:
        raise RuntimeError("attempt path owner changed at handoff") from error
    finally:
        for reopened_fd in reversed(reopened_fds):
            os.close(reopened_fd)


def allocate_run_attempt(results_dir: Path, run_group_id: str) -> RunAttempt:
    if not is_safe_artifact_segment(run_group_id):
        raise ValueError("run ID must be one safe path segment")

    directory_flags = _directory_open_flags()
    results_root = Path(results_dir).expanduser().resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    results_fd = -1
    group_fd = -1
    attempt_fd = -1
    try:
        results_fd = os.open(results_root, directory_flags)
        results_identity = _directory_identity(results_fd)
        try:
            os.mkdir(run_group_id, dir_fd=results_fd)
        except FileExistsError:
            pass
        try:
            group_fd = os.open(run_group_id, directory_flags, dir_fd=results_fd)
        except OSError as error:
            if error.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError("run group path must be a real directory") from None
            raise
        group_info = os.fstat(group_fd)
        if not stat.S_ISDIR(group_info.st_mode):
            raise ValueError("run group path must be a real directory")
        group_identity = (group_info.st_dev, group_info.st_ino)
        _assert_group_owner(results_fd, run_group_id, group_identity)

        for ordinal in range(1, 1000):
            attempt_id = f"attempt_{ordinal:03d}"
            try:
                os.mkdir(attempt_id, dir_fd=group_fd)
            except FileExistsError:
                _assert_group_owner(results_fd, run_group_id, group_identity)
                continue
            attempt_fd = os.open(attempt_id, directory_flags, dir_fd=group_fd)
            attempt_identity = _directory_identity(attempt_fd)
            _assert_group_owner(results_fd, run_group_id, group_identity)
            return _verified_run_attempt_handoff(
                results_root=results_root,
                results_identity=results_identity,
                run_group_id=run_group_id,
                group_identity=group_identity,
                attempt_id=attempt_id,
                attempt_identity=attempt_identity,
                directory_flags=directory_flags,
            )

        raise RuntimeError("run group exhausted 999 attempts")
    finally:
        if attempt_fd >= 0:
            os.close(attempt_fd)
        if group_fd >= 0:
            os.close(group_fd)
        if results_fd >= 0:
            os.close(results_fd)
