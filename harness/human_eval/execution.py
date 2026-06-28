"""Secure-ish execution for untrusted model-generated code.

Adapted from https://github.com/openai/human-eval (MIT License).
OpenAI explicitly warns this is NOT a full security sandbox; we run code in an
isolated subprocess with reliability_guard, timeouts, and temp directories.
For production use, prefer Docker/gVisor/Firecracker.
"""

from __future__ import annotations

import contextlib
import faulthandler
import io
import multiprocessing
import os
import platform
import signal
import tempfile
from typing import Any

DEFAULT_TIMEOUT = 10.0
DEFAULT_MEMORY_BYTES = 512 * 1024 * 1024


def unsafe_execute(problem: dict[str, Any], completion: str, timeout: float, result: list) -> None:
    with create_tempdir():
        import shutil

        rmtree = shutil.rmtree
        rmdir = os.rmdir
        chdir = os.chdir

        reliability_guard(maximum_memory_bytes=DEFAULT_MEMORY_BYTES)

        check_program = (
            problem["prompt"]
            + completion
            + "\n"
            + problem["test"]
            + "\n"
            + f"check({problem['entry_point']})"
        )

        try:
            exec_globals: dict[str, Any] = {}
            with swallow_io():
                with time_limit(timeout):
                    exec(check_program, exec_globals)
            result.append("passed")
        except TimeoutException:
            result.append("timed out")
        except AssertionError:
            result.append("failed: unit tests did not pass (assertion failure)")
        except BaseException as exc:
            result.append(f"failed: {exc}")

        shutil.rmtree = rmtree
        os.rmdir = rmdir
        os.chdir = chdir


def check_correctness(
    problem: dict[str, Any],
    completion: str,
    timeout: float = DEFAULT_TIMEOUT,
    completion_id: int | None = None,
) -> dict[str, Any]:
    if platform.system() == "Windows":
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        result = manager.list()
        process = ctx.Process(
            target=unsafe_execute,
            args=(problem, completion, timeout, result),
        )
    else:
        manager = multiprocessing.Manager()
        result = manager.list()
        process = multiprocessing.Process(
            target=unsafe_execute,
            args=(problem, completion, timeout, result),
        )

    process.start()
    process.join(timeout=timeout + 1)
    if process.is_alive():
        process.kill()
        process.join()

    if not result:
        result.append("timed out")

    return {
        "task_id": problem["task_id"],
        "passed": result[0] == "passed",
        "result": result[0],
        "completion_id": completion_id,
    }


@contextlib.contextmanager
def time_limit(seconds: float):
    if hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM"):
        def signal_handler(signum, frame):
            raise TimeoutException("Timed out!")

        signal.setitimer(signal.ITIMER_REAL, seconds)
        signal.signal(signal.SIGALRM, signal_handler)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    else:
        # Windows has no SIGALRM; rely on outer Process.join(timeout=...) in check_correctness.
        yield


@contextlib.contextmanager
def swallow_io():
    stream = WriteOnlyStringIO()
    with contextlib.redirect_stdout(stream):
        with contextlib.redirect_stderr(stream):
            with redirect_stdin(stream):
                yield


@contextlib.contextmanager
def create_tempdir():
    with tempfile.TemporaryDirectory() as dirname:
        with chdir(dirname):
            yield dirname


class TimeoutException(Exception):
    pass


class WriteOnlyStringIO(io.StringIO):
    def read(self, *args, **kwargs):
        raise OSError

    def readline(self, *args, **kwargs):
        raise OSError

    def readlines(self, *args, **kwargs):
        raise OSError

    def readable(self, *args, **kwargs):
        return False


class redirect_stdin(contextlib._RedirectStream):  # type: ignore[misc]
    _stream = "stdin"


@contextlib.contextmanager
def chdir(root: str):
    if root == ".":
        yield
        return
    cwd = os.getcwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(cwd)


def reliability_guard(maximum_memory_bytes: int | None = None) -> None:
    if maximum_memory_bytes is not None and platform.system() != "Windows":
        import resource

        try:
            resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
            resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
            if platform.uname().system != "Darwin":
                resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
        except ValueError:
            # macOS often rejects lowering RLIMIT_AS below the current limit.
            pass

    faulthandler.disable()

    import builtins

    builtins.exit = None
    builtins.quit = None

    os.environ["OMP_NUM_THREADS"] = "1"
    os.kill = None
    os.system = None
    os.putenv = None
    os.remove = None
    os.removedirs = None
    os.rmdir = None
    os.fchdir = None
    os.setuid = None
    os.fork = None
    os.forkpty = None
    os.killpg = None
    os.rename = None
    os.renames = None
    os.truncate = None
    os.replace = None
    os.unlink = None
    os.fchmod = None
    os.fchown = None
    os.chmod = None
    os.chown = None
    os.chroot = None
    os.lchflags = None
    os.lchmod = None
    os.lchown = None
    os.getcwd = None
    os.chdir = None

    import shutil

    shutil.rmtree = None
    shutil.move = None
    shutil.chown = None

    import subprocess

    subprocess.Popen = None  # type: ignore[misc, assignment]

    import sys

    sys.modules["ipdb"] = None
    sys.modules["joblib"] = None
    sys.modules["resource"] = None
    sys.modules["psutil"] = None
    sys.modules["tkinter"] = None
