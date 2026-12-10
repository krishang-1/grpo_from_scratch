"""Run model-written Python against unit tests, for a verifiable coding reward.

Each candidate runs in its own `python -I` subprocess, in a fresh temporary directory,
with a wall-clock timeout and (on Linux) CPU-time and memory limits. This contains
accidents (infinite loops, memory blow-ups) and keeps one candidate from seeing
another, but it is NOT a security sandbox: only run it on a disposable machine
(Kaggle, a container), never on your own laptop with untrusted model output.
"""
from __future__ import annotations

import os
import re
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """The last fenced code block (```python ...```), or None if there isn't one."""
    blocks = _FENCE.findall(text)
    return blocks[-1].strip() if blocks else None


def _limits():  # pragma: no cover - runs in the child process
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    gb = 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (2 * gb, 2 * gb))


def run_tests(code: str, tests: list[str], setup: str = "", timeout: float = 6.0) -> bool:
    """True only if every assert actually ran and passed within the timeout.

    A clean exit code alone is not enough: code that calls sys.exit(0) / os._exit(0) before the
    asserts would exit cleanly without testing anything (free reward for a policy that finds it).
    So the program prints a random one-time token after the last assert, and a pass requires
    seeing it. The token is fresh per run, so the candidate can't print it itself.
    """
    token = secrets.token_hex(16)
    program = "\n".join([setup, code, *tests, f"print({token!r})", ""])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "candidate.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path], cwd=d, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout,
                preexec_fn=_limits if sys.platform.startswith("linux") else None,
            )
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0 and token in proc.stdout.decode("utf-8", "replace")


def score_many(codes: list[str | None], tests: list[list[str]], setups: list[str],
               workers: int = 8, timeout: float = 6.0) -> list[bool]:
    """Run candidates in parallel; a missing code block scores False without running."""
    def one(args):
        code, t, s = args
        return False if code is None else run_tests(code, t, s, timeout)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, zip(codes, tests, setups)))
