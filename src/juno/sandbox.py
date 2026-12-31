"""Sandbox execution abstractions.

``LocalSubprocessSandbox`` executes code on the host.  It is for explicitly
trusted development only and is not a security boundary.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404 - explicitly trusted local subprocess sandbox
import sys
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol


@dataclass
class SandboxResult(Mapping[str, Any]):
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Mapping):
            return dict(self) == dict(other)
        return super().__eq__(other)


class Sandbox(Protocol):
    def run_python(self, code: str, timeout: float | None = None) -> SandboxResult: ...

    def close(self) -> None: ...


class E2BSandbox:
    """Adapter for the optional ``e2b-code-interpreter`` package."""

    def __init__(
        self,
        api_key: str | None = None,
        template: str | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.template = template
        self.timeout = timeout
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from e2b_code_interpreter import Sandbox as E2BSandboxClient
        except ImportError as exc:
            raise RuntimeError(
                "E2B support requires the optional 'e2b-code-interpreter' package"
            ) from exc

        options: dict[str, Any] = {}
        if self.api_key:
            options["api_key"] = self.api_key
        if self.template:
            options["template"] = self.template
        if hasattr(E2BSandboxClient, "create"):
            self._client = E2BSandboxClient.create(**options)
        else:
            self._client = E2BSandboxClient(**options)
        return self._client

    def run_python(self, code: str, timeout: float | None = None) -> SandboxResult:
        if not isinstance(code, str):
            raise TypeError("code must be a string")
        client = self._get_client()
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            execution = client.run_code(code, timeout=effective_timeout)
            if isinstance(execution, Mapping):
                stdout = execution.get("stdout", "")
                stderr = execution.get("stderr", "")
                error = execution.get("error")
                exit_code = execution.get("exit_code", 0)
                timed_out = execution.get("timed_out", False)
            else:
                stdout = getattr(execution, "stdout", "") or ""
                stderr = getattr(execution, "stderr", "") or ""
                error = getattr(execution, "error", None)
                exit_code = getattr(execution, "exit_code", 0)
                timed_out = bool(getattr(execution, "timed_out", False))
            if isinstance(stdout, list):
                stdout = "\n".join(str(item) for item in stdout)
            if isinstance(stderr, list):
                stderr = "\n".join(str(item) for item in stderr)
            if callable(exit_code):
                exit_code = exit_code()
            return SandboxResult(
                stdout=str(stdout),
                stderr=str(stderr),
                exit_code=int(exit_code or 0),
                timed_out=bool(timed_out),
                error=str(error) if error is not None else None,
            )
        except TypeError:
            execution = client.run_code(code)
            return SandboxResult(
                stdout=str(getattr(execution, "stdout", "") or ""),
                stderr=str(getattr(execution, "stderr", "") or ""),
                exit_code=int(getattr(execution, "exit_code", 0) or 0),
                error=(
                    str(getecution.error)
                    if (getecution := getattr(execution, "error", None)) is not None
                    else None
                ),
            )

    def close(self) -> None:
        if self._client is None:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
        else:
            kill = getattr(self._client, "kill", None)
            if callable(kill):
                kill()
        self._client = None


class LocalSubprocessSandbox:
    """Restricted-environment subprocess sandbox for trusted development.

    This does not create an OS isolation boundary.  Never present it as secure,
    and do not run untrusted code with it.
    """

    def __init__(
        self,
        *,
        trusted: bool = False,
        timeout: float = 30.0,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if trusted is not True:
            raise PermissionError(
                "LocalSubprocessSandbox requires trusted=True; "
                "it is not suitable for untrusted code"
            )
        self.trusted = trusted
        self.timeout = timeout
        base_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        if env:
            base_env.update(dict(env))
        self.env = base_env

    def run_python(self, code: str, timeout: float | None = None) -> SandboxResult:
        if not isinstance(code, str):
            raise TypeError("code must be a string")
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            completed = subprocess.run(  # nosec B603 - fixed interpreter and arguments
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                env=dict(self.env),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (
                exc.stdout.decode()
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode()
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return SandboxResult(
                stdout=stdout,
                stderr=stderr,
                exit_code=-1,
                timed_out=True,
                error=f"execution timed out after {effective_timeout} seconds",
            )
        except OSError as exc:
            return SandboxResult(
                stdout="",
                stderr=str(exc),
                exit_code=-1,
                error=str(exc),
            )
        return SandboxResult(
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.returncode,
        )

    def close(self) -> None:
        return None
