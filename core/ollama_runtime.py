from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import urlparse
from uuid import uuid4


def _runtime_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    root = base / "DaniyalOllamaRuntime"
    (root / "leases").mkdir(parents=True, exist_ok=True)
    return root


def find_ollama_executable(preferred_path: str = "") -> str:
    candidates: list[Path] = []
    if preferred_path.strip():
        candidates.append(Path(preferred_path.strip()).expanduser())

    env_path = os.environ.get("OLLAMA_EXE", "").strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())

    roots = [Path(__file__).resolve().parent.parent, Path.cwd()]
    if getattr(sys, "frozen", False):
        roots.insert(0, Path(sys.executable).resolve().parent)
    for root in roots:
        for folder in (root, *list(root.parents)[:3]):
            candidates.extend((
                folder / "Ollama" / "ollama.exe",
                folder / "ollama" / "ollama.exe",
                folder / "ollama.exe",
            ))

    found = shutil.which("ollama")
    if found:
        candidates.append(Path(found))
    candidates.extend((
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Ollama" / "ollama.exe",
    ))

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return str(candidate.resolve())
    return ""


def is_managed_local_url(base_url: str) -> bool:
    try:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        port = parsed.port or 11434
        return parsed.scheme in ("http", "https") and host in ("127.0.0.1", "localhost", "::1") and port == 11434
    except ValueError:
        return False


def _api_is_available(base_url: str, timeout: float = 0.8) -> bool:
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/api/tags", method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError, TimeoutError, ValueError):
        return False


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if not handle:
                return False
            try:
                return kernel32.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


@contextmanager
def _runtime_lock(root: Path) -> Iterator[None]:
    lock_path = root / "runtime.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


class OllamaRuntimeManager:
    """Starts local Ollama on app launch and stops it after the last client exits.

    Apps sharing this class also share its lease directory and lock, so closing
    one client does not stop Ollama while another Daniyal app still uses it.
    Existing servers that were not started by this manager are never terminated.
    """

    def __init__(self, base_url: str, executable_path: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.executable_path = executable_path.strip()
        self.root = _runtime_root()
        self.lease_path = self.root / "leases" / f"{os.getpid()}-{uuid4().hex}.json"
        self.state_path = self.root / "server.json"
        self._lease_registered = False

    def _read_state(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_json(self, path: Path, data: dict) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def _cleanup_stale_leases(self) -> list[Path]:
        live: list[Path] = []
        leases_dir = self.root / "leases"
        for path in leases_dir.glob("*.json"):
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                pid = int(info.get("pid", 0))
            except (OSError, ValueError, json.JSONDecodeError):
                try:
                    if time.time() - path.stat().st_mtime > 60:
                        path.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            if _pid_is_alive(pid):
                live.append(path)
            else:
                path.unlink(missing_ok=True)
        return live

    def acquire(self) -> str:
        if not is_managed_local_url(self.base_url):
            return "external-url"

        with _runtime_lock(self.root):
            self._cleanup_stale_leases()
            self._write_json(self.lease_path, {"pid": os.getpid(), "created_at": time.time()})
            self._lease_registered = True

            if _api_is_available(self.base_url):
                state = self._read_state()
                if state.get("managed_by_app") and _pid_is_alive(int(state.get("pid", 0))):
                    return "already-managed"
                # An already-running Ollama not owned by Daniyal apps is left alone.
                return "already-running"

            state = self._read_state()
            server_pid = int(state.get("pid", 0) or 0)
            if state.get("managed_by_app") and _pid_is_alive(server_pid):
                return "starting"

            executable = find_ollama_executable(self.executable_path)
            if not executable:
                self.lease_path.unlink(missing_ok=True)
                self._lease_registered = False
                raise FileNotFoundError(
                    "Cannot find ollama.exe. Set its path in Models & Engine > Prompt Assistant."
                )

            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            startupinfo = None
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0

            process = subprocess.Popen(
                [executable, "serve"],
                cwd=str(Path(executable).resolve().parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
                startupinfo=startupinfo,
                close_fds=True,
            )
            self._write_json(self.state_path, {
                "managed_by_app": True,
                "pid": process.pid,
                "executable": executable,
                "base_url": self.base_url,
                "started_at": time.time(),
            })
            return "started"

    def is_available(self) -> bool:
        return _api_is_available(self.base_url)

    def release(self) -> str:
        if not self._lease_registered:
            return "no-lease"

        with _runtime_lock(self.root):
            self.lease_path.unlink(missing_ok=True)
            self._lease_registered = False
            live_leases = self._cleanup_stale_leases()
            if live_leases:
                return "other-clients-active"

            state = self._read_state()
            pid = int(state.get("pid", 0) or 0)
            if not state.get("managed_by_app") or not _pid_is_alive(pid):
                self.state_path.unlink(missing_ok=True)
                return "not-owned"

            if os.name == "nt":
                # Never terminate a process that no longer identifies as ollama.exe.
                try:
                    result = subprocess.run(
                        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                        capture_output=True, text=True, timeout=5,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    rows = list(csv.reader(result.stdout.splitlines()))
                    image_name = rows[0][0].strip().lower() if rows and rows[0] else ""
                    if image_name == "ollama.exe":
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True, text=True, timeout=10,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                except (OSError, subprocess.SubprocessError):
                    pass
            else:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

            self.state_path.unlink(missing_ok=True)
            return "stopped"
