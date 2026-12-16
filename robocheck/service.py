"""Cross-platform background daemon & logon autostart manager for RoboCheck.

Zero hardcoded paths: automatically discovers the active Python interpreter
(preferring windowless `pythonw.exe` on Windows), repository working directory,
and isolated `.robocheck_cache/service.json` PID tracking — even across OS reboots.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.request import urlopen

from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES


REPO_ROOT = Path(__file__).resolve().parent.parent


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_service_cache_root() -> Path:
    return REPO_ROOT / ".robocheck_cache"


def _service_state_path(cache_root: Path) -> Path:
    return Path(cache_root).resolve() / "service.json"


def _service_log_path(cache_root: Path) -> Path:
    return Path(cache_root).resolve() / "service.log"


def _resolve_background_python(prefer_windowless: bool = True) -> Path:
    exe = Path(sys.executable).resolve()
    if os.name == "nt" and prefer_windowless and exe.name.lower() == "python.exe":
        pyw = exe.with_name("pythonw.exe")
        if pyw.exists():
            return pyw
    return exe


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    # POSIX: reap exited direct children cleanly & treat Linux zombie ('Z') as not running
    try:
        reaped_pid, _ = os.waitpid(pid, os.WNOHANG)
        if reaped_pid == pid:
            return False
    except ChildProcessError:
        pass
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        try:
            text = proc_stat.read_text(encoding="ascii", errors="ignore")
            rparen = text.rfind(")")
            if rparen != -1 and text[rparen + 2:rparen + 3] == "Z":
                return False
        except OSError:
            pass
    return True


def _terminate_pid(pid: int, timeout_s: float = 4.0) -> bool:
    if not _is_pid_running(pid):
        return True
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            creationflags=creationflags,
            timeout=10,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return True

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _is_pid_running(pid):
            return True
        time.sleep(0.08)

    if os.name != "nt" and _is_pid_running(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        time.sleep(0.1)
    return not _is_pid_running(pid)


def _check_health(host: str, port: int, timeout_s: float = 0.8) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    try:
        with urlopen(f"http://{probe_host}:{port}/api/health", timeout=timeout_s) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("ok"))
    except Exception:
        return False


def _read_state(cache_root: Path) -> Optional[Dict[str, Any]]:
    path = _service_state_path(cache_root)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_state(cache_root: Path, data: Dict[str, Any]) -> None:
    path = _service_state_path(cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _autostart_entry_path(startup_dir: Optional[Path] = None) -> Path:
    if os.name == "nt":
        base = Path(startup_dir) if startup_dir else (
            Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
            / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        )
        return base / "RoboCheck_AutoStart.vbs"
    if sys.platform == "darwin":
        base = Path(startup_dir) if startup_dir else (Path.home() / "Library" / "LaunchAgents")
        return base / "io.robocheck.server.plist"
    base = Path(startup_dir) if startup_dir else (Path.home() / ".config" / "autostart")
    return base / "robocheck.desktop"


def install_autostart(
    host: str = "127.0.0.1",
    port: int = 8790,
    cache_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    limit: int = DEFAULT_MAX_EPISODES,
    startup_dir: Optional[Path] = None,
) -> Path:
    """Install per-user logon autostart (requires zero admin privileges)."""
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    py_exe = _resolve_background_python(prefer_windowless=True)
    entry = _autostart_entry_path(startup_dir)
    entry.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "-m", "robocheck", "service", "start",
        "--host", str(host),
        "--port", str(int(port)),
        "--limit", str(int(limit)),
        "--cache-dir", str(croot),
    ]
    if data_dir is not None:
        args.extend(["--dir", str(Path(data_dir).resolve())])

    if os.name == "nt":
        def _vbs_q(s: str) -> str:
            return '""' + s.replace('"', '""') + '""'

        cmd_str = " ".join([_vbs_q(str(py_exe))] + [_vbs_q(a) for a in args])
        cwd_esc = str(REPO_ROOT).replace('"', '""')
        vbs = (
            "' RoboCheck Per-User Background AutoStart (Windowless)\n"
            'Set sh = CreateObject("WScript.Shell")\n'
            f'sh.CurrentDirectory = "{cwd_esc}"\n'
            f'sh.Run "{cmd_str}", 0, False\n'
        )
        # Windows WSH handles UTF-16LE BOM cleanly even for non-ASCII paths (e.g. Chinese folder names)
        entry.write_bytes(vbs.encode("utf-16"))
    elif sys.platform == "darwin":
        items = "\n".join(f"    <string>{v}</string>" for v in [str(py_exe)] + args)
        plist = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
            '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0"><dict>\n'
            "  <key>Label</key><string>io.robocheck.server</string>\n"
            f"  <key>WorkingDirectory</key><string>{REPO_ROOT}</string>\n"
            f"  <key>ProgramArguments</key><array>\n{items}\n  </array>\n"
            "  <key>RunAtLoad</key><true/>\n"
            "</dict></plist>\n"
        )
        entry.write_text(plist, encoding="utf-8")
    else:
        import shlex
        exec_cmd = " ".join(shlex.quote(v) for v in [str(py_exe)] + args)
        desktop = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=RoboCheck\n"
            "Comment=RoboCheck Local Read-Only 3D Trajectory QA Workbench\n"
            f"Path={REPO_ROOT}\n"
            f"Exec={exec_cmd}\n"
            "X-GNOME-Autostart-enabled=true\n"
            "Terminal=false\n"
        )
        entry.write_text(desktop, encoding="utf-8")

    return entry


def remove_autostart(startup_dir: Optional[Path] = None) -> bool:
    entry = _autostart_entry_path(startup_dir)
    if entry.exists():
        entry.unlink(missing_ok=True)
        return True
    return False


def get_service_status(
    cache_root: Optional[Path] = None,
    startup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    st = _read_state(croot)
    autostart_path = _autostart_entry_path(startup_dir)
    autostart_enabled = autostart_path.exists()

    pid = int(st["pid"]) if (st and st.get("pid")) else None
    host = str(st.get("host", "127.0.0.1")) if st else "127.0.0.1"
    port = int(st.get("port", 8790)) if st else 8790
    pid_alive = _is_pid_running(pid) if pid is not None else False
    healthy = _check_health(host, port) if pid_alive else False

    return {
        "running": bool(pid_alive and healthy),
        "pid_alive": pid_alive,
        "healthy": healthy,
        "pid": pid if pid_alive else None,
        "host": host,
        "port": port,
        "url": f"http://{host}:{port}",
        "started_at": st.get("started_at") if (st and pid_alive) else None,
        "autostart_enabled": autostart_enabled,
        "autostart_path": str(autostart_path),
        "log_file": str(_service_log_path(croot)),
        "cache_root": str(croot),
    }


def start_service(
    host: str = "127.0.0.1",
    port: int = 8790,
    data_dir: Optional[Path] = None,
    limit: int = DEFAULT_MAX_EPISODES,
    cache_root: Optional[Path] = None,
    autostart: bool = False,
    open_browser: bool = False,
    startup_dir: Optional[Path] = None,
    wait_timeout_s: float = 8.0,
) -> Dict[str, Any]:
    """Start RoboCheck detached in the background (idempotent if already healthy)."""
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    croot.mkdir(parents=True, exist_ok=True)

    autostart_path: Optional[Path] = None
    if autostart:
        autostart_path = install_autostart(
            host=host,
            port=port,
            cache_root=croot,
            data_dir=data_dir,
            limit=limit,
            startup_dir=startup_dir,
        )

    cur = get_service_status(cache_root=croot, startup_dir=startup_dir)
    if cur["running"] and cur["port"] == int(port):
        if open_browser:
            webbrowser.open(cur["url"])
        cur["already_running"] = True
        return cur

    # If a stale process from a different port or broken state exists, clean up old state
    if cur["pid_alive"] and cur["pid"] is not None:
        _terminate_pid(cur["pid"])

    py_exe = _resolve_background_python(prefer_windowless=True)
    cmd = [
        str(py_exe), "-m", "robocheck", "serve",
        "--host", str(host),
        "--port", str(int(port)),
        "--limit", str(int(limit)),
        "--cache-dir", str(croot),
    ]
    if data_dir is not None:
        cmd.append(str(Path(data_dir).resolve()))

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    if repo_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str

    log_path = _service_log_path(croot)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("a", encoding="utf-8", errors="replace")
    try:
        log_fp.write(f"\n=== [{_now_iso()}] Starting RoboCheck on http://{host}:{port} ===\n")
        log_fp.flush()

        popen_kwargs: Dict[str, Any] = {
            "cwd": str(REPO_ROOT),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": log_fp,
            "stderr": subprocess.STDOUT,
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **popen_kwargs)
    finally:
        log_fp.close()

    deadline = time.monotonic() + wait_timeout_s
    healthy = False
    while time.monotonic() < deadline:
        if _check_health(host, port, timeout_s=0.4):
            healthy = True
            break
        if not _is_pid_running(proc.pid):
            break
        time.sleep(0.15)

    if not healthy:
        _terminate_pid(proc.pid)
        raise RuntimeError(
            f"RoboCheck 后台启动超时或端口 {port} 被占用，请检查日志: {log_path}"
        )

    _write_state(
        croot,
        {
            "pid": int(proc.pid),
            "host": host,
            "port": int(port),
            "python": str(py_exe),
            "cwd": str(REPO_ROOT),
            "started_at": _now_iso(),
            "autostart_path": str(autostart_path) if autostart_path else None,
        },
    )

    if open_browser:
        webbrowser.open(f"http://{host}:{port}")

    status = get_service_status(cache_root=croot, startup_dir=startup_dir)
    status["already_running"] = False
    return status


def stop_service(
    cache_root: Optional[Path] = None,
    keep_autostart: bool = False,
    startup_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stop detached RoboCheck background daemon and (by default) remove logon autostart."""
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    st = _read_state(croot)
    pid = int(st["pid"]) if (st and st.get("pid")) else None
    was_running = _is_pid_running(pid) if pid is not None else False
    stopped = False
    if was_running and pid is not None:
        stopped = _terminate_pid(pid)

    state_file = _service_state_path(croot)
    if state_file.exists():
        state_file.unlink(missing_ok=True)

    autostart_removed = False
    if not keep_autostart:
        autostart_removed = remove_autostart(startup_dir=startup_dir)

    return {
        "was_running": was_running,
        "stopped": stopped,
        "pid": pid if was_running else None,
        "autostart_removed": autostart_removed,
        "autostart_enabled": _autostart_entry_path(startup_dir).exists(),
    }
