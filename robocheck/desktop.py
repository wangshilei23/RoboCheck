"""Lightweight native desktop App launcher & shortcut manager for RoboCheck.

Launches RoboCheck inside a chromeless standalone desktop window (`--app` mode
backed by the OS-installed Edge/Chrome/Brave runtime with an isolated profile),
automatically starting or reusing the local windowless Python backend service.

Zero third-party dependencies — keeps startup instant and footprint at ~0 MB.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES
from robocheck.service import (
    REPO_ROOT,
    _check_health,
    _resolve_background_python,
    default_service_cache_root,
    start_service,
    stop_service,
)


APP_ICON_ICO = REPO_ROOT / "web" / "assets" / "robocheck.ico"
APP_ICON_PNG = REPO_ROOT / "web" / "assets" / "icon-192.png"


def _candidate_browsers(preferred: str = "auto") -> List[Tuple[str, List[Path], List[str]]]:
    """Return ordered list of (name, absolute_paths, PATH_executables)."""
    pref = (preferred or "auto").strip().lower()

    if os.name == "nt":
        pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        pf86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        local = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        entries = [
            (
                "edge",
                [
                    pf86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    pf / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                    local / "Microsoft" / "Edge" / "Application" / "msedge.exe",
                ],
                ["msedge.exe", "msedge"],
            ),
            (
                "chrome",
                [
                    pf / "Google" / "Chrome" / "Application" / "chrome.exe",
                    pf86 / "Google" / "Chrome" / "Application" / "chrome.exe",
                    local / "Google" / "Chrome" / "Application" / "chrome.exe",
                ],
                ["chrome.exe", "chrome"],
            ),
            (
                "brave",
                [
                    pf / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                    local / "BraveSoftware" / "Brave-Browser" / "Application" / "brave.exe",
                ],
                ["brave.exe", "brave"],
            ),
        ]
    elif sys.platform == "darwin":
        entries = [
            ("chrome", [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")], ["google-chrome"]),
            ("edge", [Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")], ["microsoft-edge"]),
            ("brave", [Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")], ["brave-browser"]),
        ]
    else:
        entries = [
            ("chrome", [], ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]),
            ("edge", [], ["microsoft-edge", "microsoft-edge-stable"]),
            ("brave", [], ["brave-browser"]),
        ]

    if pref in ("edge", "chrome", "brave"):
        entries.sort(key=lambda item: 0 if item[0] == pref else 1)
    return entries


def find_app_browser(preferred: str = "auto") -> Optional[Tuple[str, Path]]:
    """Locate an installed Chromium-family browser supporting `--app` mode."""
    for name, fixed_paths, cmds in _candidate_browsers(preferred):
        for p in fixed_paths:
            if p.is_file():
                return name, p
        for cmd in cmds:
            found = shutil.which(cmd)
            if found:
                return name, Path(found)
    return None


def build_app_launch_cmd(
    url: str,
    browser_path: Path,
    profile_dir: Path,
    width: int = 1480,
    height: int = 920,
) -> List[str]:
    """Construct standalone chromeless `--app` command line."""
    w = max(960, int(width))
    h = max(640, int(height))
    return [
        str(browser_path),
        f"--app={url}",
        f"--user-data-dir={Path(profile_dir).resolve()}",
        f"--window-size={w},{h}",
        "--new-window",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-extensions",
        "--disable-default-apps",
        "--disable-features=TranslateUI",
        "--metrics-recording-only",
        "--no-pings",
    ]


def resolve_desktop_dir(desktop_dir: Optional[Path] = None) -> Path:
    """Resolve the active user's real Desktop directory (handles custom paths like E:\\Desktop)."""
    if desktop_dir is not None:
        return Path(desktop_dir).resolve()

    if os.name == "nt":
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[Console]::Write((New-Object -ComObject WScript.Shell).SpecialFolders('Desktop'))",
                ],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            out = (proc.stdout or "").strip()
            if out and Path(out).is_dir():
                return Path(out).resolve()
        except Exception:
            pass

    fallback = Path.home() / "Desktop"
    return fallback.resolve()


def _shortcut_path(desktop_dir: Optional[Path] = None) -> Path:
    base = resolve_desktop_dir(desktop_dir)
    if os.name == "nt":
        return base / "RoboCheck.lnk"
    if sys.platform == "darwin":
        return base / "RoboCheck.command"
    return base / "RoboCheck.desktop"


def install_desktop_shortcut(
    desktop_dir: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 8790,
    cache_root: Optional[Path] = None,
    browser: str = "auto",
    stop_on_close: bool = False,
) -> Path:
    """Create a one-click Desktop shortcut launching RoboCheck in standalone App mode (no console flash)."""
    target_path = _shortcut_path(desktop_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    py_exe = _resolve_background_python(prefer_windowless=True)

    app_args = [
        "-m", "robocheck", "app",
        "--host", str(host),
        "--port", str(int(port)),
        "--cache-dir", str(croot),
        "--browser", str(browser or "auto"),
    ]
    if stop_on_close:
        app_args.append("--stop-on-close")

    if os.name == "nt":
        def _vbs_esc(s: str) -> str:
            return s.replace('"', '""')

        arg_str = " ".join(f'"{a}"' if " " in a else a for a in app_args)
        icon_loc = str(APP_ICON_ICO) if APP_ICON_ICO.exists() else f"{py_exe},0"
        vbs = (
            'Set sh = CreateObject("WScript.Shell")\n'
            f'Set sc = sh.CreateShortcut("{_vbs_esc(str(target_path))}")\n'
            f'sc.TargetPath = "{_vbs_esc(str(py_exe))}"\n'
            f'sc.Arguments = "{_vbs_esc(arg_str)}"\n'
            f'sc.WorkingDirectory = "{_vbs_esc(str(REPO_ROOT))}"\n'
            f'sc.IconLocation = "{_vbs_esc(icon_loc)}"\n'
            'sc.Description = "RoboCheck 3D 具身轨迹质检桌面工作台"\n'
            'sc.WindowStyle = 1\n'
            'sc.Save\n'
        )
        # Write UTF-16LE BOM VBS so non-ASCII paths (e.g. Chinese Python/Desktop folders) never corrupt
        with tempfile.NamedTemporaryFile(suffix=".vbs", delete=False) as tf:
            tmp_vbs = Path(tf.name)
            tf.write(vbs.encode("utf-16"))
        try:
            res = subprocess.run(
                ["wscript.exe", "//B", "//Nologo", str(tmp_vbs)],
                capture_output=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode != 0 or not target_path.exists():
                raise RuntimeError(f"创建 Windows 桌面快捷方式失败 (code={res.returncode})")
        finally:
            tmp_vbs.unlink(missing_ok=True)
    elif sys.platform == "darwin":
        import shlex
        cmd_line = " ".join(shlex.quote(x) for x in [str(py_exe)] + app_args)
        script = f"#!/bin/bash\ncd {shlex.quote(str(REPO_ROOT))}\nexec {cmd_line}\n"
        target_path.write_text(script, encoding="utf-8")
        target_path.chmod(0o755)
    else:
        import shlex
        cmd_line = " ".join(shlex.quote(x) for x in [str(py_exe)] + app_args)
        icon_line = f"Icon={APP_ICON_PNG}\n" if APP_ICON_PNG.exists() else ""
        desktop_entry = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=RoboCheck\n"
            "Comment=RoboCheck Local Read-Only 3D Trajectory QA Workbench\n"
            f"Path={REPO_ROOT}\n"
            f"Exec={cmd_line}\n"
            f"{icon_line}"
            "Terminal=false\n"
        )
        target_path.write_text(desktop_entry, encoding="utf-8")
        target_path.chmod(0o755)

    return target_path


def remove_desktop_shortcut(desktop_dir: Optional[Path] = None) -> bool:
    """Remove the RoboCheck desktop shortcut if present."""
    p = _shortcut_path(desktop_dir)
    if p.exists():
        p.unlink(missing_ok=True)
        return True
    return False


def launch_desktop_app(
    host: str = "127.0.0.1",
    port: int = 8790,
    data_dir: Optional[Path] = None,
    limit: int = DEFAULT_MAX_EPISODES,
    cache_root: Optional[Path] = None,
    width: int = 1480,
    height: int = 920,
    browser: str = "auto",
    stop_on_close: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Ensure local backend is running and open RoboCheck in a standalone desktop window."""
    croot = Path(cache_root).resolve() if cache_root else default_service_cache_root()
    croot.mkdir(parents=True, exist_ok=True)
    profile_dir = croot / "app_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)

    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{probe_host}:{int(port)}"
    found = find_app_browser(browser)

    if dry_run:
        cmd = build_app_launch_cmd(url, found[1], profile_dir, width=width, height=height) if found else []
        return {
            "url": url,
            "mode": "app_window" if found else "default_browser",
            "browser": found[0] if found else "default",
            "browser_path": str(found[1]) if found else None,
            "profile_dir": str(profile_dir),
            "cmd": cmd,
            "dry_run": True,
        }

    if _check_health(host, port, timeout_s=0.6):
        svc: Dict[str, Any] = {"url": url, "pid": None, "already_running": True}
    else:
        svc = start_service(
            host=host,
            port=port,
            data_dir=data_dir,
            limit=limit,
            cache_root=croot,
            autostart=False,
            open_browser=False,
        )
    url = svc["url"]
    started_by_app = not bool(svc.get("already_running"))

    if found is None:
        webbrowser.open(url)
        return {
            "url": url,
            "mode": "default_browser",
            "browser": "default",
            "browser_path": None,
            "service_pid": svc.get("pid"),
            "already_running": bool(svc.get("already_running")),
        }

    browser_name, browser_path = found
    cmd = build_app_launch_cmd(url, browser_path, profile_dir, width=width, height=height)
    popen_kwargs: Dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt" and not stop_on_close:
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    elif os.name != "nt" and not stop_on_close:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)

    stopped_after = False
    if stop_on_close:
        try:
            proc.wait()
        except KeyboardInterrupt:
            pass
        if started_by_app:
            stop_service(cache_root=croot, keep_autostart=True)
            stopped_after = True

    return {
        "url": url,
        "mode": "app_window",
        "browser": browser_name,
        "browser_path": str(browser_path),
        "window_pid": proc.pid,
        "service_pid": svc.get("pid"),
        "already_running": bool(svc.get("already_running")),
        "stopped_on_close": stopped_after,
    }
