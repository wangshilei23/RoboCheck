"""Local read-only HTTP server for RoboCheck Workbench & Batch Queue API.

Uses Python standard library ThreadingHTTPServer (zero web-framework deps):
  - Serves static `web/` frontend
  - Exposes REST JSON endpoints for folder discovery, start/pause/resume queue,
    on-demand episode loading, human review persistence, and manifest export
  - Streams source videos with HTTP Range (206) + automatic read-only FFmpeg
    H.264/yuv420p browser transcoding into `.robocheck_cache/`
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, quote, urlparse

from robocheck import __version__
from robocheck.batch import BatchQueueManager
from robocheck.device_rig import DeviceRigStore
from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES
from robocheck.mock_gen import _find_ffmpeg
from robocheck.robot_sim import RobotLibrary, simulate_episode_robots


_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.IGNORECASE)


def _find_ffprobe() -> Optional[str]:
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe:
        cand = Path(ffmpeg_exe).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if cand.exists():
            return str(cand)
    return None


def _is_browser_compatible_mp4(video_path: Path) -> bool:
    """Inspect video codec with ffprobe; transcode unless verified browser-safe H.264 yuv420p."""
    if video_path.suffix.lower() != ".mp4":
        return False
    ffprobe = _find_ffprobe()
    if not ffprobe:
        return False
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,pix_fmt,profile",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).decode("utf-8", errors="replace").splitlines()
        lines = [ln.strip().lower() for ln in out if ln.strip()]
        if len(lines) < 2:
            return False
        codec, pix = lines[0], lines[1]
        prof = lines[2] if len(lines) >= 3 else "main"
        safe_profiles = ("baseline", "constrained baseline", "main", "high")
        return codec == "h264" and pix in ("yuv420p", "yuvj420p") and any(sp in prof for sp in safe_profiles)
    except Exception:
        return False


def _pick_native_folder_windows(initial_dir: Optional[str] = None) -> Optional[str]:
    """Open native Windows FolderBrowserDialog via clean STA PowerShell subprocess."""
    if os.name != "nt":
        return None
    init_escaped = (initial_dir or "").replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$f = New-Object System.Windows.Forms.Form; "
        "$f.TopMost = $true; $f.StartPosition = 'CenterScreen'; "
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
        "$d.Description = '选择要质检的数据目录（RoboCheck 原目录全程只读）'; "
        "$d.ShowNewFolderButton = $false; "
        + (f"if (Test-Path '{init_escaped}') {{ $d.SelectedPath = '{init_escaped}'; }} " if init_escaped else "")
        + "if ($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Write($d.SelectedPath) }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        chosen = (proc.stdout or "").strip()
        return chosen if chosen else None
    except Exception:
        return None


class VideoTranscodeCache:
    """Thread-safe read-only FFmpeg H.264 browser transcoding cache."""

    def __init__(self) -> None:
        self._locks_guard = threading.Lock()
        self._locks: Dict[str, threading.Lock] = {}

    def _get_lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            if key not in self._locks:
                self._locks[key] = threading.Lock()
            return self._locks[key]

    def resolve_playable(self, source_video: Path, cache_dir: Path) -> Path:
        source_video = Path(source_video)
        if not source_video.exists():
            raise FileNotFoundError(f"视频文件不存在: {source_video}")

        if _is_browser_compatible_mp4(source_video):
            return source_video

        ffmpeg_exe = _find_ffmpeg()
        if not ffmpeg_exe:
            if source_video.suffix.lower() in (".mp4", ".webm", ".m4v"):
                return source_video
            raise RuntimeError("该视频需要浏览器兼容转码，但系统未找到 ffmpeg")

        st = source_video.stat()
        key_src = f"{source_video.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
        cached_mp4 = Path(cache_dir) / f"{digest}.mp4"
        tmp_mp4 = Path(cache_dir) / f"{digest}.tmp.mp4"

        lock = self._get_lock(digest)
        with lock:
            if cached_mp4.exists() and cached_mp4.stat().st_size > 0:
                return cached_mp4
            cache_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel", "error",
                "-i", str(source_video),
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "23",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-an",
                str(tmp_mp4),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=300,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode != 0:
                if tmp_mp4.exists():
                    tmp_mp4.unlink(missing_ok=True)
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg 浏览器转码失败: {err or proc.returncode}")
            os.replace(tmp_mp4, cached_mp4)
            return cached_mp4


class RoboCheckServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared BatchQueueManager and static web dir."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        web_dir: Path,
        queue: BatchQueueManager,
        default_root: Optional[Path] = None,
    ) -> None:
        self.web_dir = Path(web_dir).resolve()
        self.queue = queue
        self.device_rig = DeviceRigStore(queue.cache_root)
        self.robot_lib = RobotLibrary(
            builtin_root=self.web_dir / "assets" / "robots",
            custom_root=queue.cache_root / "custom_robots",
        )
        self.default_root = Path(default_root).resolve() if default_root else None
        self.video_cache = VideoTranscodeCache()
        super().__init__(server_address, RoboCheckRequestHandler)


class RoboCheckRequestHandler(BaseHTTPRequestHandler):
    server: RoboCheckServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean and concise
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _validate_local_post(self) -> bool:
        """Guard local mutation endpoints against cross-site browser CSRF requests."""
        origin = (self.headers.get("Origin") or "").strip()
        if origin and not _LOCAL_ORIGIN_RE.match(origin):
            self._send_json(
                {"error": f"Forbidden cross-origin request: {origin}"},
                status=HTTPStatus.FORBIDDEN,
            )
            return False

        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            self._send_json(
                {"error": "Forbidden cross-site request"},
                status=HTTPStatus.FORBIDDEN,
            )
            return False

        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    {"error": f"Unsupported Content-Type: {ctype or '(missing)'}; expected application/json"},
                    status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                )
                return False
        return True

    def _serve_file_with_range(
        self,
        file_path: Path,
        content_type: Optional[str] = None,
        no_cache: bool = False,
    ) -> None:
        if not file_path.exists() or not file_path.is_file():
            self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
            return

        total = file_path.stat().st_size
        ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        range_hdr = self.headers.get("Range")

        start, end = 0, max(0, total - 1)
        status = HTTPStatus.OK
        if range_hdr:
            m = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr.strip())
            if m:
                start_str, end_str = m.group(1), m.group(2)
                if not start_str and not end_str:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                if not start_str and end_str:
                    # RFC 9110 suffix-byte-range-spec: bytes=-500 -> last 500 bytes
                    suffix = int(end_str)
                    if suffix <= 0 or total <= 0:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.end_headers()
                        return
                    start = max(0, total - suffix)
                    end = total - 1
                else:
                    start = int(start_str)
                    end = min(total - 1, int(end_str)) if end_str else (total - 1)

                if total <= 0 or start >= total or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        length = 0 if total == 0 else max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if no_cache:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.end_headers()

        chunk_size = 64 * 1024
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except BrokenPipeError:
                    break
                remaining -= len(chunk)

    def _serve_static(self, req_path: str) -> None:
        rel = req_path.lstrip("/") or "index.html"
        target = (self.server.web_dir / rel).resolve()
        try:
            target.relative_to(self.server.web_dir)
        except ValueError:
            self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.exists():
            self._send_json({"error": f"Not found: {rel}"}, status=HTTPStatus.NOT_FOUND)
            return

        ext = target.suffix.lower()
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".mp4": "video/mp4",
            ".svg": "image/svg+xml",
            ".stl": "model/stl",
            ".urdf": "application/xml; charset=utf-8",
        }.get(ext)
        self._serve_file_with_range(target, content_type=ctype, no_cache=(ext in (".html", ".js", ".css")))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "mode": "local",
                        "version": __version__,
                        "ffmpeg_available": bool(_find_ffmpeg()),
                        "default_root": str(self.server.default_root) if self.server.default_root else None,
                        "demos_dir": str(self.server.web_dir / "demos"),
                    }
                )
                return

            if path == "/api/batch/status":
                self._send_json(self.server.queue.get_status())
                return

            if path == "/api/batch/manifest":
                self._send_json(self.server.queue.export_manifest())
                return

            if path == "/api/batch/benchmark":
                self._send_json(self.server.queue.export_benchmark())
                return

            if path == "/api/device_rig":
                self._send_json(self.server.device_rig.to_public_payload())
                return

            if path == "/api/robots":
                self._send_json({"robots": self.server.robot_lib.list_robots()})
                return

            if path == "/api/robot/asset":
                rid = (qs.get("robot_id") or [""])[0]
                fname = (qs.get("file") or [""])[0]
                asset_path = self.server.robot_lib.resolve_custom_asset(rid, fname)
                if not asset_path:
                    self._send_json({"error": "Robot mesh asset not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                ext = asset_path.suffix.lower()
                ctype = {
                    ".stl": "model/stl",
                    ".obj": "text/plain; charset=utf-8",
                    ".glb": "model/gltf-binary",
                    ".gltf": "model/gltf+json",
                }.get(ext)
                self._serve_file_with_range(asset_path, content_type=ctype)
                return

            if path == "/api/device_rig/asset":
                name = (qs.get("name") or [""])[0]
                asset_path = self.server.device_rig.resolve_asset(name)
                ext = asset_path.suffix.lower()
                ctype = {
                    ".glb": "model/gltf-binary",
                    ".gltf": "model/gltf+json",
                    ".stl": "model/stl",
                    ".obj": "text/plain; charset=utf-8",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                }.get(ext)
                self._serve_file_with_range(asset_path, content_type=ctype)
                return

            if path == "/api/episode":
                ep_id = (qs.get("id") or [""])[0]
                if not ep_id:
                    self._send_json({"error": "Missing id parameter"}, status=HTTPStatus.BAD_REQUEST)
                    return
                req_src = (qs.get("source") or [""])[0].strip().lower()
                if req_src not in ("raw", "merged"):
                    req_src = self.server.device_rig.get_config().get("pose_source", "raw")
                payload = self.server.queue.load_episode_payload(ep_id, pose_source=req_src)
                item = self.server.queue.get_item(ep_id)
                payload["video_url"] = f"/api/video?id={quote(ep_id)}&arm=primary" if (item and item.video_path) else None
                payload["secondary_video_url"] = (
                    f"/api/video?id={quote(ep_id)}&arm=secondary"
                    if (item and item.secondary_video_path)
                    else None
                )
                self._send_json(payload)
                return

            if path == "/api/video":
                ep_id = (qs.get("id") or [""])[0]
                arm = (qs.get("arm") or ["primary"])[0]
                item = self.server.queue.get_item(ep_id) if ep_id else None
                target_vid = None
                if item:
                    target_vid = item.secondary_video_path if arm == "secondary" else item.video_path
                if not target_vid:
                    self._send_json({"error": "该会话对应手臂未配对视频文件"}, status=HTTPStatus.NOT_FOUND)
                    return
                playable = self.server.video_cache.resolve_playable(
                    Path(target_vid),
                    self.server.queue.video_cache_dir(),
                )
                self._serve_file_with_range(playable, content_type="video/mp4")
                return

            self._serve_static(path)
        except KeyError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if not self._validate_local_post():
            return

        try:
            body = self._read_json_body()

            if path == "/api/device_rig/config":
                self._send_json(self.server.device_rig.update_config(body))
                return

            if path == "/api/device_rig/upload_model":
                fn = str(body.get("filename") or "")
                b64 = str(body.get("data_b64") or "")
                self._send_json(self.server.device_rig.save_custom_model(fn, b64))
                return

            if path == "/api/device_rig/upload_ref":
                slot = int(body.get("slot", 0))
                fn = str(body.get("filename") or "")
                b64 = str(body.get("data_b64") or "")
                self._send_json(self.server.device_rig.save_ref_image(slot, fn, b64))
                return

            if path == "/api/device_rig/reset":
                keep_refs = bool(body.get("keep_refs", True))
                self._send_json(self.server.device_rig.reset_to_default(keep_refs=keep_refs))
                return

            if path == "/api/pick_folder":
                init_dir = str(body.get("initial_dir") or "").strip() or None
                chosen = _pick_native_folder_windows(init_dir)
                self._send_json({"path": chosen, "cancelled": chosen is None})
                return

            if path == "/api/batch/scan":
                raw_dir = str(body.get("root_dir") or "").strip()
                if not raw_dir:
                    self._send_json({"error": "请提供数据目录路径 root_dir"}, status=HTTPStatus.BAD_REQUEST)
                    return
                max_ep = int(body.get("max_episodes") or DEFAULT_MAX_EPISODES)
                max_ep = max(1, min(1000, max_ep))
                prof_raw = body.get("profile_path")
                prof_path = Path(prof_raw) if prof_raw else None
                status = self.server.queue.scan_folder(Path(raw_dir), max_episodes=max_ep, profile_path=prof_path)
                self._send_json(status)
                return

            if path == "/api/batch/start":
                recheck_err = bool(body.get("recheck_errors", False))
                self._send_json(self.server.queue.start(recheck_errors=recheck_err))
                return

            if path == "/api/batch/pause":
                self._send_json(self.server.queue.pause(wait=True))
                return

            if path == "/api/batch/reset":
                clear_rev = bool(body.get("clear_reviews", False))
                self._send_json(self.server.queue.reset_pending(clear_reviews=clear_rev))
                return

            if path == "/api/batch/inspect_one":
                ep_id = str(body.get("episode_id") or "")
                rec = self.server.queue.inspect_one(ep_id)
                self._send_json({"item": rec, "status": self.server.queue.get_status()})
                return

            if path == "/api/batch/review":
                ep_id = str(body.get("episode_id") or "")
                rev = str(body.get("review_status") or "unreviewed")
                note = str(body.get("note") or "")
                rec = self.server.queue.set_review(ep_id, rev, note=note)
                self._send_json({"item": rec, "status": self.server.queue.get_status()})
                return

            if path == "/api/robot/simulate":
                robot_id = str(body.get("robot_id") or "agilex_piper")
                model = self.server.robot_lib.get_robot(robot_id)
                if not model:
                    self._send_json({"error": f"Unknown robot_id: {robot_id}"}, status=HTTPStatus.NOT_FOUND)
                    return
                frames = body.get("frames") or []
                if not isinstance(frames, list) or len(frames) < 2:
                    self._send_json({"error": "需要至少 2 帧位姿数据"}, status=HTTPStatus.BAD_REQUEST)
                    return
                res = simulate_episode_robots(
                    model=model,
                    frames=frames,
                    secondary_frames=body.get("secondary_frames") or None,
                    world_up=str(body.get("world_up") or "z_up"),
                    left_base_pos=body.get("left_base_pos"),
                    left_base_yaw_deg=body.get("left_base_yaw_deg"),
                    right_base_pos=body.get("right_base_pos"),
                    right_base_yaw_deg=body.get("right_base_yaw_deg"),
                    dual_spacing_m=body.get("dual_spacing_m"),
                )
                self._send_json(res)
                return

            if path == "/api/robot/import_urdf":
                urdf_xml = str(body.get("urdf_xml") or "")
                if not urdf_xml.strip():
                    self._send_json({"error": "请提供 URDF XML 文件内容"}, status=HTTPStatus.BAD_REQUEST)
                    return
                entry = self.server.robot_lib.import_custom_urdf(
                    urdf_filename=str(body.get("urdf_filename") or "custom_arm.urdf"),
                    urdf_xml=urdf_xml,
                    display_name=body.get("display_name"),
                    mesh_files=body.get("mesh_files") or None,
                )
                self._send_json({"robot": entry, "robots": self.server.robot_lib.list_robots()})
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, status=HTTPStatus.NOT_FOUND)
        except (FileNotFoundError, KeyError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8790,
    root_dir: Optional[Path] = None,
    max_episodes: int = DEFAULT_MAX_EPISODES,
    cache_root: Optional[Path] = None,
    web_dir: Optional[Path] = None,
) -> RoboCheckServer:
    resolved_web = Path(web_dir) if web_dir else (Path(__file__).resolve().parent.parent / "web")
    resolved_cache = Path(cache_root) if cache_root else (Path(__file__).resolve().parent.parent / ".robocheck_cache")
    queue = BatchQueueManager(cache_root=resolved_cache)

    if root_dir is not None:
        queue.scan_folder(Path(root_dir), max_episodes=max_episodes)

    return RoboCheckServer((host, port), web_dir=resolved_web, queue=queue, default_root=root_dir)
