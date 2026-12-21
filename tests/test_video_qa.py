"""Tests for Pure-Video Level-1 Hard QA engine, mixed discovery, batch queue, and API."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import discover_directory
from robocheck.mock_gen import _find_ffmpeg
from robocheck.server import create_server
from robocheck.video_qa import VideoQAConfig, analyze_video_episode


def _gen_mp4(path: Path, lavfi: str, duration_s: float = 3.0, fps: int = 30) -> bool:
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "lavfi", "-i", lavfi,
        "-t", f"{duration_s:.2f}",
        "-r", str(fps),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        str(path),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return res.returncode == 0 and path.is_file() and path.stat().st_size > 200


class TestPureVideoLevel1QA(unittest.TestCase):
    def setUp(self) -> None:
        self.ffmpeg = _find_ffmpeg()

    def test_corrupt_video_flagged_unreadable_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.mp4"
            bad.write_bytes(b"not-a-valid-mp4-container" * 20)
            ep, rep = analyze_video_episode(bad, episode_id="corrupt")
            self.assertEqual(ep.device_mode, "video_only")
            if self.ffmpeg:
                self.assertEqual(rep.verdict, "FAIL")
                self.assertEqual(rep.health_score, 0)
                self.assertIn("video_unreadable", {e.rule for e in rep.events})
            else:
                self.assertGreaterEqual(len(rep.system_notices), 1)

    def test_clean_black_frozen_overexposed_short_videos(self) -> None:
        if not self.ffmpeg:
            self.skipTest("ffmpeg not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Clean dynamic textured video -> PASS
            clean_mp4 = root / "clean.mp4"
            self.assertTrue(_gen_mp4(clean_mp4, "testsrc2=size=640x360:rate=30", duration_s=3.0))
            ep_ok, rep_ok = analyze_video_episode(clean_mp4, episode_id="clean")
            self.assertEqual(ep_ok.device_mode, "video_only")
            self.assertEqual(rep_ok.verdict, "PASS", f"Unexpected events on clean clip: {[e.to_dict() for e in rep_ok.events]}")
            self.assertGreaterEqual(rep_ok.health_score, 90)
            self.assertEqual(rep_ok.summary_metrics["video_width"], 640)
            self.assertEqual(rep_ok.summary_metrics["video_height"], 360)
            self.assertGreater(len(rep_ok.series["motion_mad"]), 5)
            self.assertGreater(len(rep_ok.series["sharpness"]), 5)

            # 2. Black video -> FAIL with video_black_frame
            blk_mp4 = root / "black.mp4"
            self.assertTrue(_gen_mp4(blk_mp4, "color=c=black:s=640x360:r=30", duration_s=2.5))
            _, rep_blk = analyze_video_episode(blk_mp4, episode_id="black")
            self.assertEqual(rep_blk.verdict, "FAIL")
            self.assertIn("video_black_frame", {e.rule for e in rep_blk.events})

            # 3. Frozen textured frame (loop same static frame 3s) -> FAIL with video_frozen
            frz_mp4 = root / "frozen.mp4"
            self.assertTrue(_gen_mp4(frz_mp4, "smptebars=size=640x360:rate=30", duration_s=3.0))
            _, rep_frz = analyze_video_episode(frz_mp4, episode_id="frozen")
            self.assertEqual(rep_frz.verdict, "FAIL")
            self.assertIn("video_frozen", {e.rule for e in rep_frz.events})

            # 4. Overexposed whiteout video -> video_overexposed
            white_mp4 = root / "white.mp4"
            self.assertTrue(_gen_mp4(white_mp4, "color=c=white:s=640x360:r=30", duration_s=2.5))
            _, rep_w = analyze_video_episode(white_mp4, episode_id="white")
            self.assertIn("video_overexposed", {e.rule for e in rep_w.events})

            # 5. Too short video (0.4s) -> FAIL with video_too_short
            short_mp4 = root / "short.mp4"
            self.assertTrue(_gen_mp4(short_mp4, "testsrc2=size=640x360:rate=30", duration_s=0.4))
            _, rep_s = analyze_video_episode(short_mp4, episode_id="short", config=VideoQAConfig(min_duration_s=1.0))
            self.assertEqual(rep_s.verdict, "FAIL")
            self.assertIn("video_too_short", {e.rule for e in rep_s.events})

    def test_unified_mixed_discovery_batch_queue_and_api(self) -> None:
        if not self.ffmpeg:
            self.skipTest("ffmpeg not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "dataset"
            cache = root / "cache"

            # 1. Pose session WITH paired video (camera.mp4 MUST NOT be double-listed as standalone video_only!)
            pose_dir = data / "umi_ep_01"
            pose_dir.mkdir(parents=True)
            csv_lines = ["timestamp,pos_x,pos_y,pos_z,qx,qy,qz,qw,gripper_mm"]
            for i in range(45):
                t = i / 60.0
                csv_lines.append(f"{t:.6f},{0.35 + 0.05 * math.sin(i * 0.1):.6f},0.0,0.25,0,0,0,1,40.0")
            (pose_dir / "pose.csv").write_text("\n".join(csv_lines), encoding="utf-8")
            self.assertTrue(_gen_mp4(pose_dir / "camera.mp4", "testsrc2=size=320x240:rate=30", duration_s=2.0))

            # 2. Two standalone pure videos in a separate subfolder
            vid_dir = data / "raw_videos"
            self.assertTrue(_gen_mp4(vid_dir / "clip_clean.mp4", "testsrc2=size=640x360:rate=30", duration_s=2.5))
            self.assertTrue(_gen_mp4(vid_dir / "clip_black.mp4", "color=c=black:s=640x360:r=30", duration_s=2.5))

            disc = discover_directory(data)
            self.assertEqual(disc.total_found, 3)
            by_media = {"pose": [], "video_only": []}
            for it in disc.items:
                by_media[it.media_type].append(it)
            self.assertEqual(len(by_media["pose"]), 1)
            self.assertEqual(len(by_media["video_only"]), 2)

            # Inspect via BatchQueueManager & verify cached payload over HTTP API
            qm = BatchQueueManager(cache_root=cache)
            qm.scan_folder(data)
            for eid in list(qm.order):
                qm.inspect_one(eid)

            st = qm.get_status()
            by_id = {x["episode_id"]: x for x in st["items"]}
            clean_id = next(k for k in by_id if "clip_clean" in k)
            black_id = next(k for k in by_id if "clip_black" in k)
            self.assertEqual(by_id[clean_id]["media_type"], "video_only")
            self.assertEqual(by_id[clean_id]["verdict"], "PASS")
            self.assertEqual(by_id[black_id]["verdict"], "FAIL")
            self.assertIn("video_black_frame", by_id[black_id]["top_issues"])

            # Serve via HTTP server and verify /api/episode returns cached series & playable /api/video
            srv = create_server(host="127.0.0.1", port=0, root_dir=data, cache_root=cache)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urlopen(f"http://127.0.0.1:{port}/api/episode?id={clean_id}") as resp:
                    self.assertEqual(resp.status, 200)
                    ep_payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ep_payload["device_mode"], "video_only")
                    self.assertIn("server_report", ep_payload)
                    self.assertIn("motion_mad", ep_payload["server_report"]["series"])
                    self.assertTrue(ep_payload["video_url"].startswith("/api/video?id="))
                with urlopen(f"http://127.0.0.1:{port}{ep_payload['video_url']}") as vresp:
                    self.assertEqual(vresp.status, 200)
                    self.assertGreater(len(vresp.read()), 500)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
