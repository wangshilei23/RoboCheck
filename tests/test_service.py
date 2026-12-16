"""Cross-platform tests for detached background daemon & logon autostart manager."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import unittest
from pathlib import Path
from urllib.request import urlopen

from robocheck.service import get_service_status, start_service, stop_service


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestBackgroundService(unittest.TestCase):
    def test_start_idempotent_autostart_and_stop_lifecycle(self):
        port = _pick_free_port()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_dir = tmp_dir / "cache"
            startup_dir = tmp_dir / "startup"
            try:
                # 1. Start detached daemon + install autostart in isolated temp startup dir
                st = start_service(
                    host="127.0.0.1",
                    port=port,
                    cache_root=cache_dir,
                    autostart=True,
                    startup_dir=startup_dir,
                    wait_timeout_s=10.0,
                )
                self.assertTrue(st["running"])
                self.assertFalse(st["already_running"])
                self.assertIsNotNone(st["pid"])
                self.assertTrue(st["autostart_enabled"])

                autostart_file = Path(st["autostart_path"])
                self.assertTrue(autostart_file.exists())
                raw_text = (
                    autostart_file.read_bytes().decode("utf-16")
                    if os.name == "nt"
                    else autostart_file.read_text(encoding="utf-8")
                )
                self.assertIn("robocheck", raw_text)
                self.assertIn(str(port), raw_text)

                # 2. Verify live HTTP /api/health responds 200 OK
                with urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3.0) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(payload["ok"])

                # 3. Calling start again must be idempotent (keeps exact same PID)
                st2 = start_service(
                    host="127.0.0.1",
                    port=port,
                    cache_root=cache_dir,
                    autostart=True,
                    startup_dir=startup_dir,
                )
                self.assertTrue(st2["running"])
                self.assertTrue(st2["already_running"])
                self.assertEqual(st2["pid"], st["pid"])

                # 4. Stop service cleanly & remove autostart entry
                res = stop_service(cache_root=cache_dir, startup_dir=startup_dir)
                self.assertTrue(res["was_running"])
                self.assertTrue(res["stopped"])
                self.assertTrue(res["autostart_removed"])
                self.assertFalse(res["autostart_enabled"])
                self.assertFalse(autostart_file.exists())

                after = get_service_status(cache_root=cache_dir, startup_dir=startup_dir)
                self.assertFalse(after["running"])
                self.assertFalse(after["autostart_enabled"])
            finally:
                stop_service(cache_root=cache_dir, startup_dir=startup_dir)

    def test_stop_when_not_running_is_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res = stop_service(cache_root=tmp_dir / "cache", startup_dir=tmp_dir / "startup")
            self.assertFalse(res["was_running"])
            self.assertFalse(res["stopped"])
            self.assertFalse(res["autostart_enabled"])


if __name__ == "__main__":
    unittest.main()
