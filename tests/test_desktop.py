"""Tests for RoboCheck lightweight desktop App shell (`robocheck app`) & shortcut installer."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from robocheck.cli import main as cli_main
from robocheck.desktop import (
    APP_ICON_ICO,
    APP_ICON_PNG,
    build_app_launch_cmd,
    install_desktop_shortcut,
    launch_desktop_app,
    remove_desktop_shortcut,
)


class TestDesktopAppShell(unittest.TestCase):
    def test_brand_icons_and_manifest_exist(self) -> None:
        self.assertTrue(APP_ICON_ICO.is_file())
        self.assertGreater(APP_ICON_ICO.stat().st_size, 500)
        self.assertTrue(APP_ICON_PNG.is_file())
        manifest = APP_ICON_ICO.parent.parent / "manifest.json"
        self.assertTrue(manifest.is_file())
        self.assertIn('"standalone"', manifest.read_text(encoding="utf-8"))

    def test_build_app_launch_cmd_flags(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            prof = Path(td) / "app_profile"
            cmd = build_app_launch_cmd(
                url="http://127.0.0.1:8790",
                browser_path=Path("msedge.exe"),
                profile_dir=prof,
                width=1440,
                height=900,
            )
            self.assertEqual(cmd[0], "msedge.exe")
            self.assertIn("--app=http://127.0.0.1:8790", cmd)
            self.assertTrue(any(a.startswith("--user-data-dir=") for a in cmd))
            self.assertIn("--window-size=1440,900", cmd)
            self.assertIn("--new-window", cmd)
            self.assertIn("--disable-extensions", cmd)
            self.assertIn("--disable-background-networking", cmd)

    def test_launch_desktop_app_dry_run_creates_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = launch_desktop_app(
                host="127.0.0.1",
                port=18790,
                cache_root=Path(td),
                dry_run=True,
            )
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["url"], "http://127.0.0.1:18790")
            self.assertTrue((Path(td) / "app_profile").is_dir())
            self.assertIn(res["mode"], ("app_window", "default_browser"))

    def test_install_and_remove_desktop_shortcut_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            desk = Path(td) / "Desktop"
            cache = Path(td) / "cache"
            sc = install_desktop_shortcut(
                desktop_dir=desk,
                host="127.0.0.1",
                port=8790,
                cache_root=cache,
            )
            self.assertTrue(sc.is_file())
            if os.name == "nt":
                self.assertEqual(sc.name, "RoboCheck.lnk")
                self.assertGreater(sc.stat().st_size, 100)
            else:
                self.assertIn("robocheck", sc.read_text(encoding="utf-8"))

            self.assertTrue(remove_desktop_shortcut(desktop_dir=desk))
            self.assertFalse(sc.exists())
            self.assertFalse(remove_desktop_shortcut(desktop_dir=desk))

    def test_cli_app_shortcut_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            desk = Path(td) / "Desktop"
            cache = Path(td) / "cache"
            rc1 = cli_main(["app", "--install-shortcut", "--desktop-dir", str(desk), "--cache-dir", str(cache)])
            self.assertEqual(rc1, 0)
            rc2 = cli_main(["app", "--remove-shortcut", "--desktop-dir", str(desk)])
            self.assertEqual(rc2, 0)
            rc3 = cli_main(["app", "--dry-run", "--cache-dir", str(cache)])
            self.assertEqual(rc3, 0)


if __name__ == "__main__":
    unittest.main()
