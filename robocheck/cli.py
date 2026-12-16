"""RoboCheck CLI entry point (`serve`, `check`, `mock`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from robocheck import __version__
from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES
from robocheck.mock_gen import generate_all_demos
from robocheck.server import create_server


def _cmd_serve(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve() if args.dir else None
    srv = create_server(
        host=args.host,
        port=args.port,
        root_dir=root,
        max_episodes=args.limit,
        cache_root=Path(args.cache_dir) if args.cache_dir else None,
    )
    print(f"RoboCheck v{__version__} 本地只读工作台已启动: http://{args.host}:{args.port}")
    if root:
        st = srv.queue.get_status()
        print(
            f"已预扫描目录: {root}（加载 {st['counts']['total']} 条 / 上限 {st['max_episodes']}"
            + (f"，共发现 {st['total_found']} 条已按上限截断" if st["truncated"] else "")
            + "）"
        )
    print("原数据目录全程只读，按 Ctrl+C 安全退出。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在安全暂停后台队列并退出...")
        srv.queue.pause(wait=True)
    finally:
        srv.server_close()
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve()
    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path.cwd() / ".robocheck_cache")
    qm = BatchQueueManager(cache_root=cache_dir)
    if args.reset:
        qm.scan_folder(root, max_episodes=args.limit, profile_path=Path(args.profile) if args.profile else None)
        qm.reset_pending()
    else:
        qm.scan_folder(root, max_episodes=args.limit, profile_path=Path(args.profile) if args.profile else None)

    st = qm.get_status()
    print(f"[RoboCheck] 扫描目录: {root}")
    print(
        f"[RoboCheck] 加载 {st['counts']['total']} 条（上限 {st['max_episodes']}）"
        + (f"，发现总数 {st['total_found']} 已按安全上限截断" if st["truncated"] else "")
    )
    if st["counts"]["pending"] > 0:
        qm.start()
        try:
            while qm.is_running():
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("\n[RoboCheck] 收到中断信号，已安全暂停并保留已完成进度！")
            qm.pause(wait=True)

    final_st = qm.get_status()
    elapsed = time.perf_counter() - t0
    c = final_st["counts"]
    print(
        f"[RoboCheck] 完成 {c['checked']}/{c['total']}（未质检 {c['pending']}）| "
        f"PASS={c['pass']} WARN={c['warn']} FAIL={c['fail']} PARSE_ERR={c['parse_error']} | "
        f"耗时 {elapsed:.2f}s"
    )
    for item in final_st["items"]:
        if item["status"] == "DONE" and item["verdict"] != "PASS":
            issues = ", ".join(item.get("top_issues") or [])
            print(f"  - [{item['verdict']}] {item['episode_id']} (score={item['health_score']}) {issues}")
        elif item["status"] == "ERROR":
            print(f"  - [ERROR] {item['episode_id']}: {item['error_message']}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(qm.export_manifest(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[RoboCheck] 批量验收清单已导出: {out_path}")

    if args.strict and (c["fail"] > 0 or c["parse_error"] > 0):
        return 1
    return 0


def _cmd_mock(args: argparse.Namespace) -> int:
    entries = generate_all_demos(Path(args.out), with_video=not args.no_video)
    for it in entries:
        print(f"[OK] {it['episode_id']} -> {it['json_file']} ({it['frame_count']} frames)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="robocheck",
        description="RoboCheck — Local read-only 3D trajectory diagnostics & batch QA workbench.",
    )
    parser.add_argument("--version", action="version", version=f"robocheck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start local web workbench + batch QA server.")
    p_serve.add_argument("dir", nargs="?", default=None, help="Optional raw dataset root folder to pre-scan.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8790)
    p_serve.add_argument("--limit", type=int, default=DEFAULT_MAX_EPISODES, help="Safety cap per batch (default 100).")
    p_serve.add_argument("--cache-dir", default=None, help="External cache directory (never writes inside source dir).")
    p_serve.set_defaults(func=_cmd_serve)

    p_check = sub.add_parser("check", help="Run headless read-only batch QA on a dataset folder.")
    p_check.add_argument("dir", help="Raw dataset root folder.")
    p_check.add_argument("--limit", type=int, default=DEFAULT_MAX_EPISODES, help="Safety cap per batch (default 100).")
    p_check.add_argument("--profile", default=None, help="Optional custom column mapping JSON.")
    p_check.add_argument("--out", default=None, help="Optional path to export batch_manifest.json.")
    p_check.add_argument("--cache-dir", default=None, help="External cache directory.")
    p_check.add_argument("--reset", action="store_true", help="Ignore prior checkpoint and re-check all items.")
    p_check.add_argument("--strict", action="store_true", help="Exit with code 1 if any episode fails.")
    p_check.set_defaults(func=_cmd_check)

    p_mock = sub.add_parser("mock", help="Generate synthetic demo episodes + H.264 test videos.")
    p_mock.add_argument("--out", default="web/demos")
    p_mock.add_argument("--no-video", action="store_true")
    p_mock.set_defaults(func=_cmd_mock)

    parsed = parser.parse_args(argv)
    return int(parsed.func(parsed))


if __name__ == "__main__":
    raise SystemExit(main())
