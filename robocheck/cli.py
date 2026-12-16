"""RoboCheck CLI entry point (`serve`, `service`, `check`, `mock`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from robocheck import __version__
from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES
from robocheck.mock_gen import generate_all_demos
from robocheck.server import create_server
from robocheck.service import get_service_status, start_service, stop_service


def _cmd_serve(args: argparse.Namespace) -> int:
    # Safeguard windowless pythonw.exe launches where stdio streams may be None
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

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


def _cmd_service(args: argparse.Namespace) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    action = args.service_action

    if action == "start":
        st = start_service(
            host=args.host,
            port=args.port,
            data_dir=Path(args.dir) if args.dir else None,
            limit=args.limit,
            cache_root=cache_dir,
            autostart=args.autostart,
            open_browser=args.open,
        )
        prefix = "[RoboCheck] 后台服务已在运行" if st.get("already_running") else "[RoboCheck] 后台服务已启动（关闭终端不中断）"
        print(f"{prefix}: {st['url']} (PID={st['pid']})")
        print(f"[RoboCheck] 开机自启: {'已开启 (' + st['autostart_path'] + ')' if st['autostart_enabled'] else '未开启'}")
        print(f"[RoboCheck] 运行日志: {st['log_file']}")
        return 0

    if action == "stop":
        res = stop_service(cache_root=cache_dir, keep_autostart=args.keep_autostart)
        if res["was_running"]:
            print(f"[RoboCheck] 后台服务已停止 (PID={res['pid']})")
        else:
            print("[RoboCheck] 当前没有正在运行的后台服务")
        if res["autostart_removed"]:
            print("[RoboCheck] 开机自启已移除")
        elif res["autostart_enabled"]:
            print("[RoboCheck] 开机自启保持开启（因指定了 --keep-autostart）")
        return 0

    st = get_service_status(cache_root=cache_dir)
    state_str = f"运行中 (PID={st['pid']} · {st['url']})" if st["running"] else "已停止"
    print(f"[RoboCheck] 后台服务状态: {state_str}")
    print(f"[RoboCheck] 开机自启状态: {'已开启' if st['autostart_enabled'] else '未开启'} ({st['autostart_path']})")
    print(f"[RoboCheck] 运行日志路径: {st['log_file']}")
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

    p_svc = sub.add_parser("service", help="Manage detached background server & logon autostart (start / stop / status).")
    p_svc.add_argument("service_action", choices=["start", "stop", "status"], help="Background service action.")
    p_svc.add_argument("--host", default="127.0.0.1")
    p_svc.add_argument("--port", type=int, default=8790)
    p_svc.add_argument("--dir", default=None, help="Optional raw dataset root folder to pre-scan.")
    p_svc.add_argument("--limit", type=int, default=DEFAULT_MAX_EPISODES)
    p_svc.add_argument("--cache-dir", default=None, help="External cache directory for PID/log/queue state.")
    p_svc.add_argument("--autostart", action="store_true", help="Install per-user logon autostart (survives reboot).")
    p_svc.add_argument("--open", action="store_true", help="Open web workbench in browser after start.")
    p_svc.add_argument("--keep-autostart", action="store_true", help="When stopping, keep logon autostart installed.")
    p_svc.set_defaults(func=_cmd_service)

    parsed = parser.parse_args(argv)
    return int(parsed.func(parsed))


if __name__ == "__main__":
    raise SystemExit(main())
