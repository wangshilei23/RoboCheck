"""Allow running via `python -m robocheck`."""

from robocheck.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
