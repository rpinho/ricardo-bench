"""Allow running `python3 -m ricardo_bench <command>`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
