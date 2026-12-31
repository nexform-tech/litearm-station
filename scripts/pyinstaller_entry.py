"""Entry point for the single-file `litearm` executable (PyInstaller)."""

from litearm_station.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
