"""Optional pywebview window. Closing the window ends the daemon process."""

from __future__ import annotations

import glob
import os
import sys
from typing import Any, Callable, Optional

APP_NAME = "LiteArm Station"
WINDOW_SIZE = (1280, 860)


class WindowUnavailable(RuntimeError):
    """pywebview (or a webview backend) is not available."""


def _window_size() -> tuple[int, int]:
    raw = os.environ.get("LITEARM_GUI_WINDOW_SIZE", "").strip()
    if raw:
        for sep in ("x", ",", " "):
            if sep in raw:
                parts = [p.strip() for p in raw.split(sep) if p.strip()]
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    return int(parts[0]), int(parts[1])
    return WINDOW_SIZE


def prepare_gtk_typelibs() -> None:
    """Append system GObject-Introspection typelibs (GTK/WebKit2) on Linux.

    Conda's PyGObject searches its own prefix first; the system WebKit2/Soup
    typelibs live under ``/usr/lib/<multiarch>/girepository-1.0``.  Adding those
    directories lets pywebview's GTK backend work inside a conda env without
    installing the ~200 MB Qt WebEngine.
    """
    if not sys.platform.startswith("linux"):
        return
    existing = [p for p in os.environ.get("GI_TYPELIB_PATH", "").split(os.pathsep) if p]
    candidates: list[str] = []
    for pattern in (
        "/usr/lib/*/girepository-1.0",
        "/usr/lib/girepository-1.0",
        "/usr/local/lib/girepository-1.0",
    ):
        candidates.extend(sorted(glob.glob(pattern)))
    added = [c for c in candidates if os.path.isdir(c) and c not in existing]
    if added:
        os.environ["GI_TYPELIB_PATH"] = os.pathsep.join(existing + added)


def run_window(
    url: str,
    *,
    title: str = APP_NAME,
    width: Optional[int] = None,
    height: Optional[int] = None,
    on_window: Callable[[Any, Any], None] | None = None,
) -> None:
    """Open the embedded window and block until it is closed."""
    prepare_gtk_typelibs()
    try:
        import webview  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise WindowUnavailable(
            "pywebview is not available; install it with "
            "`pip install 'litearm-station[ui]'` (Linux also needs GTK/WebKitGTK)"
        ) from exc
    size_w, size_h = _window_size()
    try:
        window = webview.create_window(
            title,
            url,
            width=int(width or size_w),
            height=int(height or size_h),
        )
    except Exception as exc:  # noqa: BLE001
        raise WindowUnavailable(f"failed to create window: {exc}") from exc
    if on_window is not None:
        try:
            on_window(window, webview)
        except Exception:  # noqa: BLE001
            pass
    try:
        webview.start()
    except Exception as exc:  # noqa: BLE001
        raise WindowUnavailable(f"webview backend failed to start: {exc}") from exc


def make_save_dialog(window: Any, webview: Any) -> Callable[[str], Optional[str]]:
    """Adapt pywebview's native save dialog to ``StationService.save_dialog``."""

    def ask(suggested_name: str) -> Optional[str]:
        try:
            result = window.create_file_dialog(webview.SAVE_DIALOG, save_filename=suggested_name)
        except Exception:  # noqa: BLE001
            return None
        if not result:
            return None
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else None
        return str(result)

    return ask
