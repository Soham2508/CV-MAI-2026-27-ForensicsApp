"""Run slow jobs in a worker thread while the window stays responsive."""

from __future__ import annotations

from collections.abc import Callable
import gc
import threading
import time
import tkinter as tk
from tkinter import ttk
from typing import Any, TypeVar

T = TypeVar("T")

POLL_MS = 100


def run_with_progress(
    parent: Any,
    title: str,
    message: str,
    job: Callable[..., T],
    /,
    *args: Any,
    status: Callable[[], str] | None = None,
    **kwargs: Any,
) -> T:
    """Run ``job(*args, **kwargs)`` in a worker thread behind a progress window."""
    if not isinstance(parent, tk.Misc):
        return job(*args, **kwargs)

    outcome: dict[str, Any] = {}

    def worker() -> None:
        try:
            outcome["value"] = job(*args, **kwargs)
        except BaseException as exc:
            outcome["error"] = exc

    gc_was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        previous_grab = parent.grab_current()
        dialog = tk.Toplevel(parent)
        dialog.title(title)
        dialog.transient(parent.winfo_toplevel())
        dialog.resizable(False, False)
        ttk.Label(dialog, text=message, wraplength=320).pack(padx=18, pady=(16, 8))
        bar = ttk.Progressbar(dialog, mode="indeterminate", length=300)
        bar.pack(padx=18, pady=4)
        elapsed = tk.StringVar(value="Elapsed: 0 s")
        status_text = tk.StringVar()
        if status is not None:
            ttk.Label(dialog, textvariable=status_text, wraplength=320).pack(
                padx=18, pady=(4, 0)
            )
        ttk.Label(dialog, textvariable=elapsed).pack(padx=18, pady=(4, 6))
        ttk.Label(
            dialog,
            text="Please wait; this window closes when the job finishes.",
            foreground="#666666",
        ).pack(padx=18, pady=(0, 14))
        dialog.protocol("WM_DELETE_WINDOW", lambda: None)
        bar.start(12)
        dialog.grab_set()

        thread = threading.Thread(target=worker, daemon=True)
        started = time.monotonic()
        thread.start()

        def poll() -> None:
            if thread.is_alive():
                elapsed.set(f"Elapsed: {time.monotonic() - started:.0f} s")
                if status is not None:
                    status_text.set(status())
                dialog.after(POLL_MS, poll)
                return
            bar.stop()
            dialog.grab_release()
            dialog.destroy()

        dialog.after(POLL_MS, poll)
        parent.wait_window(dialog)
    finally:
        if gc_was_enabled:
            gc.enable()
    gc.collect()

    if previous_grab is not None:
        try:
            if previous_grab.winfo_exists():
                previous_grab.grab_set()
        except tk.TclError:
            pass

    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
