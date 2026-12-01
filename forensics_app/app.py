"""Application bootstrap."""

from __future__ import annotations

import tkinter as tk

from forensics_app.tools import build_tool_registry
from forensics_app.ui.main_window import MainWindow


def main() -> None:
    root = tk.Tk()
    MainWindow(root, build_tool_registry())
    root.mainloop()
