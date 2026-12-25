from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path


_PICK_FOLDER_SCRIPT = """
import json, sys, tkinter as tk
from tkinter import filedialog

title = sys.argv[1] if len(sys.argv) > 1 else "Select Folder"
initial = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None

root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update()
kwargs = {"title": title, "mustexist": False}
if initial:
    kwargs["initialdir"] = initial
selected = filedialog.askdirectory(**kwargs)
root.destroy()
print(json.dumps({"path": selected or None}))
"""

_PICK_FILE_SCRIPT = """
import json, sys, tkinter as tk
from tkinter import filedialog

title = sys.argv[1] if len(sys.argv) > 1 else "Select File"
initial = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None

root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update()
kwargs = {
    "title": title,
    "filetypes": [("Text / Wordlist files", "*.txt *.csv *.list"), ("All files", "*.*")],
}
if initial:
    kwargs["initialdir"] = initial
selected = filedialog.askopenfilename(**kwargs)
root.destroy()
print(json.dumps({"path": selected or None}))
"""


async def _run_picker(script: str, title: str, initial_dir: str | None) -> str | None:
    init_arg = ""
    if initial_dir:
        p = Path(initial_dir)
        if p.exists():
            init_arg = str(p if p.is_dir() else p.parent)

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        title,
        init_arg,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        err = stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"System dialog failed: {err or proc.returncode}")
    raw = stdout.decode("utf-8", errors="ignore").strip()
    if not raw:
        return None
    data = json.loads(raw.splitlines()[-1])
    path = data.get("path")
    return str(Path(path).resolve()) if path else None


async def pick_folder_native(title: str = "Select Project Folder", initial_dir: str | None = None) -> str | None:
    return await _run_picker(_PICK_FOLDER_SCRIPT, title, initial_dir)


async def pick_file_native(title: str = "Select Wordlist File", initial_dir: str | None = None) -> str | None:
    return await _run_picker(_PICK_FILE_SCRIPT, title, initial_dir)


def reveal_in_explorer(path: str | Path) -> None:
    target = Path(path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    if sys.platform == "win32":
        os.startfile(str(target))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
