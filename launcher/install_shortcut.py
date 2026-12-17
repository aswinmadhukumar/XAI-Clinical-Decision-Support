"""Put an "XAI Clinical Support" icon on the desktop. Run once on each computer."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = """
$desktop = [Environment]::GetFolderPath('Desktop')
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop 'XAI Clinical Support.lnk'))
$link.TargetPath = $env:XAI_TARGET
$link.Arguments = '"' + $env:XAI_LAUNCHER + '"'
$link.WorkingDirectory = $env:XAI_ROOT
$link.IconLocation = $env:XAI_ICON
$link.Save()
Write-Output $link.FullName
"""

pythonw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
if not pythonw.exists():
    sys.exit(f"Python environment not found: {pythonw}. Set up the project first (see README.md).")

env = dict(os.environ,
           XAI_TARGET=str(pythonw),
           XAI_LAUNCHER=str(ROOT / "launcher" / "launch_app.pyw"),
           XAI_ROOT=str(ROOT),
           XAI_ICON=str(ROOT / "launcher" / "app.ico"))
subprocess.run(["powershell", "-NoProfile", "-Command", SCRIPT], env=env, check=True)
