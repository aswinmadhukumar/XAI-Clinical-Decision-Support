"""Start the app (if it is not already running) and open it in its own window.

The server runs in a minimized console window; closing that window stops the app.
"""
import ctypes
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8501
URL = f"http://localhost:{PORT}"


def is_running() -> bool:
    try:
        with urllib.request.urlopen(f"{URL}/_stcore/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def fail(message: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, message, "XAI Clinical Decision Support", 0x10)
    sys.exit(1)


def start_server() -> None:
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.exists():
        fail(f"Python environment not found:\n{python}\n\nSet up the project first (see README.md).")
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 7  # minimized, without taking focus
    server = subprocess.Popen(
        [str(python), "-m", "streamlit", "run", "app.py",
         "--server.port", str(PORT), "--server.headless", "true"],
        cwd=ROOT / "app",
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=startup,
    )
    for _ in range(120):
        if is_running():
            return
        if server.poll() is not None:
            break
        time.sleep(0.5)
    fail("The app did not start. Run this in the app folder to see the error:\n\n"
         r"..\.venv\Scripts\streamlit.exe run app.py")


def open_window() -> None:
    for base in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        for browser in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            exe = Path(os.environ.get(base, "")) / browser
            if exe.is_file():
                subprocess.Popen([str(exe), f"--app={URL}"])
                return
    webbrowser.open(URL)


if __name__ == "__main__":
    if not is_running():
        start_server()
    open_window()
