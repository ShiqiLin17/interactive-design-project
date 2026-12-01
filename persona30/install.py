"""One-time setup: Persona 30 starts by itself every time you log in to your Mac, no Terminal needed.

    python install.py              install and start it now
    python install.py --uninstall  remove it (your checklist data is kept)
"""
import os
import plistlib
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = "com.shiqilin.persona30"
PLIST = os.path.expanduser(f"~/Library/LaunchAgents/{LABEL}.plist")
LOG = os.path.expanduser("~/Library/Logs/Persona30.log")


def launchctl(*args):
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def uninstall():
    launchctl("unload", PLIST)
    if os.path.exists(PLIST):
        os.remove(PLIST)
    print("Removed. It won't start at login anymore. (Your checklist is still saved.)")


def install():
    if sys.platform != "darwin":
        sys.exit("This installer is for macOS. You can still run:  python widget.py")
    try:
        import PySide6  # noqa: F401
    except ImportError:
        sys.exit("PySide6 isn't installed for this Python. Run:  python -m pip install -r requirements.txt")
    os.makedirs(os.path.dirname(PLIST), exist_ok=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    plist = {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, os.path.join(HERE, "widget.py")],
        "WorkingDirectory": HERE,
        "RunAtLoad": True,                       # start when you log in
        "KeepAlive": {"Crashed": True},          # restart if it ever crashes (not if you quit it)
        "ProcessType": "Interactive",
        "StandardOutPath": LOG,
        "StandardErrorPath": LOG,
    }
    launchctl("unload", PLIST)
    with open(PLIST, "wb") as f:
        plistlib.dump(plist, f)
    r = launchctl("load", PLIST)
    if r.returncode != 0:
        print(r.stderr)
    print("Installed! Persona 30 is on your desktop now and will start every time you log in.")
    print(f"(Using Python: {sys.executable})")
    print("You can close Terminal. To remove it later:  python install.py --uninstall")


if __name__ == "__main__":
    uninstall() if "--uninstall" in sys.argv else install()
