"""User-installed local macOS LaunchAgent. No network-facing service."""

import os
import plistlib
import subprocess
import sys
from pathlib import Path

import paper

LABEL = "local.quantlab12.paper"
FILE = Path.home() / "Library" / "LaunchAgents" / (LABEL + ".plist")
DOMAIN = f"gui/{os.getuid()}"
SERVICE = DOMAIN + "/" + LABEL


def config():
    return dict(
        Label=LABEL,
        ProgramArguments=[sys.executable, str(paper.HOME / "daily.py")],
        WorkingDirectory=str(paper.HOME),
        StartCalendarInterval=[
            dict(Weekday=d, Hour=h, Minute=30) for d in range(1, 6) for h in [17, 19]
        ],
        StandardOutPath=str(paper.HOME / "scheduler.log"),
        StandardErrorPath=str(paper.HOME / "scheduler-errors.log"),
    )


def ctl(*args):
    return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True, timeout=15)


def active():
    return FILE.exists() and ctl("print", SERVICE).returncode == 0


def owned():
    if FILE.exists():
        info = plistlib.loads(FILE.read_bytes())
        if info.get("Label") != LABEL or info.get("ProgramArguments", [])[-1:] != [
            str(paper.HOME / "daily.py")
        ]:
            raise RuntimeError("An unrelated launch agent uses this name. No changes made.")


def disable():
    owned()
    if active():
        result = ctl("bootout", SERVICE)
        if result.returncode:
            raise RuntimeError(result.stderr)
    FILE.unlink(missing_ok=True)


def enable():
    if not paper.account():
        raise RuntimeError("Start a virtual account first.")
    if sys.platform != "darwin":
        raise RuntimeError("Scheduling requires macOS.")
    owned()
    if active():
        return
    FILE.parent.mkdir(parents=True, exist_ok=True)
    for name in ["daily.py", "paper.py"]:
        src = Path(__file__).resolve().parent / name
        (paper.HOME / name).write_bytes(src.read_bytes())
    FILE.write_bytes(plistlib.dumps(config()))
    result = ctl("bootstrap", DOMAIN, str(FILE))
    if result.returncode:
        FILE.unlink(missing_ok=True)
        raise RuntimeError(result.stderr or "LaunchAgent could not load.")
    if not active():
        raise RuntimeError("Check macOS Login Items and background permissions.")
