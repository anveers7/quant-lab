"""On-demand or scheduled refresh of an existing simulation only."""

import fcntl
import json
import subprocess
import sys
from datetime import datetime

import paper

ROOT = paper.HOME
SCRIPT = """on run args
display notification (item 1 of args) with title "Quant Lab · Paper trading"
end run"""


def notify(message):
    try:
        result = subprocess.run(
            ["/usr/bin/osascript", "-e", SCRIPT, message], capture_output=True, timeout=12
        )
        return "Requested" if result.returncode == 0 else "Failed"
    except (OSError, subprocess.TimeoutExpired):
        return "Failed"


def history(root=ROOT):
    file = root / "updates.json"
    return json.loads(file.read_text()) if file.exists() else []


def update(root=ROOT, fetch=paper.download, send=notify):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = root / "virtual_account.sqlite3"
    with (root / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = history(root)
        status = "Error"
        try:
            old = paper.account(path=db)
            if not old:
                raise ValueError("Start a forward paper account in Quant Lab first.")
            p = fetch()
            last = old["daily"][-1]["Date"]
            state = paper.account(p, path=db)
            row = state["daily"][-1]
            status = "Updated" if row["Date"] != last else "Unchanged"
            fills = len(state["orders"]) - len(old["orders"])
            sessions = len(state["daily"]) - len(old["daily"])
            flag = (
                ("Exit queued" if state["pending"] is not None else "Halted in cash")
                if state["halted"]
                else ("Rebalance queued" if state["pending"] is not None else "Holding")
            )
            msg = (
                f"{row['Date']} · Equity ${row['Equity']:,.2f} · Daily P&L {row['PnL']:+,.2f} USD · "
                f"{sessions} new sessions · {fills} fills · {flag}"
            )
        except Exception as exc:
            msg = f"Update failed · {type(exc).__name__} · {str(exc)[:180]}"
        alert = "Skipped" if status == "Unchanged" else send(msg)
        item = dict(
            Time=datetime.now().astimezone().isoformat(timespec="seconds"),
            Status=status,
            Notification=alert,
            Summary=msg,
        )
        tmp = root / "updates.tmp"
        tmp.write_text(json.dumps([item] + records[:99], indent=2))
        tmp.replace(root / "updates.json")
        return item


if __name__ == "__main__":
    result = update()
    print(result, flush=True)
    sys.exit(int(result["Status"] == "Error"))
