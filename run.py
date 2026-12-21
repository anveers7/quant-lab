"""Build all local reports offline, check the release or run the fast public tests."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STAGES = [
    "main",
    "historical",
    "eda",
    "phase4",
    "phase5",
    "phase6",
    "phase7",
    "phase8",
    "phase9",
    "phase13",
    "phase14",
    "phase15",
]


def execute(*args):
    env = os.environ.copy()
    env.update(
        MPLBACKEND="Agg",
        LOKY_MAX_CPU_COUNT="2",
        PYTHONPATH=os.pathsep.join(
            [str(ROOT), str(ROOT / "research"), os.environ.get("PYTHONPATH", str(ROOT))]
        ),
    )
    if sys.platform == "darwin":
        import sklearn

        lib = Path(sklearn.__file__).parent / ".dylibs"
        if (lib / "libomp.dylib").exists():
            env["DYLD_LIBRARY_PATH"] = str(lib)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=[
            "build",
            "test",
            "smoke",
            "verify",
            "predict",
            "forward",
            "risk",
            "study",
            "strategies",
        ],
        nargs="?",
        default="build",
    )
    task = parser.parse_args().task
    if task == "strategies":
        execute("strategy_study.py")
        return
    if task == "study":
        execute("model_study.py")
        return
    if task == "risk":
        execute("risk_study.py")
        return
    if task == "forward":
        execute("forward.py")
        return
    if task == "predict":
        if not (DATA / "replay.csv").exists():
            raise SystemExit("Missing data/replay.csv. See README.md.")
        execute("research/direction.py")
        return
    if task == "smoke":
        execute("-m", "unittest", "discover", "-s", "tests", "-p", "test_public.py")
        return
    if task == "verify":
        import hashlib
        import json

        for name, digest in json.loads((ROOT / "docs/inputs.json").read_text()).items():
            if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
                raise SystemExit("Snapshot mismatch: " + name)
        print("Verified nine input files.")
        return
    if not (DATA / "SP500.csv").exists():
        raise SystemExit("Missing inputs. See docs/reproduction.md.")
    if task == "build":
        for name in STAGES:
            print("Running", name, flush=True)
            execute("research/" + name + ".py")
        execute("summary.py")
    else:
        execute("-m", "unittest", "discover", "-s", "tests", "-v")


if __name__ == "__main__":
    main()
