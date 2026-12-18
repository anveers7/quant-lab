"""Run this file in PyCharm to train and evaluate both boosting models."""

import os
import subprocess
import sys
from pathlib import Path


def main():
    env = os.environ.copy()
    if sys.platform == "darwin":
        import sklearn

        libs = Path(sklearn.__file__).parent / ".dylibs"
        if (libs / "libomp.dylib").exists():
            env["DYLD_LIBRARY_PATH"] = str(libs) + (
                ":" + env["DYLD_LIBRARY_PATH"] if env.get("DYLD_LIBRARY_PATH") else ""
            )
    return subprocess.call(
        [sys.executable, str(Path(__file__).with_name("experiment.py"))], env=env
    )


if __name__ == "__main__":
    sys.exit(main())
