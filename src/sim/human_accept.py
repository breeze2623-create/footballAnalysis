"""CLI entry for human-grade Milan–Parma acceptance (strict)."""
from __future__ import annotations

import subprocess
import sys


def main() -> int:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_adversarial_integrity.py",
        "tests/test_human_accept_milan_parma.py",
        "tests/test_framework.py",
        "tests/test_report_readability.py",
    ]
    print("HUMAN_ACCEPT:", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    status = "PASS" if proc.returncode == 0 else "FAIL"
    print(f"HUMAN_ACCEPT_STATUS: {status}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
