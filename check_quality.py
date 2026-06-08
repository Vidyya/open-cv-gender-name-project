"""check_quality.py
Run simple code quality checks: black (format), flake8 (lint) if installed.

Usage:
  python check_quality.py

If tools are missing it will print installation instructions.
"""

import subprocess
import sys

TOOLS = {"black": ["black", "--check", "."], "flake8": ["flake8", "."]}


def run_tool(cmd):
    try:
        subprocess.run(cmd, check=True)
        print("PASS:", cmd[0])
    except FileNotFoundError:
        print("Missing tool:", cmd[0])
        return False
    except subprocess.CalledProcessError:
        print("Tool reported issues:", cmd[0])
        return False
    return True


def main():
    print("Running code quality checks...")
    all_ok = True
    for name, cmd in TOOLS.items():
        ok = run_tool(cmd)
        all_ok = all_ok and ok

    if not all_ok:
        print("\nInstall missing tools:")
        print("pip install black flake8")
        sys.exit(2)
    print("All checks passed (or tools not present).")


if __name__ == "__main__":
    main()
