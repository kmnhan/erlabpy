"""Measure the processes that own a calculation. Use physical footprint on macOS."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import psutil


def memory_mib(processes: set[int]) -> float:
    """Return the total footprint or the sum of resident sizes in MiB."""
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "footprint.json"
            subprocess.run(
                [
                    "/usr/bin/footprint",
                    "-f",
                    "bytes",
                    "--noCategories",
                    "-j",
                    str(path),
                    *map(str, sorted(processes)),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            report = json.loads(path.read_text())
            assert {p["pid"] for p in report["processes"]} == processes
            return report["total footprint"] / 2**20
    return sum(psutil.Process(pid).memory_info().rss for pid in processes) / 2**20
