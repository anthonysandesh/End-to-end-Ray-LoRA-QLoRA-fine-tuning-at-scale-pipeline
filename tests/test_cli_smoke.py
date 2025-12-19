import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHONPATH = os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "rlfp.cli", "--help"],
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONPATH": PYTHONPATH},
    )
    assert result.returncode == 0
    assert b"train" in result.stdout


def test_cli_data_help():
    result = subprocess.run(
        [sys.executable, "-m", "rlfp.cli", "data", "ingest", "--help"],
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONPATH": PYTHONPATH},
    )
    assert result.returncode == 0
