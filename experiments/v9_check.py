"""Shared offline readers. Only non-reversible evaluation aggregates are required."""
from pathlib import Path
from unittest.mock import patch
from experiments.v8_check import index,table,HERE as OLD
from experiments import v8_joint_check

HERE=Path(__file__).resolve().parents[1]/"results/v9"


def emit(name,rows,check):
    with patch.object(v8_joint_check,"HERE",HERE):
        v8_joint_check.output(name,rows,check)


def pct(x,n):
    return 100*x/n if n else ""
