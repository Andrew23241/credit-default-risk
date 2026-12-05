import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "h3", Path(__file__).resolve().parents[1] / "scripts/findings/h3_gain_shrinkage.py")
h3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h3)


def test_train_rows():
    assert h3.train_rows(1000, 0.2) == 160


def test_find_delta_blocks():
    obj = {"a": {"delta": 0.1, "p": 0.5}, "b": [{"x": {"delta": 1, "p": 0}}], "c": {"delta": 2}}
    paths = [p for p, _ in h3.find_delta_blocks(obj)]
    assert paths == ["a", "b[0].x"]
