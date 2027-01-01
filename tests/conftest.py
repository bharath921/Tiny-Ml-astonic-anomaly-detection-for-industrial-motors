"""Keep everything the tests record out of the real data folder."""
import pytest


@pytest.fixture(autouse=True)
def separate_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MACHINE_MONITOR_DATA", str(tmp_path / "data"))
