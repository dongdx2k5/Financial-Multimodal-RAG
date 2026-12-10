import pytest

from financial_rag import config as config_mod
from financial_rag.config import Settings


def pytest_configure(config):
    """Prevent developer .env files from altering defaults before api.py is imported."""
    Settings.model_config["env_file"] = None
    config_mod.settings = Settings(_env_file=None)


@pytest.fixture(autouse=True)
def _isolate_settings_from_local_env(monkeypatch):
    """Prevent developer .env files from altering deterministic unit test defaults."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
