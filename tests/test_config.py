import logging

import pytest

from src.config import PROJECT_ROOT, get_settings
from src.logging_setup import get_logger, setup_logging


def test_settings_load_and_seed_is_set():
    assert get_settings().project.seed == 42


def test_all_paths_are_absolute_and_inside_project():
    for path in get_settings().paths.model_dump().values():
        assert path.is_absolute()
        assert PROJECT_ROOT in path.parents


def test_missing_config_raises(tmp_path):
    get_settings.cache_clear()
    with pytest.raises(FileNotFoundError):
        get_settings(tmp_path / "does_not_exist.yaml")
    get_settings.cache_clear()


def test_logging_rejects_invalid_level():
    with pytest.raises(ValueError):
        setup_logging("NOT_A_LEVEL")


def test_logger_works():
    setup_logging("INFO")
    assert get_logger("test").isEnabledFor(logging.INFO)
