"""Pruebas de configuración centralizada (JPS-009)."""

from __future__ import annotations

import pytest

from neumonia import config
from neumonia.errors import ConfigurationError


def test_env_name_adds_prefix() -> None:
    assert config.env_name("demo") == "NEUMONIA_DEMO"


def test_env_name_uppercases_key() -> None:
    assert config.env_name("Model_Path") == "NEUMONIA_MODEL_PATH"


def test_get_env_returns_default() -> None:
    assert config.get_env("missing_key", "por_defecto") == "por_defecto"


def test_get_env_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_MY_KEY", "valor")
    assert config.get_env("my_key", "otro") == "valor"


def test_get_int_env_parses_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_IMAGE_SIZE", "256")
    assert config.get_int_env("image_size", 512) == 256


def test_get_int_env_rejects_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_IMAGE_SIZE", "grande")
    with pytest.raises(ConfigurationError, match="entero"):
        config.get_int_env("image_size", 512)


def test_get_float_env_parses_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_CLAHE_CLIP_LIMIT", "3.5")
    assert config.get_float_env("clahe_clip_limit", 2.0) == 3.5


def test_get_float_env_rejects_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_CLAHE_CLIP_LIMIT", "alto")
    with pytest.raises(ConfigurationError, match="número"):
        config.get_float_env("clahe_clip_limit", 2.0)


def test_get_bool_env_accepts_yes_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "SI")
    assert config.get_bool_env("demo") is True


def test_get_bool_env_accepts_no_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "off")
    assert config.get_bool_env("demo") is False


def test_get_bool_env_rejects_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "quizá")
    with pytest.raises(ConfigurationError, match="booleana"):
        config.get_bool_env("demo")


def test_image_size_uses_configured_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_IMAGE_SIZE", "128")
    assert config.image_size() == 128


def test_image_size_rejects_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_IMAGE_SIZE", "0")
    with pytest.raises(ConfigurationError, match="positivo"):
        config.image_size()


def test_clahe_settings_returns_pair() -> None:
    clip, grid = config.clahe_settings()
    assert clip == 2.0 and grid == (4, 4)


def test_heatmap_transparency_accepts_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_HEATMAP_TRANSPARENCY", "1")
    assert config.heatmap_transparency() == 1.0


def test_heatmap_transparency_rejects_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_HEATMAP_TRANSPARENCY", "1.5")
    with pytest.raises(ConfigurationError, match="entre 0 y 1"):
        config.heatmap_transparency()


def test_model_path_respects_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NEUMONIA_MODEL_PATH", str(tmp_path / "modelo.h5"))
    assert config.model_path() == tmp_path / "modelo.h5"


def test_csv_path_respects_output_dir(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NEUMONIA_OUTPUT_DIR", str(tmp_path))
    assert config.csv_path() == tmp_path / "historial.csv"


def test_is_demo_mode_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "true")
    assert config.is_demo_mode() is True


def test_labels_and_snapshot_are_consistent() -> None:
    snapshot = config.settings_snapshot()
    assert snapshot["labels"] == list(config.CLASS_LABELS)
    assert config.label_for_index(config.index_for_label("viral")) == "viral"
