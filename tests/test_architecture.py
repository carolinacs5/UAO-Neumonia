"""Verificación dura de la arquitectura MVC (ui.py no conoce el modelo)."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
REQUIRED = ("load_model", "read_img", "preprocess_img", "grad_cam", "integrator", "ui")


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def test_six_required_modules_exist() -> None:
    # Arrange / Act
    missing = [name for name in REQUIRED if not (SRC / f"{name}.py").is_file()]
    # Assert
    assert missing == []


def test_ui_does_not_import_tensorflow_or_load_model() -> None:
    # Arrange
    imports = _imports(SRC / "ui.py")
    # Act
    forbidden = {name for name in imports if "tensorflow" in name or "load_model" in name}
    # Assert
    assert forbidden == set()


def test_ui_only_imports_integrator_from_the_project() -> None:
    # Arrange
    imports = _imports(SRC / "ui.py")
    # Act
    project = {name for name in imports if name.split(".")[0] == "src"}
    # Assert
    assert project <= {"src", "src.integrator"}


def test_no_requirements_txt_in_repository() -> None:
    # Arrange
    root = SRC.parent
    # Act / Assert
    assert not list(root.glob("requirements*.txt"))
