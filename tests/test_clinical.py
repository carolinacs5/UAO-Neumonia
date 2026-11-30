"""Pruebas del comentario médico de apoyo (AAA)."""

from __future__ import annotations

import pytest

from src.clinical import build_comment

PROBS = {"bacteriana": 88.0, "normal": 1.0, "viral": 11.0}


@pytest.mark.parametrize("label", ["normal", "bacteriana", "viral"])
def test_comment_exists_for_each_class(label) -> None:
    # Act
    comment = build_comment(label, 90.0, {label: 90.0}, demo=False)
    # Assert
    assert comment.headline and comment.interpretation and len(comment.recommendations) >= 3


def test_comment_defers_treatment_to_treating_physician() -> None:
    # Act
    comment = build_comment("bacteriana", 90.0, PROBS, demo=False)
    # Assert
    assert any("médico tratante" in item for item in comment.recommendations)


def test_comment_warns_on_low_confidence() -> None:
    # Act
    comment = build_comment("viral", 45.0, {"viral": 45.0, "normal": 20.0, "bacteriana": 35.0}, demo=False)
    # Assert
    assert any("Confianza baja" in alert for alert in comment.alerts)


def test_comment_flags_relevant_second_class() -> None:
    # Act
    comment = build_comment("bacteriana", 55.0, {"bacteriana": 55.0, "viral": 40.0, "normal": 5.0}, demo=False)
    # Assert
    assert any("probabilidad relevante" in alert for alert in comment.alerts)


@pytest.mark.parametrize("age", ["3", "70"])
def test_comment_flags_high_risk_age_groups(age) -> None:
    # Act
    comment = build_comment("normal", 95.0, {"normal": 95.0}, demo=False, patient={"edad": age})
    # Assert
    assert any("mayor riesgo" in alert for alert in comment.alerts)


def test_comment_has_no_age_alert_for_adults() -> None:
    # Act
    comment = build_comment("normal", 95.0, {"normal": 95.0}, demo=False, patient={"edad": "35"})
    # Assert
    assert comment.alerts == ()


def test_comment_ignores_invalid_age() -> None:
    # Act
    comment = build_comment("normal", 95.0, {"normal": 95.0}, demo=False, patient={"edad": "abc"})
    # Assert
    assert comment.alerts == ()


def test_comment_marks_demo_results() -> None:
    # Act
    comment = build_comment("normal", 95.0, {"normal": 95.0}, demo=True)
    # Assert
    assert any("demostración" in alert for alert in comment.alerts)
