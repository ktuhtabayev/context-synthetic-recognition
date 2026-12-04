"""Golden tests: every computed range of the Excel experiment against the package (tolerance 1e-9).

The expected values are the workbook's cached cell values; the map is the one ``csr validate``
uses (:func:`~context_synthetic_recognition.services.validation.workbook_checks`). The inputs —
the data, the agglomerative algorithm parameters with both switches and the new object — are read
from the workbook.

The workbook rounds the scores score₁ − score₂ before AUC and ROC, the package does not
(ADR-097): the 13 cells where that breaks a tie are recorded differences, each pinned to the value
of the workbook and to the value the package computes.
"""

import warnings
from collections.abc import Iterator
from typing import Any

import openpyxl
import pytest

from context_synthetic_recognition.services.validation import (
    DEFAULT_TOLERANCE,
    Check,
    ExperimentSubject,
    experiment_subject,
    run_check,
    validate_workbook,
    workbook_checks,
)
from context_synthetic_recognition.services.validation import sheets as workbook_sheets
from context_synthetic_recognition.services.validation.experiment import EXACT_SCORES, RECORDED

from ..conftest import WORKBOOK

pytestmark = pytest.mark.golden

CHECKS = workbook_checks()


@pytest.fixture(scope="module")
def workbook() -> Iterator[Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        book = openpyxl.load_workbook(WORKBOOK, data_only=True)
    yield book
    book.close()


@pytest.fixture(scope="module")
def subject(workbook: Any) -> ExperimentSubject:
    return experiment_subject(WORKBOOK, workbook)[0]


@pytest.mark.parametrize("check", CHECKS, ids=[f"{c.sheet}!{c.ref}" for c in CHECKS])
def test_range_matches_the_workbook(
    check: Check[ExperimentSubject], workbook: Any, subject: ExperimentSubject
) -> None:
    assert check.applies(subject)
    result = run_check(check, workbook[check.sheet], subject, DEFAULT_TOLERANCE, RECORDED)
    assert result.passed, "\n".join(result.mismatches)


def test_every_computed_sheet_is_covered() -> None:
    sheets = {check.sheet for check in CHECKS}
    assert sheets == {
        "Parameters",
        workbook_sheets.SWITCHES,
        "Normalized Dataset",
        "Zhuravlev Distances",
        "Sorted Neighbors (ρ)",
        "Sorted Neighbors (ρ_I)",
        "Sorted Neighbors (ρ_J)",
        "Synthetic Features (k-NN)",
        "Ψ(r) Binary Features",
        "Membership & Stability",
        "Informativeness ω",
        "Ψ(r) Contribution & Weight",
        workbook_sheets.agglomerative_step(1),
        workbook_sheets.agglomerative_step(2),
        workbook_sheets.agglomerative_step(3),
        workbook_sheets.agglomerative_step(4),
        "Dataset for Meta-algorithm",
        "Brace for Meta-algorithm",
        "Meta-algorithm",
        "Meta-algorithm (All Objects)",
        "Margin Analysis",
        "Accuracy",
        "Confusion Matrix",
        "Precision, Recall, F1 Score",
        "ROC Curve & AUC",
        "Leave-One-Out",
        "Sensitivity (Switches)",
        "Model Properties",
        "Validation",
    }


def test_the_workbook_inputs(subject: ExperimentSubject) -> None:
    # the Parameters sheet holds the workbook's setting (running means, two passes); the new
    # object is S₁ left out of its context
    settings = subject.agglomerative.settings
    assert (settings.class_means.value, settings.majorizing_passes) == ("running", 2)
    assert subject.new_object.exclude == 0
    assert subject.new_object.values.tolist()[:3] == [70.0, 1.0, 4.0]


def test_the_validation_report() -> None:
    report = validate_workbook(WORKBOOK)
    assert report.passed
    assert report.kind == "experiment"
    assert report.cells == 11622
    assert len(report.results) == len(CHECKS)
    # every cell of RECORDED differs as recorded, and no other: one tie of the rounded scores
    assert report.reasons == (EXACT_SCORES,)
    assert sorted(item.split(":")[0] for item in report.recorded) == sorted(
        cell for _, cell in RECORDED
    )
    assert [item.split(": ", 1)[1] for item in report.recorded if item.startswith("D15")] == [
        "workbook 0.666666666667 → package 0.708333333333"
    ]
    # the workbook rounds its distances and scores to 10 decimals, the package does not
    loo = [r for r in report.results if r.sheet == "Leave-One-Out"]
    assert max(r.max_difference for r in loo) < 1e-10
    assert max(r.max_difference for r in report.results) < 5.1e-11
    assert list(report.sheets())[:3] == [
        "Parameters",
        workbook_sheets.SWITCHES,
        "Normalized Dataset",
    ]
    assert report.notes[0].startswith(
        "agglomerative algorithm settings of the workbook (Parameters sheet): α = 0.3"
    )
    assert any("ADR-002" in note for note in report.notes)
