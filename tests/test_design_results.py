"""The committed results of the evaluation designs: ``experiments/designs`` (ADR-096).

Every number comes from ``csr compare run --design all`` on German's three splits and is pinned
here; the checksums of the committed files are checked. A new run of every design must give its
files byte for byte. The random control's new run (300 rounds) takes longer than CI should wait,
so it is opt-in: ``$env:CSR_SLOW_DESIGNS = "1"`` before
``pytest -m slow tests/test_design_results.py``.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from context_synthetic_recognition.comparison import COMPARISON_SPLITS
from context_synthetic_recognition.services.comparison import library_versions
from context_synthetic_recognition.services.comparison_part import COMPARISON_PART
from context_synthetic_recognition.services.design_runs import check_files, run_designs
from context_synthetic_recognition.services.designs import DESIGNS

from .conftest import ROOT

DESIGNS_DIR = ROOT / "experiments" / "designs"
SPLITS_FOLDER = ROOT / "datasets" / "splits"
SHORT = (
    "direct",
    "reversed",
    "training-self",
    "test-self",
    "cross-validation",
    "nested-selection",
    "size-curve",
    "cross-split",
)
"""Designs a new run checks in every test run (each takes at most a few minutes)."""
LONG = ("random-control",)
"""The design whose new run takes about six minutes here and longer in CI: opt-in."""

PINNED: dict[str, dict[tuple[str, str], dict[str, tuple[float, float | None, float]]]] = {
    "direct": {
        ("German-336", "as-given"): {
            "svm": (74.84939759036145, None, 70.63492063492063),
            "random-forest": (74.24698795180723, None, 69.81150793650795),
            "knn-euclidean-5": (60.09036144578314, None, 51.74107142857143),
            "cs-model-euclidean-0.1": (62.951807228915655, None, 51.919642857142854),
        },
        ("German-341", "as-given"): {
            "svm": (50.682852807283766, None, 52.41432350066126),
            "random-forest": (56.449165402124436, None, 52.61270197228451),
            "knn-euclidean-5": (54.77996965098634, None, 49.58168017940314),
            "cs-model-euclidean-0.1": (56.904400606980275, None, 48.070841239721695),
        },
        ("German-367", "as-given"): {
            "svm": (61.137440758293835, None, 57.99139167862266),
            "random-forest": (59.87361769352291, None, 55.973218555714965),
            "knn-euclidean-5": (59.87361769352291, None, 56.590148254423724),
            "cs-model-euclidean-0.1": (77.40916271721959, None, 48.65614538498326),
        },
    },
    "reversed": {
        ("German-336", "as-given"): {
            "svm": (61.60714285714286, None, 55.765306122448976),
            "random-forest": (63.095238095238095, None, 56.93877551020409),
            "knn-euclidean-5": (58.03571428571429, None, 51.07142857142857),
            "cs-model-euclidean-0.1": (58.333333333333336, None, 50.10204081632653),
        },
        ("German-341", "as-given"): {
            "svm": (49.56011730205279, None, 48.85253234241673),
            "random-forest": (51.90615835777126, None, 51.31090008257638),
            "knn-euclidean-5": (49.266862170087975, None, 48.6667354803193),
            "cs-model-euclidean-0.1": (0.0, None, 0.0),
        },
        ("German-367", "as-given"): {
            "svm": (52.043596730245234, None, 50.3597977995837),
            "random-forest": (53.67847411444142, None, 52.20933690157597),
            "knn-euclidean-5": (51.49863760217984, None, 50.0654177817425),
            "cs-model-euclidean-0.1": (0.0, None, 0.0),
        },
    },
    "training-self": {
        ("German-336", "as-given"): {
            "svm": (83.63095238095238, None, 81.88775510204081),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (55.952380952380956, None, 53.673469387755105),
            "cs-model-euclidean-0.1": (58.92857142857143, None, 55.51020408163265),
        },
        ("German-341", "as-given"): {
            "svm": (59.530791788856305, None, 59.65111478117259),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (53.0791788856305, None, 53.01747866776768),
            "cs-model-euclidean-0.1": (53.0791788856305, None, 52.96586842829617),
        },
        ("German-367", "as-given"): {
            "svm": (62.67029972752044, None, 62.47844186738032),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (50.68119891008175, None, 50.49360689860244),
            "cs-model-euclidean-0.1": (53.950953678474114, None, 52.337198929527204),
        },
    },
    "test-self": {
        ("German-336", "as-given"): {
            "svm": (90.51204819277109, None, 82.65873015873015),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (73.04216867469879, None, 53.660714285714285),
            "cs-model-euclidean-0.1": (75.90361445783132, None, 50.4265873015873),
        },
        ("German-341", "as-given"): {
            "svm": (81.03186646433991, None, 52.93542636996147),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (77.2382397572079, None, 52.83479960899315),
            "cs-model-euclidean-0.1": (0.0, None, 0.0),
        },
        ("German-367", "as-given"): {
            "svm": (81.83254344391784, None, 53.56049736967958),
            "random-forest": (100.0, None, 100.0),
            "knn-euclidean-5": (78.19905213270142, None, 52.84791965566714),
            "cs-model-euclidean-0.1": (0.0, None, 0.0),
        },
    },
    "random-control": {
        ("German-336", "random"): {
            "svm": (73.4683734939759, 1.7977030548216917, 69.01706349206351),
            "random-forest": (74.61897590361447, 1.5907261261751018, 69.03273809523813),
            "knn-euclidean-5": (62.504518072289166, 1.8847291525260543, 54.21225198412698),
            "cs-model-euclidean-0.1": (64.21084337349397, 15.303507462628572, 50.73551587301589),
        },
        ("German-341", "random"): {
            "svm": (62.386949924127464, 3.8702974059379365, 58.903139554942236),
            "random-forest": (60.71927162367222, 2.08084935320889, 59.30839227186474),
            "knn-euclidean-5": (57.62367223065248, 2.3661715028683914, 54.681430050025895),
            "cs-model-euclidean-0.1": (58.02427921092567, 9.605601449526281, 53.052412167212935),
        },
        ("German-367", "random"): {
            "svm": (64.35860979462876, 3.782608821892956, 59.16681013868966),
            "random-forest": (62.04897314375986, 2.3414530790201837, 60.11482544237206),
            "knn-euclidean-5": (58.52448657187993, 2.3248749102234045, 54.775059780009585),
            "cs-model-euclidean-0.1": (60.73617693522907, 8.485425771665376, 54.013032042085115),
        },
    },
    "cross-validation": {
        ("German-336", "folds"): {
            "svm": (76.2, 4.131182235954578, 65.85714285714286),
            "random-forest": (76.1, 2.9230881691191675, 65.88095238095238),
            "knn-euclidean-5": (64.7, 2.584139659108574, 51.16666666666667),
            "cs-model-euclidean-0.1": (63.2, 21.89774214642028, 46.1904761904762),
        },
        ("German-341", "folds"): {
            "svm": (69.9, 0.9944289260117533, 50.5),
            "random-forest": (69.6, 3.5962943891363133, 57.42857142857142),
            "knn-euclidean-5": (64.8, 3.425395354310701, 51.904761904761905),
            "cs-model-euclidean-0.1": (65.6, 12.877197762798481, 50.38095238095238),
        },
        ("German-367", "folds"): {
            "svm": (69.6, 0.9660917830792959, 50.095238095238095),
            "random-forest": (70.9, 2.183269719175042, 59.02380952380952),
            "knn-euclidean-5": (65.0, 3.527668414752789, 51.857142857142854),
            "cs-model-euclidean-0.1": (57.5, 19.710403344427025, 49.54761904761905),
        },
    },
    "nested-selection": {
        ("German-336", "folds"): {
            "svm": (73.4, 2.9514591494904874, 62.42857142857142),
            "random-forest": (73.3, 3.198958163736021, 63.499999999999986),
            "knn-euclidean-5": (65.9, 3.1073389830457114, 52.88095238095239),
            "cs-model-euclidean-0.1": (24.0, 12.649110640673518, 40.0),
        },
        ("German-341", "folds"): {
            "svm": (70.0, 1.8856180831641267, 51.61904761904763),
            "random-forest": (66.1, 3.5418137224371984, 57.21428571428572),
            "knn-euclidean-5": (61.7, 3.056868404829434, 52.54761904761904),
            "cs-model-euclidean-0.1": (57.4, 19.872929661560555, 49.66666666666667),
        },
        ("German-367", "folds"): {
            "svm": (69.6, 2.7968235951204043, 51.333333333333336),
            "random-forest": (67.1, 3.5730472522297636, 57.166666666666664),
            "knn-euclidean-5": (61.3, 3.529242915351047, 52.642857142857146),
            "cs-model-euclidean-0.1": (66.0, 11.08552609887726, 50.76190476190476),
        },
    },
    "size-curve": {
        ("German-336", "50"): {
            "svm": (73.72740963855424, 1.880690286742951, 63.75297619047619),
            "random-forest": (73.4262048192771, 1.8933424436540256, 66.28472222222223),
            "knn-euclidean-5": (60.59487951807229, 2.6440888688107576, 52.318700396825385),
            "cs-model-euclidean-0.1": (53.757530120481945, 23.782860192616912, 47.67609126984127),
        },
        ("German-341", "50"): {
            "svm": (53.42185128983307, 6.257476208307141, 53.00539790696337),
            "random-forest": (55.57663125948405, 2.3886057913660963, 52.7059614168248),
            "knn-euclidean-5": (54.43854324734447, 2.6906753910742465, 51.38397734460352),
            "cs-model-euclidean-0.1": (50.26555386949923, 18.68381271639411, 47.96572221263872),
        },
        ("German-367", "50"): {
            "svm": (61.39020537124802, 7.022916754975026, 56.57508369201339),
            "random-forest": (60.00789889415482, 2.796687637666129, 54.69930655188904),
            "knn-euclidean-5": (57.35387045813586, 3.1940723127274016, 53.36071257771401),
            "cs-model-euclidean-0.1": (45.78988941548183, 14.16972808021551, 49.63904830224772),
        },
    },
    "cross-split": {
        ("German-341", "German-367"): {
            "svm": (50.26178010471204, None, 51.514564611093896),
            "random-forest": (56.719022687609076, None, 52.14789277967152),
            "knn-euclidean-5": (54.79930191972077, None, 48.927022001859314),
            "cs-model-euclidean-0.1": (57.417102966841185, None, 47.51220173535792),
        },
        ("German-367", "German-341"): {
            "svm": (61.78010471204188, None, 58.33494731949178),
            "random-forest": (60.20942408376963, None, 56.00693368453672),
            "knn-euclidean-5": (60.38394415357766, None, 56.7913309575457),
            "cs-model-euclidean-0.1": (77.66143106457243, None, 48.940579485590334),
        },
    },
}
"""Design → (split, case) → method → (accuracy, its SD, balanced accuracy), %, from the run of
``csr compare run --design all`` (scikit-learn 1.9.1, numpy 2.5.3)."""
RIPS_ON_ALL = {
    "German-336": (524, 336, 325),
    "German-341": (506, 341, 192),
    "German-367": (518, 367, 222),  # 523 and 226 before ADR-097: Chebyshev ties no longer tie
}
"""R-IPS on all 1000 objects (the article's defaults): its training size, the file's, both."""


def summary(design: str) -> dict[str, Any]:
    return json.loads((DESIGNS_DIR / design / "summary.json").read_text(encoding="utf-8"))


def mean(design: str, split: str, case: str, method: str) -> tuple[float, float]:
    data = summary(design)
    found = next(s for s in data["splits"] if s["key"] == split)
    chosen = next(c for c in found["cases"] if c["key"] == case)
    entry = next(m for m in chosen["methods"] if m["key"] == method)
    return entry["accuracy"]["mean"], entry["balanced_accuracy"]["mean"]


def test_every_design_has_its_folder() -> None:
    assert sorted(p.name for p in DESIGNS_DIR.iterdir()) == sorted(
        [*(info.name for info in DESIGNS if info.name in (*SHORT, *LONG)), "all-designs"]
    )
    for folder in DESIGNS_DIR.iterdir():
        if folder.name == "all-designs":
            continue
        lines = (folder / "checksums.sha256").read_text(encoding="utf-8").splitlines()
        names = [line.split("  ")[1] for line in lines]
        assert sorted(p.name for p in folder.iterdir()) == sorted([*names, "checksums.sha256"])
        for line in lines:
            digest, name = line.split("  ")
            assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
        data = summary(folder.name)
        assert [s["key"] for s in data["splits"]] == list(COMPARISON_SPLITS)


def _new_run(design: str, tmp: Path) -> None:
    recorded = summary(design)["versions"]
    if recorded != library_versions():
        pytest.skip(f"written with {recorded}, installed: {library_versions()}")
    option = COMPARISON_PART.option(COMPARISON_SPLITS, SPLITS_FOLDER)
    (outcome,) = run_designs(COMPARISON_PART, option, SPLITS_FOLDER, (design,))
    assert check_files(DESIGNS_DIR / design, outcome.files) == []
    del tmp


@pytest.mark.parametrize("design", SHORT)
def test_a_new_run_of_a_short_design_gives_its_files(design: str, tmp_path: Path) -> None:
    _new_run(design, tmp_path)


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("CSR_SLOW_DESIGNS"), reason="set CSR_SLOW_DESIGNS=1")
@pytest.mark.parametrize("design", LONG)
def test_a_new_run_of_a_long_design_gives_its_files(design: str, tmp_path: Path) -> None:
    _new_run(design, tmp_path)


def test_the_pinned_numbers() -> None:
    for design, splits in PINNED.items():
        data = summary(design)
        for (split, case), methods in splits.items():
            found = next(s for s in data["splits"] if s["key"] == split)
            chosen = next(c for c in found["cases"] if c["key"] == case)
            values = {
                m["key"]: (
                    m["accuracy"]["mean"],
                    m["accuracy"]["sd"],
                    m["balanced_accuracy"]["mean"],
                )
                for m in chosen["methods"]
                if m["key"] in methods
            }
            assert values == methods, (design, split)


def test_the_two_checks_of_the_designs() -> None:
    # the design as given is the comparison, and the training self-check its training accuracy
    from .test_comparison import PINNED as TODAY

    for split, methods in TODAY.items():
        for method, (test, balanced, training) in methods.items():
            assert mean("direct", split, "as-given", method) == (test, balanced)
            assert mean("training-self", split, "as-given", method)[0] == training
    # R-IPS on all objects does not reproduce the files' training samples (reported only)
    for split in summary("nested-selection")["splits"]:
        rips = split["extras"]["rips_on_all_objects"]
        assert (rips["rips_training"], rips["file_training"], rips["in_both"]) == RIPS_ON_ALL[
            split["key"]
        ]
        assert not rips["reproduced"]
        assert len(split["extras"]["selected_sizes"]) == 10


def test_the_random_control_ranks_the_given_sample() -> None:
    data = summary("random-control")
    for split in data["splits"]:
        ranks = split["extras"]["percentile"]
        assert set(ranks) >= {"svm", "random-forest"}
        assert all(r is None or 0 <= r <= 100 for r in ranks.values())
        (random,) = [c for c in split["cases"] if c["key"] == "random"]
        assert random["rounds"] == 100
        assert set(random["training"]) == {next(iter(random["training"]))}  # T's size, every round


def test_the_table_of_every_design() -> None:
    folder = DESIGNS_DIR / "all-designs"
    lines = (folder / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == ["all-designs.csv", "all-designs.md"]
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    table = (folder / "all-designs.md").read_text(encoding="utf-8")
    svm, rf = (
        PINNED["direct"][("German-336", "as-given")]["svm"],
        PINNED["reversed"][("German-336", "as-given")]["random-forest"],
    )
    assert f"| German · Zhuravlyov split · training 336 (196, 140) | SVM | {svm[0]:.2f} |" in table
    assert f"{rf[0]:.2f}" in table
