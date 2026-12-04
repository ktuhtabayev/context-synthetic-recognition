"""The comparison with standard classifiers on the article's training and test samples (ADR-079),
and the CS-model on the same samples (ADR-080).

The pinned numbers are those of the project's own run (scikit-learn 1.9.1, numpy 2.5.3); they
agree with an independent run of the same settings on the same files.
"""

import hashlib
import importlib.util
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from typer.testing import CliRunner

from context_synthetic_recognition.cli.app import EXIT_FAILED, EXIT_USAGE, app
from context_synthetic_recognition.comparison import (
    ALPHAS,
    COMPARISON_SPLITS,
    SplitResult,
    SplitSpec,
    compare_split,
    comparison_config,
    cs_model_config,
    cs_model_metrics,
    run_cs_model,
)
from context_synthetic_recognition.comparison.tables import (
    cs_model_table,
    knn_by_metric_table,
    results_table,
    standard_classifiers_table,
    summary_data,
)
from context_synthetic_recognition.config import DatasetConfig
from context_synthetic_recognition.config.presets import active_deviations
from context_synthetic_recognition.data import (
    Dataset,
    FixedSplit,
    load_builtin,
    load_from_config,
    load_split_file,
)
from context_synthetic_recognition.data.catalog import ENVIRONMENT_VARIABLE
from context_synthetic_recognition.errors import DatasetError, ModelUndefinedError
from context_synthetic_recognition.export.tables import Joined
from context_synthetic_recognition.export.text import format_cell
from context_synthetic_recognition.services import comparison as service
from context_synthetic_recognition.services.comparison import (
    CHECKSUMS,
    ComparisonOutcome,
    check_comparison,
    check_table,
    default_output,
    library_versions,
    run_comparison,
    splits_folder,
)
from context_synthetic_recognition.services.split_discovery import discover_splits

from .conftest import ROOT

SPLITS_FOLDER = ROOT / "datasets" / "splits"
NAMES = discover_splits(SPLITS_FOLDER, read=())
"""The split files by their names (ADR-090)."""


def spec(key: str) -> SplitSpec:
    found = NAMES.find(key)
    assert found is not None, key
    return found.spec


SPLITS = tuple(spec(key) for key in COMPARISON_SPLITS)
HEART_SPLIT = spec("Heart-Disease-76")
SPAMBASE_SPLITS = (spec("Spambase-601"), spec("Spambase-722"))
OUT = ROOT / "experiments" / "comparison"
runner = CliRunner()

FILES = {
    "German/German (1000, 20, 2) — training 336 (zhuravlyov).dat": (
        "de91b117361122bdf22430a56ea4b2f06582739e037845d2e799a8da46b56135"
    ),
    "German/German (1000, 7, 2) — training 341 (euclidean).dat": (
        "2a11746d5b41579140337ee6bc1b53879d06f80c65d3fe32eff00bd857db3052"
    ),
    "German/German (1000, 7, 2) — training 367 (chebyshev).dat": (
        "1c818e6772cae85394d0134e3e29a0d6116d58acee0bb9964d1327f00948f772"
    ),
    "Heart-Disease/Heart-Disease (270, 13, 2) — training 76 (zhuravlyov).dat": (
        "ef9e5c65815b5f7c8e35dc0ad3d462c8394d10e05d299ca723540e202c153833"
    ),
    "Spambase/Spambase (2102, 57, 2) — training 601 (euclidean).dat": (
        "83f702042e2257832d966676e7287645b83fa4c8710650ca19098678676875af"
    ),
    "Spambase/Spambase (2102, 57, 2) — training 722 (euclidean).dat": (
        "e7aee964e8622ce380847b9d8abd371eecb2d027c8a0a22035e3432b7ceed0b8"
    ),
}
"""The article's split files, in the split-file convention (ADR-082)."""

COUNTS = {
    "German-336": ((336, 196, 140), (664, 504, 160), 20),
    "German-341": ((341, 173, 168), (659, 527, 132), 7),
    "German-367": ((367, 190, 177), (633, 510, 123), 7),
    "Heart-Disease-76": ((76, 36, 40), (194, 114, 80), 13),
    "Spambase-601": ((601, 361, 240), (1501, 903, 598), 57),
    "Spambase-722": ((722, 467, 255), (1380, 797, 583), 57),
}
"""Training (n, K1, K2), test (n, K1, K2) and features of every split."""
QUANTITATIVE = {
    "German-336": 7,
    "German-341": 7,
    "German-367": 7,
    "Heart-Disease-76": 7,
    "Spambase-601": 57,
    "Spambase-722": 57,
}
"""Quantitative features of every split."""
ALL_SPLITS = (*SPLITS, HEART_SPLIT, *SPAMBASE_SPLITS)
"""Every split file: the three of the comparison tables, Heart's and Spambase's two."""

MAJORITY = {
    "German-336": 75.90361445783132,
    "German-341": 79.96965098634294,
    "German-367": 80.56872037914692,
}
"""Majority-class rate of the test sample, %."""

PINNED = {
    "German-336": {
        "svm": (74.84939759036145, 70.63492063492063, 83.63095238095238),
        "random-forest": (74.24698795180723, 69.81150793650795, 100.0),
        "knn-euclidean-3": (57.37951807228916, 50.595238095238095, 58.92857142857143),
        "knn-euclidean-5": (60.09036144578314, 51.74107142857143, 55.952380952380956),
        "knn-chebyshev-3": (54.36746987951807, 46.47817460317461, 54.46428571428571),
        "knn-chebyshev-5": (56.62650602409639, 48.60615079365079, 55.654761904761905),
        "knn-canberra-3": (57.07831325301205, 51.676587301587304, 61.011904761904766),
        "knn-canberra-5": (60.09036144578314, 53.02083333333333, 58.92857142857143),
        "knn-zhuravlyov-3": (68.82530120481928, 61.54761904761905, 50.297619047619044),
        "knn-zhuravlyov-5": (73.49397590361446, 64.19642857142858, 54.166666666666664),
    },
    "German-341": {
        "svm": (50.682852807283766, 52.41432350066126, 59.530791788856305),
        "random-forest": (56.449165402124436, 52.61270197228451, 100.0),
        "knn-euclidean-3": (58.421851289833086, 54.981743430510036, 48.97360703812317),
        "knn-euclidean-5": (54.77996965098634, 49.58168017940314, 53.0791788856305),
        "knn-chebyshev-3": (59.028831562974204, 54.22560519809097, 48.09384164222874),
        "knn-chebyshev-5": (59.48406676783004, 51.67112299465241, 53.3724340175953),
        "knn-canberra-3": (54.62822458270106, 52.893738140417454, 46.04105571847507),
        "knn-canberra-5": (56.752655538694995, 55.07374504053821, 49.56011730205279),
    },
    "German-367": {
        "svm": (61.137440758293835, 57.99139167862266, 62.67029972752044),
        "random-forest": (59.87361769352291, 55.973218555714965, 100.0),
        "knn-euclidean-3": (57.50394944707741, 54.81109516977523, 50.68119891008175),
        "knn-euclidean-5": (59.87361769352291, 56.590148254423724, 50.68119891008175),
        "knn-chebyshev-3": (59.71563981042654, 54.64131994261119, 51.771117166212534),
        "knn-chebyshev-5": (62.24328593996841, 56.518412242945956, 51.22615803814714),
        "knn-canberra-3": (58.60979462875198, 53.95504543280727, 47.956403269754766),
        "knn-canberra-5": (60.03159557661928, 56.688187470109995, 48.50136239782017),
    },
}
"""Test accuracy, balanced accuracy (test) and training accuracy (Definition 2), %."""

CS_MODEL = {
    "German-336": {
        "cs-model-euclidean-0.1": (62.951807228915655, 51.919642857142854, 58.92857142857143, 2),
        "cs-model-euclidean-0.2": (69.12650602409639, 50.86805555555556, 59.226190476190474, 0),
        "cs-model-chebyshev-0.1": (31.024096385542173, 48.37797619047619, 44.94047619047619, 0),
        "cs-model-chebyshev-0.2": (31.024096385542173, 48.37797619047619, 44.94047619047619, 0),
        "cs-model-canberra-0.1": (70.18072289156626, 53.05555555555556, 61.011904761904766, 18),
        "cs-model-canberra-0.2": (69.87951807228916, 53.49702380952381, 61.30952380952381, 20),
        "cs-model-zhuravlyov-0.1": (71.53614457831326, 53.30853174603174, 62.202380952380956, 21),
        "cs-model-zhuravlyov-0.2": (68.07228915662651, 56.35912698412698, 63.69047619047619, 0),
    },
    "German-341": {
        "cs-model-euclidean-0.1": (56.904400606980275, 48.070841239721695, 53.0791788856305, 0),
        "cs-model-euclidean-0.2": (56.145675265553876, 52.422948651601395, 52.19941348973607, 0),
        "cs-model-chebyshev-0.1": (32.01820940819423, 47.55836352136163, 53.95894428152492, 9),
        "cs-model-chebyshev-0.2": (33.8391502276176, 47.845149790121326, 54.252199413489734, 0),
        "cs-model-canberra-0.1": (77.38998482549317, 51.22620895865677, 51.31964809384164, 0),
        "cs-model-canberra-0.2": (77.38998482549317, 51.22620895865677, 51.31964809384164, 0),
    },
    "German-367": {
        "cs-model-euclidean-0.1": (77.40916271721959, 48.65614538498326, 53.950953678474114, 0),
        "cs-model-euclidean-0.2": (77.40916271721959, 48.65614538498326, 53.950953678474114, 0),
        "cs-model-chebyshev-0.1": (68.72037914691943, 55.294117647058826, 55.04087193460491, 12),
        "cs-model-chebyshev-0.2": (77.40916271721959, 52.049258727881394, 56.403269754768395, 1),
        "cs-model-canberra-0.1": (21.32701421800948, 49.325681492109034, 49.04632152588556, 0),
        "cs-model-canberra-0.2": (21.32701421800948, 49.325681492109034, 49.04632152588556, 0),
    },
}
"""The CS-model (ADR-080): test accuracy (refusals as errors), balanced accuracy, training
accuracy (Definition 2), %, and the refusals on the test sample."""


def percent(value: float) -> float:
    """A share as the comparison stores it: 100·value, in full (ADR-097)."""
    return 100 * value


@pytest.fixture(scope="module")
def outcome() -> ComparisonOutcome:
    """One run of the comparison on the project's split files."""
    return run_comparison(SPLITS_FOLDER)


def script() -> ModuleType:
    """``scripts/run_comparison.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "run_comparison", ROOT / "scripts" / "run_comparison.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the split files


def test_the_split_files_keep_their_bytes() -> None:
    found = {p.relative_to(SPLITS_FOLDER).as_posix() for p in SPLITS_FOLDER.rglob("*.dat")}
    assert found == set(FILES)
    for name, digest in FILES.items():
        assert hashlib.sha256((SPLITS_FOLDER / name).read_bytes()).hexdigest() == digest, name
    assert {spec.file for spec in ALL_SPLITS} == set(FILES)


@pytest.mark.parametrize("spec", ALL_SPLITS, ids=lambda spec: spec.key)
def test_the_split_files_give_the_articles_samples(spec: SplitSpec) -> None:
    split = load_split_file(SPLITS_FOLDER / spec.file)
    training, test, n = COUNTS[spec.key]
    assert split.training_sizes == training
    assert split.test_sizes == test
    assert split.dataset.n == n
    assert int(split.dataset.quantitative.sum()) == QUANTITATIVE[spec.key]
    # the training objects come first, then the test objects
    assert split.training.tolist() == list(range(training[0]))


def test_the_split_files_hold_the_projects_datasets() -> None:
    german = load_from_config(DatasetConfig(path="german-1000"), ROOT)
    quantitative = np.flatnonzero(german.quantitative)

    def objects(X: np.ndarray, y: np.ndarray) -> Counter[tuple[float, ...]]:
        return Counter(map(tuple, np.column_stack([np.round(X, 9), y]).tolist()))

    def minmax(X: np.ndarray, columns: np.ndarray) -> np.ndarray:
        Z = X.copy()
        low, high = Z[:, columns].min(axis=0), Z[:, columns].max(axis=0)
        Z[:, columns] = (Z[:, columns] - low) / (high - low)
        return Z

    for spec in SPLITS[1:]:  # the 7 quantitative features, raw values
        data = load_split_file(SPLITS_FOLDER / spec.file).dataset
        assert objects(data.X, data.y) == objects(german.X[:, quantitative], german.y)
    # all 20 features, the quantitative ones min–max scaled over all 1000 objects
    data = load_split_file(SPLITS_FOLDER / SPLITS[0].file).dataset
    assert objects(data.X, data.y) == objects(minmax(german.X, quantitative), german.y)
    heart = load_builtin("heart-disease-270").with_feature_types({"x₁₁": "quantitative"})
    data = load_split_file(SPLITS_FOLDER / HEART_SPLIT.file).dataset
    assert data.quantitative.tolist() == heart.quantitative.tolist()  # the slope too (ADR-072)
    columns = np.flatnonzero(heart.quantitative)
    assert objects(data.X, data.y) == objects(minmax(heart.X, columns), heart.y)
    # Spambase (ADR-088): the same 2102 objects in both files, half of each class of
    # Spambase (4204, 57, 2); the 722 file's values are min–max scaled over the 2102 objects
    raw = load_split_file(SPLITS_FOLDER / SPAMBASE_SPLITS[0].file).dataset
    scaled = load_split_file(SPLITS_FOLDER / SPAMBASE_SPLITS[1].file).dataset
    expected = minmax(raw.X, np.arange(raw.n))
    matched = []
    for start in range(0, scaled.m, 100):  # the file keeps 6 decimals: matched within 1e-6
        rows = scaled.X[start : start + 100]
        gap = np.abs(rows[:, None, :] - expected[None, :, :]).max(axis=2)
        nearest = gap.argmin(axis=1)
        assert gap[np.arange(len(rows)), nearest].max() <= 1e-6
        assert (raw.y[nearest] == scaled.y[start : start + 100]).all()
        matched += nearest.tolist()
    assert len(set(matched)) == raw.m  # one to one
    spambase = load_from_config(DatasetConfig(path="spambase-4204"), ROOT)
    assert raw.class_sizes == tuple(size // 2 for size in spambase.class_sizes)


# ---------------------------------------------------------------- the numbers


def test_the_pinned_numbers(outcome: ComparisonOutcome) -> None:
    assert [r.spec.key for r in outcome.results] == ["German-336", "German-341", "German-367"]
    for result in outcome.results:
        training, test, n = COUNTS[result.spec.key]
        assert (result.training_sizes, result.test_sizes, result.n_features) == (
            training,
            test,
            n,
        )
        assert result.n_quantitative == 7
        assert percent(result.majority_rate) == MAJORITY[result.spec.key]
        found = {
            m.key: (
                percent(m.test.accuracy),
                percent(m.test.macro_recall),
                percent(m.training.accuracy),
            )
            for m in result.methods
        }
        assert found == PINNED[result.spec.key], result.spec.key
        for method in result.methods:
            assert method.test.refusals == 0
            assert method.test.n == test[0]
            assert method.training.n == training[0]


def test_no_method_reaches_the_majority_class_rate(outcome: ComparisonOutcome) -> None:
    for result in outcome.results:
        best = max(m.test.accuracy for m in result.methods)
        assert best < result.majority_rate


def test_the_methods_and_their_tables(outcome: ComparisonOutcome) -> None:
    german_336 = outcome.results[0]
    assert [m.title for m in german_336.methods[:4]] == [
        "SVM",
        "Random Forest",
        "k-NN Euclidean, k = 3",
        "k-NN Euclidean, k = 5",
    ]
    assert {m.key: m.table for m in german_336.methods} == {
        "svm": "Standard classifiers",
        "random-forest": "Standard classifiers",
        **{
            f"knn-{m}-{k}": "k-NN by metric"
            for m in ("euclidean", "chebyshev", "canberra")
            for k in (3, 5)
        },
        "knn-zhuravlyov-3": None,
        "knn-zhuravlyov-5": None,
    }
    features = {m.key: (m.features, m.n_features) for m in german_336.methods}
    assert features["svm"] == ("all", 20)
    assert features["knn-euclidean-3"] == ("quantitative", 7)
    assert features["knn-zhuravlyov-5"] == ("all", 20)
    assert german_336.label == "German · Zhuravlyov split · training 336 (196, 140)"
    with pytest.raises(KeyError):
        german_336.method("logistic-regression")
    config = comparison_config(SPLITS[0])
    assert config.seed == 42
    assert "decimals" not in str(config.local_context.model_dump())  # nothing rounds (ADR-097)
    assert [o.label for o in config.local_context.operators] == [
        "Euclidean",
        "Chebyshev",
        "Canberra",
        "Zhuravlyov",
    ]
    assert len(comparison_config(SPLITS[1]).local_context.operators) == 3


def test_comparison_tables(outcome: ComparisonOutcome) -> None:
    standard, knn, _, results = outcome.tables
    columns = (
        "German · Zhuravlyov split · training 336 (196, 140)",
        "German · Euclidean split · training 341 (173, 168)",
        "German · Chebyshev split · training 367 (190, 177)",
    )
    assert standard.columns == ("Method", *columns)
    tests = {key: {m: v[0] for m, v in methods.items()} for key, methods in PINNED.items()}
    keys = ("German-336", "German-341", "German-367")
    assert standard.rows == tuple(
        (title, *(tests[key][method] for key in keys))
        for method, title in (("svm", "SVM"), ("random-forest", "Random Forest"))
    )
    assert knn.columns == ("Metric", *columns)
    assert knn.rows == tuple(
        (
            title,
            *(
                Joined((tests[key][f"knn-{metric}-3"], tests[key][f"knn-{metric}-5"]))
                for key in keys
            ),
        )
        for metric, title in (
            ("euclidean", "Euclidean"),
            ("chebyshev", "Chebyshev"),
            ("canberra", "Canberra"),
        )
    )
    # printed with two decimals, kept in full
    assert format_cell(knn.rows[1][1], 2) == "54.37 / 56.63"
    assert str(knn.rows[1][1]) == "54.36746987951807 / 56.62650602409639"
    majority = (
        "Majority-class rate of the test sample: 75.90 % (German · Zhuravlyov split · training "
        "336), 79.97 % (German · Euclidean split · training 341), 80.57 % (German · Chebyshev "
        "split · training 367)."
    )
    assert majority in standard.note
    assert majority in knn.note
    assert "random_state = 42" in standard.note
    assert "distances are not rounded" in knn.note
    assert len(results.rows) == 46  # 26 methods, 20 CS-models
    assert results.rows[0][:5] == (
        columns[0],
        "Zhuravlyov",
        "SVM",
        "all (20)",
        "Standard classifiers",
    )
    assert results.rows[8][2:5] == ("k-NN Zhuravlyov, k = 3", "all (20)", None)
    assert standard_classifiers_table([]).rows == (("SVM",), ("Random Forest",))
    assert knn_by_metric_table(outcome.results).rows == knn.rows
    assert results_table(outcome.results[:1]).rows == results.rows[:18]
    assert standard.title == (
        "Standard classifiers: accuracy of SVM and Random Forest on the test samples, %"
    )
    assert (
        knn.title
        == "k-NN by metric: accuracy of the k-NN vote on the test samples, k = 3 / k = 5, %"
    )


def test_the_summary(outcome: ComparisonOutcome) -> None:
    summary = json.loads(outcome.files["summary.json"])
    assert summary["versions"] == library_versions()
    assert summary["settings"]["svm"] == {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
    assert summary["settings"]["random-forest"] == {"n_estimators": 200, "random_state": 42}
    assert summary["settings"]["knn"]["ks"] == [3, 5]
    assert summary["settings"]["standard_classifiers_features"].startswith(
        "Both use every feature of the file"
    )
    split = summary["splits"][0]
    # every method has its own settings (ADR-094): Random Forest's are not SVM's
    settings = {m["key"]: m["settings"] for m in split["methods"]}
    assert settings["svm"] == "SVC, RBF kernel, C = 1.0, gamma = scale"
    assert settings["random-forest"] == "200 trees, random_state = 42"
    assert settings["knn-chebyshev-5"] == (
        "Chebyshev metric, k = 5, on the quantitative features; equal distances go to the "
        "smaller training index"
    )
    assert settings["knn-zhuravlyov-3"].startswith("Zhuravlyov metric, k = 3, on the all features")
    assert split["cs_model"][7]["settings"] == (
        "Zhuravlyov metric on the all features, α = 0.2, odd k = 3 … 41, synthetic features 0, 1, "
        "2 (those that take 0 on a training object left out)"
    )
    assert len(set(settings.values())) == len(settings)
    note = outcome.tables[0].note
    assert note.count("SVC, RBF kernel") == note.count("200 trees") == 1
    assert note.count("Both use every feature of the file") == 1  # the shared facts, once
    assert split["file_sha256"] == FILES[split["file"]]
    assert split["training"] == {"n": 336, "K1": 196, "K2": 140}
    assert split["majority_rate"] == MAJORITY["German-336"]
    svm = split["methods"][0]
    assert svm["test"] == {
        "accuracy": PINNED["German-336"]["svm"][0],
        "balanced_accuracy": PINNED["German-336"]["svm"][1],
        "correct": 497,
        "n": 664,
        "refusals": 0,
    }
    assert svm["training"]["correct"] == 281
    assert summary["settings"]["cs_model"]["alphas"] == [0.1, 0.2]
    assert summary["settings"]["cs_model"]["k"] == "odd k = 3 … 41"
    zhuravlyov = split["cs_model"][6]
    assert zhuravlyov["key"] == "cs-model-zhuravlyov-0.1"
    assert (zhuravlyov["r"], zhuravlyov["left_out_zero"]) == (20, 0)
    assert zhuravlyov["test"]["refusals"] == 21
    assert zhuravlyov["test"]["accuracy_answered"] == 100 * (
        475 / 643
    )  # 475 of the 643 answered, in full


def test_two_classes_are_needed(outcome: ComparisonOutcome) -> None:
    split = load_split_file(SPLITS_FOLDER / SPLITS[1].file)
    data = split.dataset
    labels = np.where(np.arange(data.m) % 7 == 0, 3, data.y)
    three = Dataset(X=data.X, y=labels, feature_types=data.feature_types)
    with pytest.raises(ValueError, match="two classes"):
        compare_split(SPLITS[1], FixedSplit(three, split.training, split.test))
    assert isinstance(outcome.results[0], SplitResult)


# ---------------------------------------------------------------- the committed results


def test_the_checksums_of_the_committed_results() -> None:
    lines = (OUT / CHECKSUMS).read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == [
        "standard-classifiers.csv",
        "standard-classifiers.md",
        "standard-classifiers.tex",
        "knn-by-metric.csv",
        "knn-by-metric.md",
        "knn-by-metric.tex",
        "cs-model.csv",
        "cs-model.md",
        "cs-model.tex",
        "results.csv",
        "results.md",
        "summary.json",
    ]
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((OUT / name).read_bytes()).hexdigest() == digest, name
    assert sorted(p.name for p in OUT.iterdir()) == sorted([*committed_names(), CHECKSUMS])


def test_the_committed_tables_hold_the_pinned_numbers() -> None:
    standard = (OUT / "standard-classifiers.csv").read_text(encoding="utf-8-sig").splitlines()
    assert standard[1:] == [  # the full values (ADR-097)
        "SVM,74.84939759036145,50.682852807283766,61.137440758293835",
        "Random Forest,74.24698795180723,56.449165402124436,59.87361769352291",
    ]
    # the CSV files carry a byte-order mark, so that Excel reads them as UTF-8 (ADR-083)
    for name in ("standard-classifiers.csv", "knn-by-metric.csv", "cs-model.csv", "results.csv"):
        data = (OUT / name).read_bytes()
        assert data.startswith(b"\xef\xbb\xbf"), name
        assert data.count(b"\xef\xbb\xbf") == 1, name
    for name in ("standard-classifiers.md", "standard-classifiers.tex", "summary.json", CHECKSUMS):
        assert not (OUT / name).read_bytes().startswith(b"\xef\xbb\xbf"), name
    knn = (OUT / "knn-by-metric.md").read_text(encoding="utf-8")
    assert "| Chebyshev | 54.37 / 56.63 | 59.03 / 59.48 | 59.72 / 62.24 |" in knn
    tex = (OUT / "standard-classifiers.tex").read_text(encoding="utf-8")
    assert r"\label{tab:standard-classifiers}" in tex
    assert "SVM & 74.85 & 50.68 & 61.14" in tex


def test_a_new_run_reproduces_every_result_byte_for_byte(tmp_path: Path) -> None:
    recorded = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))["versions"]
    if recorded != library_versions():
        pytest.skip(f"the results were written with {recorded}, installed: {library_versions()}")
    files = script().run(tmp_path)
    assert [f.name for f in files] == [*committed_names(), CHECKSUMS]
    for file in files:
        assert file.read_bytes() == (OUT / file.name).read_bytes(), file.name
    check = check_comparison(OUT, splits=SPLITS_FOLDER)
    assert check.passed, check.problems
    assert check.same_versions


def committed_names() -> list[str]:
    lines = (OUT / CHECKSUMS).read_text(encoding="utf-8").splitlines()
    return [line.split("  ")[1] for line in lines]


# ---------------------------------------------------------------- the service


def test_the_project_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENVIRONMENT_VARIABLE, raising=False)
    assert splits_folder(ROOT) == SPLITS_FOLDER
    assert default_output(ROOT) == OUT
    with pytest.raises(DatasetError, match="no datasets folder"):
        splits_folder(tmp_path)
    with pytest.raises(DatasetError, match="no datasets folder"):
        default_output(tmp_path)
    (tmp_path / "datasets").mkdir()
    with pytest.raises(DatasetError, match="no 'splits' folder"):
        splits_folder(tmp_path)
    assert default_output(tmp_path) == tmp_path / "experiments" / "comparison"
    # an installation from source carries no copy; the Windows build does (ADR-081)
    assert service.bundled_splits() is None
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    monkeypatch.setattr(service, "bundled_splits", lambda: bundle)
    assert splits_folder(tmp_path) == bundle
    (tmp_path / "datasets" / "splits").mkdir()
    assert splits_folder(tmp_path) == tmp_path / "datasets" / "splits"  # the project's first


def test_a_missing_library_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def version(name: str) -> str:
        raise service.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(service.metadata, "version", version)
    assert library_versions() == {"numpy": "missing", "scikit-learn": "missing"}


def test_checking_a_folder_without_results(tmp_path: Path) -> None:
    check = check_comparison(tmp_path)
    assert not check.passed
    assert check.problems == (f"{CHECKSUMS}: missing in {tmp_path}",)
    assert check.checked == ()
    table = check_table(check)
    assert table.rows == ((CHECKSUMS, "✗", f"missing in {tmp_path}"),)
    assert check.recorded_versions == {}  # nothing was re-run or read
    assert check.same_versions
    assert table.note.endswith("written with —.")


def test_a_damaged_summary_records_no_versions(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text("[1, 2]", encoding="utf-8")
    assert service._recorded_versions(tmp_path) == {}
    (tmp_path / "summary.json").write_text("{", encoding="utf-8")
    assert service._recorded_versions(tmp_path) == {}


# ---------------------------------------------------------------- csr compare


def test_csr_compare_run_and_check(tmp_path: Path) -> None:
    out = tmp_path / "comparison"
    ran = runner.invoke(app, ["compare", "run", "-o", str(out), "--splits", str(SPLITS_FOLDER)])
    assert ran.exit_code == 0, ran.output
    assert "| SVM | 74.85 | 50.68 | 61.14 |" in ran.output
    assert "| Canberra | 57.08 / 60.09 | 54.63 / 56.75 | 58.61 / 60.03 |" in ran.output
    assert "| Zhuravlyov | 71.54 / 68.07 | — | — |" in ran.output
    assert sorted(p.name for p in out.iterdir()) == sorted([*committed_names(), CHECKSUMS])
    checked = runner.invoke(
        app, ["compare", "check", "-o", str(out), "--splits", str(SPLITS_FOLDER)]
    )
    assert checked.exit_code == 0, checked.output
    assert "✓ standard-classifiers.csv" in checked.output
    assert "comparison check passed" in checked.output

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    summary["versions"]["scikit-learn"] = "0.0"
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    failed = runner.invoke(
        app, ["compare", "check", "-o", str(out), "--splits", str(SPLITS_FOLDER)]
    )
    assert failed.exit_code == EXIT_FAILED
    assert "✗ summary.json" in failed.output
    assert "summary.json: does not match checksums.sha256" in failed.output
    assert "written with numpy" in failed.output
    assert "scikit-learn 0.0; installed:" in failed.output
    assert "comparison check FAILED" in failed.output


def test_csr_compare_reports_missing_split_files(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["compare", "run", "-o", str(tmp_path), "--splits", str(tmp_path / "none")]
    )
    assert result.exit_code == EXIT_USAGE
    assert "no folder of split files" in result.output
    result = runner.invoke(
        app, ["compare", "check", "-o", str(tmp_path), "--splits", str(tmp_path / "none")]
    )
    assert result.exit_code == EXIT_FAILED  # no checksums file: nothing is re-run
    assert f"{CHECKSUMS}: missing" in result.output
    (tmp_path / CHECKSUMS).write_text("", encoding="utf-8")
    result = runner.invoke(
        app, ["compare", "check", "-o", str(tmp_path), "--splits", str(tmp_path / "none")]
    )
    assert result.exit_code == EXIT_USAGE  # the new run cannot read the split files
    assert "no folder of split files" in result.output


def test_csr_compare_run_of_one_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "spambase"
    # the key of the earlier versions still names the split (ADR-090)
    ran = runner.invoke(
        app,
        ["compare", "run", "--split", "601", "-o", str(out), "--splits", str(SPLITS_FOLDER)],
    )
    assert ran.exit_code == 0, ran.output
    assert "Spambase · Euclidean split · training 601: Spambase (2102, 57, 2)" in ran.output
    assert sorted(p.name for p in out.iterdir()) == [
        CHECKSUMS,
        "results.csv",
        "results.md",
        "summary.json",
    ]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    (split,) = summary["splits"]
    assert (split["key"], split["label"]) == (
        "Spambase-601",
        "Spambase · Euclidean split · training 601 (361, 240)",
    )
    assert len(split["methods"]) == 8
    assert len(split["cs_model"]) == 6
    checked = runner.invoke(
        app, ["compare", "check", "-o", str(out), "--splits", str(SPLITS_FOLDER)]
    )
    assert checked.exit_code == 0, checked.output
    assert "Spambase · Euclidean split · training 601" in checked.output
    # one split is never written to experiments/comparison, and needs a folder
    monkeypatch.chdir(ROOT)
    for arguments in (["--split", "601"], ["--split", "601", "-o", str(OUT)]):
        refused = runner.invoke(app, ["compare", "run", *arguments])
        assert refused.exit_code == EXIT_USAGE, refused.output
        assert "experiments/comparison holds German's three splits only" in refused.output
    unknown = runner.invoke(app, ["compare", "run", "--split", "999", "-o", str(tmp_path / "x")])
    assert unknown.exit_code == EXIT_USAGE
    assert "unknown split '999'" in unknown.output


def test_a_check_reads_the_keys_of_the_earlier_versions(tmp_path: Path) -> None:
    assert service.recorded_keys(tmp_path) == COMPARISON_SPLITS
    (tmp_path / "summary.json").write_text('{"splits": [{"key": "341"}]}', encoding="utf-8")
    assert service.recorded_keys(tmp_path) == ("341",)
    outcome = run_comparison(SPLITS_FOLDER, keys=service.recorded_keys(tmp_path))
    assert [r.spec.key for r in outcome.results] == ["German-341"]
    assert [t.key for t in outcome.tables] == ["results"]


def test_the_documentation_shows_the_committed_tables() -> None:
    page = (ROOT / "docs" / "comparison.md").read_text(encoding="utf-8")
    for name in ("standard-classifiers.md", "knn-by-metric.md", "cs-model.md"):
        lines = (OUT / name).read_text(encoding="utf-8").splitlines()
        rows = [line for line in lines if line.startswith("|")]
        assert len(rows) >= 4
        assert "\n".join(rows) in page, name


# ---------------------------------------------------------------- the CS-model (ADR-080)


def test_the_cs_model_pinned_numbers(outcome: ComparisonOutcome) -> None:
    for result in outcome.results:
        found = {
            c.key: (
                percent(c.test.accuracy),
                percent(c.test.macro_recall),
                percent(c.training.accuracy),
                c.test.refusals,
            )
            for c in result.cs_model
            if c.test is not None and c.training is not None
        }
        assert found == CS_MODEL[result.spec.key], result.spec.key
        for model in result.cs_model:
            # k = 3 … 41: 20 synthetic features, none takes 0 on a training object (ADR-070)
            assert (model.r, model.left_out_zero, model.undefined) == (20, 0, "")
            assert model.tuplam
            assert model.training is not None
            assert model.training.n == result.training_sizes[0]
    zhuravlyov = outcome.results[0].cs_model[6]
    assert zhuravlyov.title == "CS-model Zhuravlyov, α = 0.1"
    assert (zhuravlyov.features, zhuravlyov.n_features) == ("all", 20)
    assert zhuravlyov.tuplam == ("ρ·41", "ρ·3", "ρ·5", "ρ·15", "ρ·13")
    assert outcome.results[1].cs_model[0].n_features == 7


def test_the_cs_model_settings() -> None:
    assert ALPHAS == (0.1, 0.2)
    assert cs_model_metrics(SPLITS[0]) == ("euclidean", "chebyshev", "canberra", "zhuravlyov")
    assert cs_model_metrics(SPLITS[2]) == ("euclidean", "chebyshev", "canberra")
    config = cs_model_config("canberra", 0.2, all_features=False)
    (operator,) = config.local_context.operators
    assert (operator.metric.name, operator.features) == ("canberra", "quantitative")
    assert operator.normalizer is not None
    assert operator.normalizer.name == "minmax"
    assert config.admissible_k.name == "range"
    assert config.synthetic_features.zero_value
    assert config.additional_features.alpha == 0.2
    assert active_deviations(config) == []  # no ⚠ switch is on
    assert cs_model_config("zhuravlyov", 0.1, all_features=True).local_context.operators[
        0
    ].features == ("all")


def test_the_cs_model_table(outcome: ComparisonOutcome) -> None:
    table = outcome.tables[2]
    assert table.key == "cs-model"
    assert table.title.startswith("CS-model on the same samples")
    keys = ("German-336", "German-341", "German-367")

    def cell(key: str, metric: str) -> Joined | None:
        found = [CS_MODEL[key].get(f"cs-model-{metric}-{a}") for a in (0.1, 0.2)]
        return None if found[0] is None else Joined(tuple(v[0] for v in found if v))

    assert table.rows == tuple(
        (title, *(cell(key, metric) for key in keys))
        for metric, title in (
            ("euclidean", "Euclidean"),
            ("chebyshev", "Chebyshev"),
            ("canberra", "Canberra"),
            ("zhuravlyov", "Zhuravlyov"),
        )
    )
    assert [format_cell(c, 2) for c in table.rows[1][1:]] == [
        "31.02 / 31.02",
        "32.02 / 33.84",
        "68.72 / 77.41",
    ]
    assert "Refusals count as errors (Definition 3)" in table.note


def test_no_cs_model_reaches_the_majority_class_rate(outcome: ComparisonOutcome) -> None:
    for result in outcome.results:
        best = max(c.test.accuracy for c in result.cs_model if c.test is not None)
        assert best < result.majority_rate
        # near chance on both classes: the balanced accuracy stays below 57 %
        assert max(c.test.macro_recall for c in result.cs_model if c.test is not None) < 0.57


def test_an_undefined_cs_model_is_reported(
    outcome: ComparisonOutcome, monkeypatch: pytest.MonkeyPatch
) -> None:
    from context_synthetic_recognition.comparison import cs_model as module

    def undefined(*args: object) -> None:
        raise ModelUndefinedError("no admissible k")

    monkeypatch.setattr(module, "fit_model", undefined)
    split = load_split_file(SPLITS_FOLDER / SPLITS[1].file)
    models = run_cs_model(SPLITS[1], split)
    assert len(models) == 6
    assert {m.undefined for m in models} == {"no admissible k"}
    assert all(m.test is None and m.r is None for m in models)
    result = replace(outcome.results[1], cs_model=models)
    assert cs_model_table([result]).rows[0] == ("Euclidean", Joined((None, None)))
    assert format_cell(cs_model_table([result]).rows[0][1]) == "— / —"
    row = results_table([result]).rows[8]
    assert row[2] == "CS-model Euclidean, α = 0.1"
    assert row[12:] == (None,) * 7
    data = summary_data([result], versions={}, inputs={SPLITS[1].file: "x"})
    assert data["splits"][0]["cs_model"][0] == {
        "key": "cs-model-euclidean-0.1",
        "title": "CS-model Euclidean, α = 0.1",
        "settings": models[0].settings,
        "undefined": "no admissible k",
    }
    assert models[0].settings.startswith("Euclidean metric on the quantitative features, α = 0.1")
