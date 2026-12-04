"""Exact values (ADR-097): no computed value is rounded, and the arithmetic does not depend on how
the arrays are passed.

- A distance is the same IEEE-754 double whether the feature subset arrives as a copy, a slice of
  a larger array, in Fortran order or reversed twice, and whatever the number of rows computed at
  once: every sum over features adds feature by feature in feature order.
- A guard reads the source: nothing outside the interface rounds, truncates, clips or snaps a
  value; the few calls that look alike are listed with the reason they are no rounding.
- A configuration or a run folder of an earlier version, with the keys that rounded distances and
  scores, still loads — the keys are ignored with one warning.
"""

import ast
import logging
from pathlib import Path

import numpy as np
import pytest
import yaml

from context_synthetic_recognition.config import ExperimentConfig, LocalContextConfig, plugin
from context_synthetic_recognition.config.models import OperatorConfig
from context_synthetic_recognition.core.arrays import ordered_sum
from context_synthetic_recognition.core.local_context.metrics import METRICS, traits_of
from context_synthetic_recognition.core.local_context.normalizers import NORMALIZERS
from context_synthetic_recognition.core.local_context.operators import resolve_operators
from context_synthetic_recognition.core.synthetic_features.psi import fit_psi
from context_synthetic_recognition.data import Dataset
from context_synthetic_recognition.services.manifest import read_manifest
from context_synthetic_recognition.services.runner import run_experiment, save_run
from context_synthetic_recognition.services.runs import read_run

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "context_synthetic_recognition"
RESULT_SCRIPTS = (ROOT / "scripts" / "run_experiments.py", ROOT / "scripts" / "run_comparison.py")
"""The scripts that write the results kept in the repository."""

# ---------------------------------------------------------------- the same doubles in any layout


def _layouts(Z: np.ndarray) -> list[np.ndarray]:
    """The same values as a copy, a slice of a wider array, in Fortran order and reversed twice."""
    wide = np.empty((Z.shape[0], 2 * Z.shape[1] + 3))
    wide[:, 1 : 2 * Z.shape[1] + 1 : 2] = Z
    wide[:, 0] = wide[:, -1] = np.nan  # neighbours in memory that must never be read
    return [
        np.ascontiguousarray(Z),
        wide[:, 1 : 2 * Z.shape[1] + 1 : 2],  # a strided view
        np.asfortranarray(Z),
        Z[::-1, ::-1][::-1, ::-1],  # negative strides
    ]


def _data(seed: int, rows: int, mask: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.random((rows, mask.size))
    Z[:, ~mask] = rng.integers(0, 3, size=(rows, int((~mask).sum())))
    return Z


@pytest.mark.parametrize("name", METRICS.names())
def test_every_metric_gives_the_same_doubles_in_any_layout(name: str) -> None:
    metric = METRICS.get(name)
    traits = traits_of(metric)
    n = 23  # more features than numpy's pairwise sum adds one by one
    mask = {
        "any": np.arange(n) % 3 != 1,
        "quantitative": np.ones(n, dtype=bool),
        "nominal": np.zeros(n, dtype=bool),
    }[traits.domain]
    A, B = _data(1, 7, mask), _data(2, 11, mask)
    params = METRICS.make_params(name, {})
    state = params if traits.fit is None else traits.fit(B, mask, params)
    expected = metric(A, B, mask, state)
    for a in _layouts(A):
        for b in _layouts(B):
            fitted = state if traits.fit is None else traits.fit(b, mask, params)
            assert np.array_equal(metric(a, b, mask, fitted), expected), name
    # one target row at a time gives the same doubles as all of them at once
    one_by_one = np.vstack([metric(A[i : i + 1], B, mask, state) for i in range(A.shape[0])])
    assert np.array_equal(one_by_one, expected), name


@pytest.mark.parametrize("metric", ["zhuravlyov", "euclidean", "cosine", "mahalanobis"])
def test_an_operator_on_a_feature_subset_passed_as_a_slice_or_a_copy(metric: str) -> None:
    names = tuple(f"x{j}" for j in range(12))
    quantitative = np.ones(12, dtype=bool)
    chosen = ("x1", "x4", "x5", "x9", "x10", "x11")
    config = LocalContextConfig(
        operators=(OperatorConfig(label="ρ*", metric=plugin(metric), features=chosen),)
    )
    (operator,), _ = resolve_operators(config, names, quantitative)
    Z = _data(3, 15, quantitative)
    fitted = operator.fit(Z)
    whole = fitted.distances(Z, Z)
    subset = Z[:, operator.features]
    alone = resolve_operators(
        LocalContextConfig(operators=(OperatorConfig(label="ρ*", metric=plugin(metric)),)),
        chosen,
        np.ones(len(chosen), dtype=bool),
    )[0][0].fit(subset)
    for layout in _layouts(subset):  # the subset itself, given as the whole table
        assert np.array_equal(alone.distances(layout, layout), whole), metric
    for layout in _layouts(Z):  # the whole table in any layout, the operator picks the subset
        assert np.array_equal(fitted.distances(layout, layout), whole), metric


@pytest.mark.parametrize("name", ["z-score", "unit-length"])
def test_a_normalizer_sums_in_order_so_other_features_change_nothing(name: str) -> None:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 9)) * 1e3
    alone = NORMALIZERS.get(name)(X[:, :1], np.ones(1, dtype=bool), None)
    together = NORMALIZERS.get(name)(X, np.ones(9, dtype=bool), None)
    if name == "z-score":  # the statistics of x₁ do not depend on the features beside it
        assert alone.offset[0] == together.offset[0] == ordered_sum(X[:, 0]) / 200
        assert alone.scale[0] == together.scale[0]
    for layout in _layouts(X):
        assert np.array_equal(together.transform(layout), together.transform(X))


def test_a_new_object_alone_or_among_others_gets_the_same_distances(
    heart270: Dataset,
) -> None:
    psi = fit_psi(heart270.subset(np.arange(200)), ExperimentConfig())
    new = heart270.X[200:]
    together = psi.represent(new)
    for i in (0, 17, 69):
        alone = psi.represent(new[i])
        for operator in range(len(psi.operators)):
            assert np.array_equal(alone.distances[operator][0], together.distances[operator][i])
        assert np.array_equal(alone.values[0], together.values[i])


def test_ordered_sum_adds_slice_by_slice() -> None:
    values = np.array([1e16, 1.0, -1e16, 1.0])  # the order decides the result
    assert ordered_sum(values) == ((1e16 + 1.0) - 1e16) + 1.0
    rows = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]])
    assert ordered_sum(rows, axis=1).tolist() == [0.1 + 0.2, 0.2 + 0.3, 0.3 + 0.4]
    assert ordered_sum(rows, axis=0).tolist() == [(0.1 + 0.2) + 0.3, (0.2 + 0.3) + 0.4]


# ---------------------------------------------------------------- the guard over the source

ROUNDING_CALLS = frozenset(
    {
        "round",
        "around",
        "rint",
        "fix",
        "trunc",
        "floor",
        "ceil",
        "clip",
        "quantize",
        "isclose",
        "allclose",
        "finfo",
        "nextafter",
        "spacing",
    }
)
"""Calls that round, truncate, clip or snap a value, or compare to a tolerance."""

NOT_ROUNDING = {
    ("core/model.py", "round(time.perf_counter() - started, 3)"): "a timing in seconds",
    ("core/synthetic_features/psi.py", "round(time.perf_counter() - started, 3)"): "a timing",
    ("evaluation/protocols.py", "round(time.perf_counter() - started, 3)"): "a timing",
    ("services/runner.py", "round(time.perf_counter() - started, 3)"): "a timing",
    ("services/runner.py", "round(time.perf_counter() - began, 3)"): "a timing",
    (
        "evaluation/protocols.py",
        "round(chosen.test_size * members.size)",
    ): "the number of hold-out objects of a class, a whole number by nature",
    (
        "services/designs.py",
        "math.floor(size * fraction + 0.5)",
    ): "the number of training objects of a size-curve case, a whole number by nature",
    (
        "core/local_context/metrics.py",
        "np.finfo(np.float64)",
    ): "the numerical rank of the Mahalanobis covariance: which directions exist, no value",
}
"""Calls the guard finds that round no computed value, with the reason (ADR-097)."""


def _calls(path: Path) -> list[tuple[str, int]]:
    text = path.read_text(encoding="utf-8")
    found = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        name = (
            function.id
            if isinstance(function, ast.Name)
            else function.attr
            if isinstance(function, ast.Attribute)
            else None
        )
        if name in ROUNDING_CALLS:
            found.append((ast.get_source_segment(text, node) or "", node.lineno))
    return found


def _epsilons(path: Path) -> list[tuple[str, int]]:
    """Comparisons with a tiny constant — a tolerance inside a computation."""
    text = path.read_text(encoding="utf-8")
    return [
        (ast.get_source_segment(text, node) or "", node.lineno)
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Compare)
        and any(
            isinstance(c, ast.Constant) and isinstance(c.value, float) and 0 < abs(c.value) < 1e-6
            for c in ast.walk(node)
        )
    ]


def _computing_modules() -> list[Path]:
    """Every module but the interface (the GUI shows numbers and computes nothing), and the
    scripts that write the committed results."""
    package = [
        p for p in sorted(PACKAGE.rglob("*.py")) if "gui" not in p.relative_to(PACKAGE).parts
    ]
    return [*package, *RESULT_SCRIPTS]


def _name(path: Path) -> str:
    return (
        path.relative_to(PACKAGE).as_posix()
        if PACKAGE in path.parents
        else path.relative_to(ROOT).as_posix()
    )


def test_no_computed_value_is_rounded() -> None:
    found: dict[tuple[str, str], int] = {}
    problems = []
    for path in _computing_modules():
        rel = _name(path)
        for call, line in _calls(path):
            if (rel, call) in NOT_ROUNDING:
                found[(rel, call)] = line
            else:
                problems.append(f"{rel}:{line}: {call}")
        problems += [f"{rel}:{line}: a tolerance in {text}" for text, line in _epsilons(path)]
    assert not problems, "rounding in a computation (ADR-097):\n" + "\n".join(problems)
    assert set(found) == set(NOT_ROUNDING)  # the list holds nothing that is gone


def test_the_removed_settings_are_named_only_where_they_are_ignored() -> None:
    named = [
        p.relative_to(PACKAGE).as_posix()
        for p in sorted(PACKAGE.rglob("*.py"))
        if "distance_decimals" in p.read_text(encoding="utf-8")
        or "score_decimals" in p.read_text(encoding="utf-8")
    ]
    assert named == ["config/models.py"]


def test_the_guard_finds_rounding(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "import numpy as np\n"
        "def f(d):\n"
        "    if abs(d - 1) < 1e-12:\n"
        "        return np.round(d, 10)\n"
        "    return round(d, 2) + np.clip(d, 0, 1) + np.isclose(d, 0)\n",
        encoding="utf-8",
    )
    assert sorted(call for call, _ in _calls(sample)) == [
        "np.clip(d, 0, 1)",
        "np.isclose(d, 0)",
        "np.round(d, 10)",
        "round(d, 2)",
    ]
    assert [text for text, _ in _epsilons(sample)] == ["abs(d - 1) < 1e-12"]


# ---------------------------------------------------------------- earlier versions still load


def test_a_run_folder_of_an_earlier_version_loads_with_one_warning(
    experiment: Dataset, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = ExperimentConfig(
        evaluation=ExperimentConfig().evaluation.model_copy(update={"protocols": ()})
    )
    folder = save_run(run_experiment(experiment, config), tmp_path)
    manifest = folder / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data["config"]["rips"]["distance_decimals"] = 10
    data["config"]["local_context"]["distance_decimals"] = 10
    data["config"]["evaluation"]["score_decimals"] = 10
    manifest.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        loaded = read_manifest(folder)
    assert loaded.config == config
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "ADR-097" in warnings[0].getMessage()
    assert read_run(folder).manifest.config == config
