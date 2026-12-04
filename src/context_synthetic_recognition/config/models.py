"""Typed experiment configuration (pydantic v2).

One :class:`ExperimentConfig` describes a run completely. Unknown keys are errors and instances
are immutable. The sections follow the method of the article: the local contexts, the admissible
values of k, the synthetic features Ψ(r), the additional features D(t) of the hierarchical
agglomerative algorithm, the meta-algorithm and the evaluation. :mod:`.presets` holds the named
presets and the settings that deviate from the article.

Pluggable components are :class:`PluginSpec` values (registry name + parameters). Their
parameters are validated by the component's own parameter type when the pipeline resolves them.

No setting rounds a computed value (ADR-097). The keys that did so in earlier versions —
:data:`REMOVED_KEYS` — are still accepted in a file or a run folder: they are ignored, with one
warning.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
"""Version of the configuration format."""

REMOVED_KEYS: dict[str, tuple[str, ...]] = {
    "rips": ("distance_decimals",),
    "local_context": ("distance_decimals",),
    "evaluation": ("score_decimals",),
}
"""Keys of earlier versions, by section, that rounded distances and scores (removed, ADR-097)."""


def _without_removed(data: dict[str, Any], keys: tuple[str, ...], prefix: str) -> list[str]:
    """Drop ``keys`` from ``data`` in place; return the dotted names of those it had."""
    found = [key for key in keys if key in data]
    for key in found:
        del data[key]
    return [f"{prefix}{key}" for key in found]


def warn_removed_keys(names: list[str]) -> None:
    """The one warning about ignored keys of earlier versions (ADR-097)."""
    logger.warning(
        "configuration keys of an earlier version ignored: values are no longer rounded (ADR-097)",
        extra={"keys": names},
    )


class ConfigModel(BaseModel):
    """Base of all configuration models: strict keys, immutable, field docs as descriptions."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        use_attribute_docstrings=True,
    )


class PluginSpec(ConfigModel):
    """A pluggable component chosen by registry name, with its parameters.

    In YAML a bare name is accepted as shorthand: ``normalizer: minmax``.
    """

    name: str = Field(min_length=1)
    """Registry name (case-insensitive; ``_`` and spaces count as ``-``)."""
    params: dict[str, JsonValue] = Field(default_factory=dict)
    """Keyword parameters, validated by the component's parameter type when it is resolved."""

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_name(cls, value: Any) -> Any:
        return {"name": value} if isinstance(value, str) else value


def plugin(name: str, **params: JsonValue) -> PluginSpec:
    """Shorthand constructor: ``plugin("sigmoid")``."""
    return PluginSpec(name=name, params=params)


class ClassMeans(StrEnum):
    """The class means M₁, M₂ that θ and γ are measured from.

    Step 3 of the agglomerative algorithm.
    """

    FINAL = "final"
    """The article: M₁ = Σbₜ/|K1| and M₂ = Σbₜ/|K2| over all objects."""
    RUNNING = "running"
    """⚠ Deviates from the article: |bₜ − M| uses the running partial class sum up to row t
    divided by |Kᵢ|."""


class DatasetConfig(ConfigModel):
    """Where the data comes from and how to read it."""

    path: str | None = None
    """A dataset file (relative paths: against the configuration file's folder), a dataset of the
    project's ``datasets`` folder by id or name (``heart-disease-270``), ``builtin:<name>``, or
    ``None`` for the default dataset (``datasets/default.dat``; ADR-035)."""
    format: Literal["auto", "cs-workbook", "extended", "csv", "xlsx", "parquet"] = "auto"
    """``auto`` picks the loader from the file extension and content."""
    sheet: str | None = None
    """Sheet name for Excel files (the experiment workbook uses ``Dataset``)."""
    class_column: str | None = None
    """Column holding the class label (tabular formats)."""
    id_column: str | None = None
    """Optional column of object ids."""
    feature_types: dict[str, Literal["quantitative", "nominal"]] | None = None
    """Feature name → type (set I or J); overrides types stored in the file."""
    missing_values: Literal["error"] = "error"
    """Policy for missing values; only ``error`` for now (ADR-015)."""


class RIPSConfig(ConfigModel):
    """R-IPS: forming the precedent base for training and testing (the first stage)."""

    metric: PluginSpec = Field(default_factory=lambda: plugin("zhuravlyov"))
    """Proximity measure ρ of the hyperspheres (Zhuravlyov metric by default)."""
    normalizer: PluginSpec = Field(default_factory=lambda: plugin("minmax"))
    """Normalization of the quantitative features, fitted on E₁ = E₀ ∖ T."""
    features: Literal["all", "quantitative", "nominal"] | tuple[str, ...] = "all"
    """The features ρ is applied to: ``all`` (I ∪ J), ``quantitative`` (I), ``nominal`` (J) or
    explicit feature names."""
    training: Literal["remaining", "moved"] = "remaining"
    """The training sample: the objects left in E₁ (``remaining``) or ⚠ the moved set D
    (``moved``); the rest of E₀ is the test sample."""
    keep_blocked_cover: bool = False
    """⚠ Blocked objects keep covering other objects with |r(S)| (off: the article's text, where
    blocking makes r(S) negative)."""
    test_sample: tuple[str, ...] = ()
    """T: object ids held out before R-IPS (E₁ = E₀ ∖ T); empty by default."""

    @model_validator(mode="before")
    @classmethod
    def _ignore_removed_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            found = _without_removed(data, REMOVED_KEYS["rips"], "rips.")
            if found:
                warn_removed_keys(found)
        return data

    @field_validator("test_sample")
    @classmethod
    def _test_sample_is_a_set(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("the test sample must not repeat an object")
        return value


class OperatorConfig(ConfigModel):
    """A base operator of Ψ: a metric applied to a feature subset (the variants of Ψ)."""

    label: str = Field(min_length=1)
    """Display name, e.g. ``ρ``, ``ρ_I``, ``ρ_J``; used in synthetic-feature names."""
    metric: PluginSpec = Field(default_factory=lambda: plugin("zhuravlyov"))
    """Distance on the selected features (Zhuravlyov metric by default)."""
    features: Literal["all", "quantitative", "nominal"] | tuple[str, ...] = "all"
    """``all`` (I ∪ J), ``quantitative`` (I), ``nominal`` (J) or explicit feature names."""
    normalizer: PluginSpec | None = None
    """The operator's own normalization (e.g. ``none`` for the Euclidean metric on the raw
    quantitative features); ``None``: the local contexts' normalizer."""

    @field_validator("features")
    @classmethod
    def _explicit_subset_is_a_set(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if isinstance(value, tuple):
            if not value:
                raise ValueError("an explicit feature subset must not be empty")
            if len(set(value)) != len(value):
                raise ValueError("an explicit feature subset must not repeat a feature")
        return value


def _default_operators() -> tuple[OperatorConfig, ...]:
    return (
        OperatorConfig(label="ρ", features="all"),
        OperatorConfig(label="ρ_I", features="quantitative"),
        OperatorConfig(label="ρ_J", features="nominal"),
    )


class LocalContextConfig(ConfigModel):
    """Local contexts Ψ_ρ,k: normalization, base operators, distances and neighbour order."""

    normalizer: PluginSpec = Field(default_factory=lambda: plugin("minmax"))
    """Normalization of the quantitative features, fitted on the training objects only:
    min–max to [0; 1] by default."""
    operators: tuple[OperatorConfig, ...] = Field(default_factory=_default_operators, min_length=1)
    """Base operators; one synthetic feature per (operator, admissible k)."""
    tie_break: Literal["smaller-index"] = "smaller-index"
    """Equal distances (equal IEEE-754 doubles — distances are never rounded, ADR-097): the
    neighbour with the smaller original index comes first."""
    skip_empty_operators: bool = True
    """Drop (with a warning) operators whose feature subset is empty for the dataset (ADR-007)."""

    @model_validator(mode="before")
    @classmethod
    def _ignore_removed_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            found = _without_removed(data, REMOVED_KEYS["local_context"], "local_context.")
            if found:
                warn_removed_keys(found)
        return data

    @field_validator("operators")
    @classmethod
    def _labels_are_unique(cls, value: tuple[OperatorConfig, ...]) -> tuple[OperatorConfig, ...]:
        labels = [operator.label for operator in value]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(f"operator labels must be unique (repeated: {', '.join(duplicates)})")
        return value


class SyntheticFeaturesConfig(ConfigModel):
    """Synthetic features Ψ(r) and their informativeness (formulas (1)–(6))."""

    encoder: PluginSpec = Field(default_factory=lambda: plugin("formula-5"))
    """The binary synthetic feature a ∈ {1, 2} by formula (5), from the classes of the
    neighbours only."""
    informativeness: PluginSpec = Field(default_factory=lambda: plugin("formula-4"))
    """Informativeness ω by formula (4), used by the contributions (6) and by Step 2 of the
    agglomerative algorithm."""
    skip_constant: bool = False
    """Drop synthetic features that take one value on every training object (η = 0, no
    information, yet ω can be 1 at large k). Off by default (ADR-030)."""
    original_features: Literal["nominal"] | tuple[str, ...] = ()
    """Original nominal features combined with the synthetic ones: ``nominal`` (all of set J)
    or feature names. Each acts as a feature of Ψ(r) whose gradations are its codes (formulas
    (1)–(4) and (6)); quantitative features are not admitted (ADR-065). Empty: none."""
    zero_value: bool = False
    """The values {0, 1, 2} of the article's experiments: a training object takes 0 where the
    classes are indistinguishable at its gradation (f_k(μ) = 0.5), and every feature that takes 0
    is left out, so the rest stay in {1, 2} (ADR-064). Off: formula (5) alone."""


class AdditionalFeaturesConfig(ConfigModel):
    """Additional features D(t): the hierarchical agglomerative algorithm, Steps 1–5."""

    alpha: float = Field(0.3, gt=0.0, lt=1.0)
    """α — the margin regularization parameter, 0 < α < 1."""
    delta: float = Field(0.1, gt=0.0, lt=0.5)
    """δ — threshold for θ/γ, 0 < δ < 0.5."""
    kappa: int = Field(5, ge=2)
    """ϰ — maximum |TUPLAM| (the article asks ϰ ≤ n − 1; not clamped, see ADR-008)."""
    cr1: float = Field(10.0, gt=0.0)
    """Initial value of the criterion in Step 3; a candidate is chosen only if θ/γ < cr1."""
    majorizing_function: PluginSpec = Field(default_factory=lambda: plugin("sigmoid"))
    """Majorizing function φ; b ← b ± α·φ(−b) (+ for K1, − for K2)."""
    class_means: ClassMeans = ClassMeans.FINAL
    """Class means of θ and γ: ``final`` (the article) or ``running`` (⚠ deviates)."""
    majorizing_passes: Literal[1, 2] = 1
    """Applications of the majorizing function in Step 4: 1 (the article) or 2 (⚠ deviates)."""


class MetaAlgorithmConfig(ConfigModel):
    """Meta-algorithm, Steps 1–5."""

    decision_rule: PluginSpec = Field(default_factory=lambda: plugin("step-4"))
    """K1 if |B1|/|K1| > |B2|/|K2|, K2 if <, 0 (refusal) if equal."""


class EvaluationConfig(ConfigModel):
    """Evaluation protocols, baselines and metric conventions."""

    protocols: tuple[PluginSpec, ...] = Field(
        default_factory=lambda: (plugin("resubstitution"), plugin("leave-one-out"))
    )
    """Resubstitution (Definition 2) and leave-one-out with the whole pipeline re-fitted."""
    baselines: tuple[PluginSpec, ...] = Field(default_factory=lambda: (plugin("knn-vote"),))
    """Plain k-NN majority vote per operator and k."""
    positive_class: int | str = 1
    """Label of the positive class for the confusion matrix, precision/recall and ROC."""

    @model_validator(mode="before")
    @classmethod
    def _ignore_removed_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            found = _without_removed(data, REMOVED_KEYS["evaluation"], "evaluation.")
            if found:
                warn_removed_keys(found)
        return data


class OutputConfig(ConfigModel):
    """Where runs are written."""

    runs_dir: str = "runs"
    """Each run gets ``<runs_dir>/<YYYYMMDD_HHMMSS>_<config hash>/`` with its manifest."""


class ExperimentConfig(ConfigModel):
    """Complete description of one experiment."""

    schema_version: Literal[2] = 2
    """Version of this configuration format."""
    name: str = "cs-model"
    """Short name of the experiment."""
    description: str = ""
    """Free text."""
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    rips: RIPSConfig = Field(default_factory=RIPSConfig)
    local_context: LocalContextConfig = Field(default_factory=LocalContextConfig)
    admissible_k: PluginSpec = Field(default_factory=lambda: plugin("min-class"))
    """Admissible values of k (K̂) from the training class sizes: odd k = 3 … min(|K1|, |K2|)."""
    synthetic_features: SyntheticFeaturesConfig = Field(default_factory=SyntheticFeaturesConfig)
    additional_features: AdditionalFeaturesConfig = Field(default_factory=AdditionalFeaturesConfig)
    meta_algorithm: MetaAlgorithmConfig = Field(default_factory=MetaAlgorithmConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    seed: int = Field(42, ge=0)
    """Seed of every random choice (splits of randomised protocols)."""
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="before")
    @classmethod
    def _ignore_removed_keys(cls, data: Any) -> Any:
        """Drop the keys of :data:`REMOVED_KEYS` from every section, with one warning."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        found: list[str] = []
        for section, keys in REMOVED_KEYS.items():
            part = data.get(section)
            if isinstance(part, dict):
                part = dict(part)
                found += _without_removed(part, keys, f"{section}.")
                data[section] = part
        if found:
            warn_removed_keys(found)
        return data
