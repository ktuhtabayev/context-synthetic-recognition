"""The ``csr`` command.

Commands: ``config`` (show, init, check), ``data`` (list, check, info), ``compare`` (run,
check, predict: the comparison with standard classifiers on the article's training and test
samples, and their blind predictions), ``fit`` (the CS-model: Ψ(r), the agglomerative algorithm
and the meta-dataset), ``classify`` (an object
through the meta-algorithm, step by step), ``run`` (fit and evaluate under every configured
protocol, write a run folder, optionally export it), ``export`` (a run folder as Excel mirror,
tables, figures and report), ``validate`` (the package against the Excel experiment and the check
workbooks) and ``gui`` (the desktop application).
"""

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from context_synthetic_recognition import __version__
from context_synthetic_recognition.comparison import COMPARISON_SPLITS
from context_synthetic_recognition.comparison.tables import DECIMALS as COMPARISON_DECIMALS
from context_synthetic_recognition.config import (
    ConfigFormat,
    ExperimentConfig,
    PresetName,
    active_deviations,
    config_hash,
    dumps,
    load_config,
    matching_preset,
    preset,
    save_config,
)
from context_synthetic_recognition.core.arrays import IntArray
from context_synthetic_recognition.core.local_context.admissible_k import AdmissibleK
from context_synthetic_recognition.core.meta_algorithm.algorithm import REFUSAL
from context_synthetic_recognition.core.model import Classification, CSModel, fit_model
from context_synthetic_recognition.data import (
    DATASETS,
    LOADERS,
    Dataset,
    detect_format,
    load_dataset,
    load_from_config,
)
from context_synthetic_recognition.data.catalog import project_catalog, resolve_dataset
from context_synthetic_recognition.errors import ConfigError, CSRError, DatasetError
from context_synthetic_recognition.export import (
    ALL,
    EXPORTERS,
    ExportOptions,
    export_result,
    resolve_formats,
)
from context_synthetic_recognition.export.run import AUTO_SENSITIVITY_OBJECTS
from context_synthetic_recognition.export.text import markdown_table, write_csv
from context_synthetic_recognition.gui import GUI_EXTRA_HINT
from context_synthetic_recognition.log import configure_logging
from context_synthetic_recognition.notation import (
    additional_name,
    class_name,
    subscript,
    synthetic_name,
)
from context_synthetic_recognition.services.classifier_parts import predictions_csv
from context_synthetic_recognition.services.comparison import (
    check_comparison,
    default_output,
    run_comparison,
    write_comparison,
)
from context_synthetic_recognition.services.comparison_part import (
    COMPARISON_PART,
    blind_predictions,
)
from context_synthetic_recognition.services.configs import config_problems
from context_synthetic_recognition.services.datasets import parse_object, summarize
from context_synthetic_recognition.services.design_outputs import (
    ALL_DESIGNS_KEY,
    all_designs_files,
)
from context_synthetic_recognition.services.design_runs import (
    ALL as ALL_DESIGNS,
)
from context_synthetic_recognition.services.design_runs import (
    check_files,
    design_keys,
    recorded_splits,
    run_designs,
    write_design,
)
from context_synthetic_recognition.services.design_runs import (
    default_output as designs_output,
)
from context_synthetic_recognition.services.designs import DIRECT
from context_synthetic_recognition.services.runner import (
    ExperimentResult,
    RunError,
    latest_run,
    load_run,
    run_experiment,
    save_run,
)
from context_synthetic_recognition.services.sensitivity import SwitchVariant, switch_sensitivity
from context_synthetic_recognition.services.validation import DEFAULT_TOLERANCE, validate_workbook

EXIT_FAILED = 1
EXIT_USAGE = 2

app = typer.Typer(
    name="csr",
    help="Context-synthetic model of recognition algorithms (CS-model).",
    no_args_is_help=True,
    add_completion=False,
)
config_app = typer.Typer(
    help="Create, show and check experiment configurations.", no_args_is_help=True
)
data_app = typer.Typer(
    help="Inspect datasets: sizes, feature types, classes, admissible k.", no_args_is_help=True
)
compare_app = typer.Typer(
    help="Comparison with standard classifiers on the article's training and test samples.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")
app.add_typer(data_app, name="data")
app.add_typer(compare_app, name="compare")


def _fail(error: CSRError) -> typer.Exit:
    typer.echo(f"error: {error}", err=True)
    return typer.Exit(EXIT_USAGE)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"context-synthetic-recognition {__version__}")
        raise typer.Exit()


@app.callback()
def main_options(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="More log output (-v, -vv).")
    ] = 0,
) -> None:
    """Context-synthetic model of recognition algorithms (CS-model)."""
    levels = {0: "WARNING", 1: "INFO"}
    configure_logging(levels.get(verbose, "DEBUG"))


# ---------------------------------------------------------------- csr config


@config_app.command("show")
def config_show(
    name: Annotated[
        PresetName, typer.Option("--preset", "-p", help="Preset to print.")
    ] = PresetName.DEFAULT,
    fmt: Annotated[
        ConfigFormat, typer.Option("--format", "-f", help="Output format.")
    ] = ConfigFormat.YAML,
) -> None:
    """Print a preset configuration."""
    typer.echo(dumps(preset(name), fmt), nl=False)


@config_app.command("init")
def config_init(
    path: Annotated[Path, typer.Argument(help="File to create (.yaml, .yml, .toml or .json).")],
    name: Annotated[
        PresetName, typer.Option("--preset", "-p", help="Preset to start from.")
    ] = PresetName.DEFAULT,
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a new configuration file from a preset."""
    try:
        written = save_config(preset(name), path, overwrite=force)
    except CSRError as error:
        raise _fail(error) from error
    typer.echo(f"wrote {written} (preset: {PresetName(name).value})")


@config_app.command("check")
def config_check(
    path: Annotated[Path, typer.Argument(help="Configuration file to validate.")],
) -> None:
    """Validate a configuration file: structure, plug-in names and their parameters."""
    try:
        config = load_config(path)
    except CSRError as error:
        raise _fail(error) from error
    matched = matching_preset(config)
    typer.echo(f"{path}: valid")
    typer.echo(f"  name:   {config.name}")
    typer.echo(f"  hash:   {config_hash(config)}")
    typer.echo(f"  preset: {matched.value if matched else 'custom'}")
    for deviation in active_deviations(config):
        typer.echo(f"  ⚠ deviates from the article ({deviation.adr}): {deviation.statement}")
    problems = config_problems(config)
    for problem in problems:
        typer.echo(f"  error: {problem}", err=True)
    if problems:
        raise typer.Exit(EXIT_USAGE)


def _config_or_default(path: Path | None) -> ExperimentConfig:
    return load_config(path) if path is not None else ExperimentConfig()


# ---------------------------------------------------------------- csr data


def _k_text(ks: AdmissibleK) -> str:
    shown = ks.label if ks.count <= 8 else f"{ks.ks[0]}, {ks.ks[1]}, {ks.ks[2]}, …, {ks.ks[-1]}"
    details = [f"{ks.count} value" + ("s" if ks.count > 1 else "")]
    if ks.k_max is not None and ks.rule == "twice-min-class":
        details.append(f"k_max = 2·{ks.min_class_size} − 3 = {ks.k_max}")
    elif ks.k_max is not None and ks.rule == "min-class":
        details.append(f"k ≤ min|Kᵢ| = {ks.k_max}")
    if ks.note:
        details.append(ks.note)
    return f"{shown}  ({'; '.join(details)})"


def _load_source(
    source: str | None,
    fmt: str,
    sheet: str | None,
    class_column: str | None,
    id_column: str | None,
    config: ExperimentConfig | None = None,
    config_path: Path | None = None,
) -> tuple[Dataset, str]:
    """Load the dataset of a command and say where it came from.

    Without ``source`` the configuration's ``dataset`` section decides: its path (relative to the
    configuration file) or, with none, the default dataset. With ``source`` — a file, a dataset of
    the ``datasets`` folder or a built-in — the command line names the data, and the
    configuration's reading options fill in what the command line leaves out. The configuration's
    ``feature_types`` apply in both cases.
    """
    section = config.dataset if config is not None else ExperimentConfig().dataset
    if source is None:
        base = config_path.parent if config_path is not None else None
        dataset = load_from_config(section, base)
        if section.path is not None:
            return dataset, f"{dataset.source or section.path} (dataset.path of the configuration)"
        where = dataset.source or "built-in dataset 'heart-disease-10'"
        return dataset, f"{where} (the default dataset)"
    fmt = section.format if fmt == "auto" else fmt
    sheet = section.sheet if sheet is None else sheet
    class_column = section.class_column if class_column is None else class_column
    id_column = section.id_column if id_column is None else id_column
    path = Path(source)
    if not path.is_file() and not path.suffix and fmt == "auto":
        dataset = resolve_dataset(source).with_feature_types(section.feature_types or {})
        return dataset, dataset.source or f"built-in dataset '{source}'"
    chosen = detect_format(path, sheet) if fmt == "auto" and path.is_file() else fmt
    dataset = load_dataset(
        path,
        chosen,
        sheet=sheet,
        class_column=class_column,
        id_column=id_column,
        feature_types=section.feature_types,
    )
    return dataset, f"{path} ({chosen})"


@data_app.command("list")
def data_list() -> None:
    """List the project's datasets, the built-in datasets and the supported file formats."""
    try:
        catalog = project_catalog()
    except CSRError as error:
        raise _fail(error) from error
    if catalog is None:
        typer.echo("datasets folder: none found (the built-in datasets are used)")
    else:
        typer.echo(f"datasets folder: {catalog.root}")
        for entry in catalog:
            shape = f"({', '.join(map(str, entry.shape))})" if entry.shape else ""
            formats = ", ".join(ext.lstrip(".") for ext in entry.formats)
            where = entry.path.parent.relative_to(catalog.root).as_posix()
            typer.echo(f"  {entry.id:20s} {entry.name:28s} {shape:14s} {formats:9s} {where or '.'}")
    typer.echo("built-in datasets:")
    for info in DATASETS:
        typer.echo(f"  {info.name:20s} {info.obj.description}")
    typer.echo("formats:")
    for loader in LOADERS:
        typer.echo(f"  {loader.name:20s} {loader.summary}")


@data_app.command("check")
def data_check() -> None:
    """Check the datasets folder: every file readable, (m, n, c) as named, .dat = .csv."""
    try:
        catalog = project_catalog()
    except CSRError as error:
        raise _fail(error) from error
    if catalog is None:
        typer.echo("error: no datasets folder found", err=True)
        raise typer.Exit(EXIT_USAGE)
    typer.echo(f"datasets folder: {catalog.root}")
    failed = 0
    for result in catalog.check():
        shape = f"({', '.join(map(str, result.shape))})" if result.shape else "—"
        mark = "✓" if result.passed else "✗"
        data = (result.content_hash or "—")[:12]
        typer.echo(f"  {mark} {result.entry.id:20s} {shape:14s} data {data}")
        for ext, digest in result.sha256.items():
            typer.echo(f"      {ext:5s} sha256 {digest}")
        for problem in result.problems:
            typer.echo(f"      ✗ {problem}")
        failed += not result.passed
    if failed:
        typer.echo(f"{failed} dataset(s) with problems", err=True)
        raise typer.Exit(EXIT_FAILED)
    typer.echo("all datasets consistent")


@data_app.command("info")
def data_info(
    source: Annotated[
        str | None,
        typer.Argument(
            help="Dataset file, id or name (csr data list); default: the configuration's dataset."
        ),
    ] = None,
    fmt: Annotated[
        str, typer.Option("--format", "-f", help="File format (auto: from extension and content).")
    ] = "auto",
    sheet: Annotated[str | None, typer.Option(help="Excel sheet.")] = None,
    class_column: Annotated[str | None, typer.Option(help="Class column of a table.")] = None,
    id_column: Annotated[str | None, typer.Option(help="Object-id column of a table.")] = None,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Configuration (k strategy, operators); the default."),
    ] = None,
) -> None:
    """Show a dataset: objects, feature types I/J, classes, admissible k and synthetic features."""
    try:
        config = _config_or_default(config_path)
        dataset, where = _load_source(
            source, fmt, sheet, class_column, id_column, config, config_path
        )
    except CSRError as error:
        raise _fail(error) from error
    summary = summarize(dataset, config)
    flags = list(zip(dataset.feature_names, dataset.quantitative, strict=True))
    quantitative = [name for name, q in flags if q]
    nominal = [name for name, q in flags if not q]
    classes = ", ".join(
        f"{class_name(i)} = {label}: {size}"
        for i, (label, size) in enumerate(zip(dataset.classes, dataset.class_sizes, strict=True))
    )
    typer.echo(dataset.name)
    typer.echo(f"  source:    {where}")
    typer.echo(f"  objects:   m = {dataset.m}")
    typer.echo(f"  features:  n = {dataset.n}")
    typer.echo(f"    I (quantitative) {len(quantitative)}: {', '.join(quantitative) or '—'}")
    typer.echo(f"    J (nominal)      {len(nominal)}: {', '.join(nominal) or '—'}")
    typer.echo(f"  classes:   {classes}")
    typer.echo(f"  hash:      {dataset.content_hash()}")
    if summary.admissible_k is not None:
        typer.echo(f"  k ({config.admissible_k.name}): {_k_text(summary.admissible_k)}")
    operators = ", ".join(f"{op.label} ({len(op.features)} features)" for op in summary.operators)
    typer.echo(f"  operators: {operators or '—'}")
    for skipped in summary.skipped_operators:
        typer.echo(f"    skipped {skipped.label}: {skipped.reason} (ADR-007)")
    if summary.r is not None:
        at_most = (
            " at most (constant ones are skipped)"
            if config.synthetic_features.skip_constant
            else ""
        )
        typer.echo(f"  r = |Ψ(r)| = {summary.r} synthetic features{at_most}")
    for problem in summary.problems:
        typer.echo(f"  ⚠ {problem}")


# ---------------------------------------------------------------- csr fit / csr classify


SourceArgument = Annotated[
    str | None,
    typer.Argument(
        help="Dataset file, id or name (csr data list); default: the configuration's dataset."
    ),
]
FormatOption = Annotated[
    str, typer.Option("--format", "-f", help="File format (auto: from extension and content).")
]
SheetOption = Annotated[str | None, typer.Option(help="Excel sheet.")]
ClassOption = Annotated[str | None, typer.Option(help="Class column of a table.")]
IdOption = Annotated[str | None, typer.Option(help="Object-id column of a table.")]
ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", help="Configuration; the default preset.")
]


def _fitted(
    source: str | None,
    fmt: str,
    sheet: str | None,
    class_column: str | None,
    id_column: str | None,
    config_path: Path | None,
) -> tuple[Dataset, ExperimentConfig, CSModel]:
    config = _config_or_default(config_path)
    dataset, _ = _load_source(source, fmt, sheet, class_column, id_column, config, config_path)
    return dataset, config, fit_model(dataset, config)


def _names(dataset: Dataset, indices: Sequence[int] | IntArray) -> str:
    chosen = [dataset.object_ids[int(i)] for i in indices]
    return "{" + ", ".join(chosen) + "}" if chosen else "∅"


@app.command("fit")
def fit(
    source: SourceArgument = None,
    fmt: FormatOption = "auto",
    sheet: SheetOption = None,
    class_column: ClassOption = None,
    id_column: IdOption = None,
    config_path: ConfigOption = None,
) -> None:
    """Fit the CS-model: admissible k, Ψ(r), TUPLAM, crit and the additional features."""
    try:
        dataset, config, model = _fitted(source, fmt, sheet, class_column, id_column, config_path)
    except CSRError as error:
        raise _fail(error) from error
    trace, grouping = model.trace, model.agglomerative
    settings = grouping.settings
    typer.echo(dataset.name)
    typer.echo(
        f"  objects m = {dataset.m}; |K1| = {trace.class_sizes[0]}, |K2| = {trace.class_sizes[1]}"
    )
    typer.echo(f"  k ({config.admissible_k.name}): {_k_text(trace.admissible_k)}")
    typer.echo(f"  r = |Ψ(r)| = {trace.r} synthetic features")
    typer.echo(
        f"  agglomerative algorithm: α = {settings.alpha:g}, δ = {settings.delta:g}, ϰ = "
        f"{settings.kappa}, cr1₀ = {settings.cr1:g}, φ = {settings.majorizing_function}, class "
        f"means = {settings.class_means.value}, majorizing passes = {settings.majorizing_passes}"
    )
    for deviation in active_deviations(config):
        typer.echo(f"    ⚠ deviates from the article ({deviation.adr}): {deviation.statement}")
    first = grouping.first
    typer.echo(
        f"    Step 2: u = {synthetic_name(first)} (ω = {grouping.informativeness[first]:.6g})"
    )
    for it in grouping.iterations:
        if it.q is None:
            typer.echo(f"    iteration {it.number}: no θ/γ < cr1₀ among {it.candidates.size}")
        else:
            typer.echo(
                f"    iteration {it.number}: q = {synthetic_name(it.q)}, "
                f"crit = θ/γ = {it.crit:.12g} (of {it.candidates.size} "
                f"candidate{'' if it.candidates.size == 1 else 's'})"
            )
    typer.echo(f"    stop: {grouping.stop.text}")
    typer.echo(f"  TUPLAM = {grouping.label}; p = {grouping.p} additional features")
    training = model.classify_training()
    truth = dataset.y.tolist()
    correct = sum(label == true for label, true in zip(training.labels, truth, strict=True))
    typer.echo(
        f"  training objects (Definition 2): {correct} of {dataset.m} classified correctly, "
        f"{training.refusals} refusals"
    )


def _explain(dataset: Dataset, model: CSModel, result: Classification) -> None:
    steps = result.meta.steps(0)
    description = result.meta.queries[0]
    typer.echo(f"  TUPLAM = {model.agglomerative.label} → positions a₀ … a{subscript(model.p)}")
    typer.echo(f"  description (a₀, …, a_p) = ({', '.join(str(int(v)) for v in description)})")
    for j in range(model.p + 1):
        step = "Step 1" if j == 0 else "Step 2"
        typer.echo(
            f"  {step}  j = {j}: B1(a{subscript(j)}) = {_names(dataset, steps.b1(j))}   "
            f"B2(a{subscript(j)}) = {_names(dataset, steps.b2(j))}"
        )
    meta = result.meta
    k1, k2 = model.description.class_sizes
    b1, b2 = int(meta.b1_sizes[0, -1]), int(meta.b2_sizes[0, -1])
    decision = int(meta.decisions[0])
    if decision == REFUSAL:
        verdict = "0 — refusal (equal scores)"
    else:
        verdict = f"K{decision} (class {result.labels[0]})"
    typer.echo(
        f"  Step 4: |B1|/|K1| = {b1}/{k1} = {b1 / k1:.6g}, |B2|/|K2| = {b2}/{k2} = {b2 / k2:.6g}"
        f"  →  {verdict}"
    )


@app.command("classify")
def classify(
    source: SourceArgument = None,
    values: Annotated[
        str | None,
        typer.Option("--values", help="A new object: n values separated by commas or spaces."),
    ] = None,
    obj: Annotated[
        int | None,
        typer.Option(
            "--object",
            help="Training object № (1-based), left out of its own context (leave-self-out).",
        ),
    ] = None,
    fmt: FormatOption = "auto",
    sheet: SheetOption = None,
    class_column: ClassOption = None,
    id_column: IdOption = None,
    config_path: ConfigOption = None,
) -> None:
    """Classify one object without its class: Ψ(r), TUPLAM description, B1/B2 per step, class."""
    if (values is None) == (obj is None):
        typer.echo("error: give exactly one of --values and --object", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        dataset, _, model = _fitted(source, fmt, sheet, class_column, id_column, config_path)
        if obj is not None:
            if not 1 <= obj <= dataset.m:
                raise DatasetError(f"there is no training object № {obj} (m = {dataset.m})")
            x, exclude = dataset.X[obj - 1], [obj - 1]
            what = f"{dataset.object_ids[obj - 1]} (left out of its own context)"
        else:
            x, exclude = parse_object(dataset, values or ""), None
            what = "new object"
        result = model.classify(x, exclude=exclude)
    except CSRError as error:
        raise _fail(error) from error
    typer.echo(f"{dataset.name}: {what}")
    if result.representation is not None:
        values_row = result.representation.context.values[0]
        features = ", ".join(
            f"{f.name} = {int(v)}" for f, v in zip(model.trace.features, values_row, strict=True)
        )
        typer.echo(f"  Ψ(r) by formula (5): {features}")
    _explain(dataset, model, result)


# ---------------------------------------------------------------- csr run


def _percent(value: float | None) -> str:
    return "—" if value is None or value != value else f"{100 * value:5.1f} %"


@app.command("run")
def run(
    source: Annotated[
        str | None,
        typer.Argument(
            help="Dataset file, id or name; default: dataset.path of the configuration."
        ),
    ] = None,
    config_path: ConfigOption = None,
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Write the run folder (manifest, results).")
    ] = True,
    runs_dir: Annotated[
        Path | None, typer.Option(help="Folder for run folders; default: output.runs_dir.")
    ] = None,
    sensitivity: Annotated[
        bool, typer.Option("--sensitivity", help="Also evaluate all four switch settings.")
    ] = False,
    export: Annotated[
        list[str] | None,
        typer.Option(
            "--export",
            "-e",
            help="Export the run into its folder: all, excel, csv, json, markdown, latex, "
            "figures, html, pdf (repeat the option or separate by commas).",
        ),
    ] = None,
) -> None:
    """Fit and evaluate the CS-model: every configured protocol, baselines, margins, properties."""
    if export and not save:
        typer.echo("error: --export writes into the run folder; remove --no-save", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        formats = _formats(export) if export else []
        config = _config_or_default(config_path)
        dataset, _ = _load_source(source, "auto", None, None, None, config, config_path)
        typer.echo(f"{dataset.name}: m = {dataset.m}, n = {dataset.n}", err=True)
        result = run_experiment(
            dataset,
            config,
            progress=lambda stage, done, total: (
                typer.echo(f"  {stage}: {done}/{total}", err=True) if done == total else None
            ),
        )
        # an export of a small sample shows the four switch settings as the workbook does
        wanted = sensitivity or (bool(formats) and dataset.m <= AUTO_SENSITIVITY_OBJECTS)
        evaluated = switch_sensitivity(dataset, config) if wanted else None
        variants = evaluated if sensitivity and evaluated else ()
    except CSRError as error:
        raise _fail(error) from error
    model = result.model
    typer.echo(dataset.name)
    typer.echo(
        f"  k ({config.admissible_k.name}): {_k_text(model.trace.admissible_k)}; r = "
        f"{model.trace.r}"
    )
    typer.echo(
        f"  TUPLAM = {model.agglomerative.label}; p = {model.p}; stop: "
        f"{model.agglomerative.stop.text}"
    )
    for deviation in active_deviations(config):
        typer.echo(f"  ⚠ deviates from the article ({deviation.adr}): {deviation.statement}")
    positive = model.classes[result.positive - 1]
    typer.echo(f"  positive class: {positive}")
    for protocol in result.protocols:
        undefined = len(protocol.undefined_folds)
        note = f"; {undefined} undefined fold(s) refused" if undefined else ""
        count = len(protocol.folds)
        typer.echo(f"  {protocol.protocol} ({count} fold{'s' if count != 1 else ''}{note}):")
        typer.echo(
            f"    {'method':34s} {'accuracy':>9s} {'coverage':>9s} {'refusals':>8s}"
            f" {'macro F1':>9s} {'AUC':>6s}"
        )
        for method in protocol.methods:
            metrics = result.metrics(method)
            auc = result.auc(method)
            typer.echo(
                f"    {method.method:34s} {_percent(metrics.accuracy):>9s}"
                f" {_percent(metrics.coverage):>9s} {metrics.refusals:8d}"
                f" {_percent(metrics.macro_f1):>9s} {'—' if auc != auc else f'{auc:.3f}':>6s}"
            )
    if result.margins.with_majorizing_function:
        widths = ", ".join(
            f"{additional_name(j)} {a.width:.4f} ({b.width:.4f})"
            for j, (a, b) in enumerate(
                zip(
                    result.margins.with_majorizing_function,
                    result.margins.without_majorizing_function,
                    strict=True,
                )
            )
        )
        typer.echo(f"  margin widths with majorizing function (without): {widths}")
    properties = result.properties
    typer.echo(
        f"  Definition 1: {'defined' if properties.determinacy.defined else 'NOT defined'};"
        f" Definition 4: {properties.tuplam_conflicts} conflicting pair(s) on (a₀ … a_p)"
    )
    for variant in variants:
        typer.echo(
            f"  switches {variant.label:26s} {variant.tuplam}: resubstitution"
            f" {_percent(variant.resubstitution)}, LOO {_percent(variant.leave_one_out)},"
            f" AUC {variant.auc_resubstitution:.3f} / {variant.auc_leave_one_out:.3f}"
        )
    if save:
        folder = save_run(result, runs_dir, sensitivity=evaluated)
        typer.echo(f"  run folder: {folder}")
        if formats:
            _export(result, folder, formats, evaluated, ExportOptions(), folder.name)


# ---------------------------------------------------------------- csr export


def _formats(names: Sequence[str]) -> list[str]:
    """Canonical export formats, or a usage error that lists them."""
    try:
        return resolve_formats(names)
    except CSRError as error:
        raise ConfigError(
            f"{error} Formats: {ALL}, " + ", ".join(i.name for i in EXPORTERS) + "."
        ) from error


def _export(
    result: ExperimentResult,
    folder: Path,
    formats: Sequence[str],
    sensitivity: Sequence[SwitchVariant] | None,
    options: ExportOptions,
    run_id: str,
    new_object: Sequence[float] | None = None,
    exclude: int | None = None,
) -> None:
    """Write the formats into ``folder`` and report the files."""
    try:
        summary = export_result(
            result,
            folder,
            formats,
            options,
            sensitivity=sensitivity if sensitivity is not None else False,
            new_object=new_object,
            exclude=exclude,
            run_id=run_id,
            progress=lambda name: typer.echo(f"  exporting {name} …", err=True),
        )
    except CSRError as error:
        raise _fail(error) from error
    for name, files in summary.files.items():
        first = files[0].relative_to(folder).as_posix()
        where = (
            first if len(files) == 1 else f"{Path(first).parent.as_posix()}/ ({len(files)} files)"
        )
        typer.echo(f"  {name:9s} {where}")
    for note in summary.notes:
        typer.echo(f"  note: {note}")


@app.command("export")
def export_run(
    run: Annotated[
        Path | None,
        typer.Argument(help="Run folder (or its name under --runs-dir); default: the latest run."),
    ] = None,
    fmt: Annotated[
        list[str] | None,
        typer.Option(
            "--format",
            "-f",
            help="all, excel, csv, json, markdown, latex, figures, html, pdf "
            "(repeat the option or separate by commas); default: all.",
        ),
    ] = None,
    runs_dir: Annotated[
        Path, typer.Option(help="Folder of the run folders (to find a run by name).")
    ] = Path("runs"),
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Where to write; default: the run folder.")
    ] = None,
    sensitivity: Annotated[
        bool | None,
        typer.Option(
            "--sensitivity/--no-sensitivity",
            help="Show all four switch settings (default: as stored with the run, otherwise "
            f"only for samples of at most {AUTO_SENSITIVITY_OBJECTS} objects).",
        ),
    ] = None,
    values: Annotated[
        str | None,
        typer.Option("--values", help="New object for the meta-algorithm sheets: n values."),
    ] = None,
    obj: Annotated[
        int | None,
        typer.Option(
            "--object",
            help="Training object № (1-based) to demonstrate the meta-algorithm on, left out "
            "of its own context; default: 1.",
        ),
    ] = None,
    decimals: Annotated[
        int,
        typer.Option(
            help="Decimals shown in Markdown, LaTeX and the report (display only: the values, "
            "CSV, JSON and Excel cells are never rounded).",
            min=0,
            max=15,
        ),
    ] = 4,
    dpi: Annotated[int, typer.Option(help="Resolution of the PNG figures.", min=50, max=600)] = 200,
    theme: Annotated[str, typer.Option(help="Figure colours: light or dark.")] = "light",
) -> None:
    """Export a run: Excel mirror, CSV/JSON, Markdown/LaTeX tables, figures, HTML/PDF report.

    The run is repeated from its folder (the manifest's configuration on the stored dataset —
    the computation is deterministic), so every export shows the complete trace.
    """
    if values is not None and obj is not None:
        typer.echo("error: give at most one of --values and --object", err=True)
        raise typer.Exit(EXIT_USAGE)
    try:
        formats = _formats(fmt or [ALL])
        folder = _run_folder(run, runs_dir)
        typer.echo(f"{folder.name}: repeating the run from its manifest", err=True)
        loaded = load_run(
            folder,
            progress=lambda stage, done, total: (
                typer.echo(f"  {stage}: {done}/{total}", err=True) if done == total else None
            ),
        )
        result = loaded.result
        dataset = result.dataset
        new_object: Sequence[float] | None = None
        exclude: int | None = None
        if values is not None:
            new_object = parse_object(dataset, values).tolist()
        elif obj is not None:
            if not 1 <= obj <= dataset.m:
                raise DatasetError(f"there is no training object № {obj} (m = {dataset.m})")
            new_object, exclude = dataset.X[obj - 1].tolist(), obj - 1
        variants: Sequence[SwitchVariant] | None = loaded.sensitivity
        if sensitivity is False:
            variants = None
        elif variants is None and (
            sensitivity or (sensitivity is None and dataset.m <= AUTO_SENSITIVITY_OBJECTS)
        ):
            typer.echo("  evaluating the four switch settings …", err=True)
            variants = switch_sensitivity(dataset, result.config)
    except CSRError as error:
        raise _fail(error) from error
    for warning in loaded.warnings:
        typer.echo(f"  ⚠ the repeated run differs from the stored results — {warning}", err=True)
    typer.echo(f"{dataset.name} · run {folder.name}")
    options = ExportOptions(decimals=decimals, dpi=dpi, theme=theme)
    target = out if out is not None else folder
    _export(result, target, formats, variants, options, folder.name, new_object, exclude)
    typer.echo(f"  folder: {target}")


def _run_folder(run: Path | None, runs_dir: Path) -> Path:
    """The run folder named on the command line: a path, a name in ``runs_dir``, or the latest."""
    if run is None:
        found = latest_run(runs_dir)
        if found is None:
            raise RunError(f"no run folder in {runs_dir} (csr run writes one)")
        return found
    for candidate in (run, runs_dir / run):
        if candidate.is_dir():
            return candidate
    raise RunError(f"run folder not found: {run}")


# ---------------------------------------------------------------- csr validate


@app.command("validate")
def validate(
    against: Annotated[
        Path,
        typer.Option("--against", "-a", help="The Excel experiment workbook or a check workbook."),
    ],
    tolerance: Annotated[
        float, typer.Option(help="Largest accepted absolute difference of numbers.")
    ] = DEFAULT_TOLERANCE,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config", "-c", help="Configuration; the workbook's own settings by default."
        ),
    ] = None,
    details: Annotated[
        bool, typer.Option("--details", help="List every check, not only failed ones.")
    ] = False,
) -> None:
    """Compare the package with the cached cells of the experiment or a check workbook."""
    try:
        config = load_config(config_path) if config_path is not None else None
        report = validate_workbook(against, config, tolerance=tolerance)
    except CSRError as error:
        raise _fail(error) from error
    typer.echo(f"{against.name}  [{report.kind}]")
    for note in report.notes:
        typer.echo(f"  {note}")
    typer.echo(f"  tolerance {tolerance:g}: {report.cells} cells in {len(report.results)} checks")
    for sheet, results in report.sheets().items():
        failed = [result for result in results if not result.passed]
        cells = sum(result.cells for result in results)
        largest = max(result.max_difference for result in results)
        recorded = sum(len(result.recorded) for result in results)
        mark = "✓" if not failed else f"✗ {len(failed)} of {len(results)} checks failed"
        if recorded:
            mark += f"  ({recorded} recorded differences, ADR-097)"
        typer.echo(f"  {sheet:31s} {cells:5d} cells  max |Δ| {largest:.1e}  {mark}")
        for result in results if details else [r for r in results if r.recorded or not r.passed]:
            typer.echo(f"      {'✓' if result.passed else '✗'} {result.ref:9s} {result.what}")
            for mismatch in result.mismatches[:5]:
                typer.echo(f"          {mismatch}")
            for item in result.recorded:
                typer.echo(f"          ≠ {item}")
    if report.kind == "experiment":
        typer.echo(
            "  (not compared: Overview, the input sheets Dataset, Quantitative, Nominal, and the "
            "worked examples on the check workbooks' data — validate the check workbooks for those)"
        )
    if report.recorded:
        typer.echo(f"  ≠ {len(report.recorded)} recorded differences: " + "; ".join(report.reasons))
    if not report.passed:
        typer.echo("validation FAILED", err=True)
        raise typer.Exit(EXIT_FAILED)
    typer.echo("validation passed")


# ---------------------------------------------------------------- csr compare

ComparisonFolder = Annotated[
    Path | None,
    typer.Option(
        "--out", "-o", help="Results folder; default: experiments/comparison of the project."
    ),
]
SplitsFolder = Annotated[
    Path | None,
    typer.Option("--splits", help="Folder of the split files; default: datasets/splits."),
]


def _progress(line: str) -> None:
    typer.echo(f"  {line}")


SplitOption = Annotated[
    str | None,
    typer.Option(
        "--split",
        help="One split by key (German-341) or training size (341); default: German's three "
        "splits, the comparison tables.",
    ),
]


def _single_split_folder(out: Path | None) -> Path:
    """The folder of a single split's evaluation: given, and never experiments/comparison."""
    if out is None:
        raise ConfigError(
            "--split needs --out: experiments/comparison holds German's three splits only"
        )
    try:
        reserved = default_output()
    except CSRError:
        return out
    if out.resolve() == reserved.resolve():
        raise ConfigError(f"{out}: experiments/comparison holds German's three splits only")
    return out


DesignOption = Annotated[
    str,
    typer.Option(
        "--design",
        help="The evaluation design: direct (default), reversed, training-self, test-self, "
        "random-control, cross-validation, nested-selection, size-curve, cross-split, or all.",
    ),
]


def _design_progress(what: str, done: int, total: int) -> None:
    if what != "done" and (done % 10 == 0 or done + 1 == total):
        typer.echo(f"  [{done + 1}/{total}] {what}")


def _run_designs(design: str, out: Path | None, splits: Path | None, split: str | None) -> None:
    """``csr compare run --design``: the design files of German's three splits or of one split."""
    keys = design_keys(design)
    folder = splits or COMPARISON_PART.default_folder()
    if split is None:
        option = COMPARISON_PART.option(COMPARISON_SPLITS, folder)
        base = out or designs_output()
    else:
        base = _single_split_folder(out)
        option = COMPARISON_PART.option((split,), folder)
    results = {}
    for key in keys:
        typer.echo(f"design {key}:")
        (outcome,) = run_designs(COMPARISON_PART, option, folder, (key,), progress=_design_progress)
        results[key] = outcome.result
        target = base / key if (split is None or len(keys) > 1) else base
        written = write_design(outcome, target)
        typer.echo(
            f"  {outcome.result.seconds:.1f} s; written to {target}: "
            f"{', '.join(p.name for p in written)}"
        )
    if design == ALL_DESIGNS:
        target = base / ALL_DESIGNS_KEY
        target.mkdir(parents=True, exist_ok=True)
        for name, data in all_designs_files(results).items():
            (target / name).write_bytes(data)
        typer.echo(f"method × design: written to {target}")


@compare_app.command("run")
def compare_run(
    out: ComparisonFolder = None,
    splits: SplitsFolder = None,
    split: SplitOption = None,
    design: DesignOption = DIRECT,
) -> None:
    """Run SVM, Random Forest, k-NN and the CS-model on the article's splits; write the tables.

    Another design than the one as given (--design) writes experiments/designs/<design>/.
    """
    if design != DIRECT:
        try:
            _run_designs(design, out, splits, split)
        except CSRError as error:
            raise _fail(error) from error
        return
    typer.echo("splits:")
    try:
        if split is None:
            outcome = run_comparison(splits, progress=_progress)
            folder = out or default_output()
        else:
            folder = _single_split_folder(out)
            outcome = run_comparison(splits, keys=(split,), progress=_progress)
        written = write_comparison(outcome, folder)
    except CSRError as error:
        raise _fail(error) from error
    versions = ", ".join(f"{name} {version}" for name, version in outcome.versions.items())
    typer.echo(f"versions: {versions}")
    for table in outcome.tables[:3]:
        typer.echo("")
        typer.echo(table.title)
        typer.echo(markdown_table(table, COMPARISON_DECIMALS), nl=False)
    typer.echo("")
    typer.echo(f"written to {folder}:")
    for path in written:
        typer.echo(f"  {path.name}")


def _check_designs(design: str, out: Path | None, splits: Path | None) -> None:
    """``csr compare check --design``: every design folder against its checksums and a new run."""
    failed = False
    folder = splits or COMPARISON_PART.default_folder()
    results = {}
    for key in design_keys(design):
        target = (out or designs_output()) / key if design == ALL_DESIGNS or out is None else out
        keys = recorded_splits(target)
        option = COMPARISON_PART.option(keys, folder)
        typer.echo(f"design {key}: {target}")
        (outcome,) = run_designs(COMPARISON_PART, option, folder, (key,), progress=_design_progress)
        results[key] = outcome.result
        problems = check_files(target, outcome.files)
        for problem in problems:
            typer.echo(f"  ✗ {problem}")
        if not problems:
            typer.echo(f"  ✓ {len(outcome.files)} files")
        failed = failed or bool(problems)
    if design == ALL_DESIGNS:
        target = (out or designs_output()) / ALL_DESIGNS_KEY
        problems = check_files(target, all_designs_files(results))
        typer.echo(f"method × design: {target}")
        for problem in problems:
            typer.echo(f"  ✗ {problem}")
        failed = failed or bool(problems)
    if failed:
        typer.echo("design check FAILED", err=True)
        raise typer.Exit(EXIT_FAILED)
    typer.echo("design check passed")


@compare_app.command("check")
def compare_check(
    out: ComparisonFolder = None, splits: SplitsFolder = None, design: DesignOption = DIRECT
) -> None:
    """Check written results: their checksums, and a new run gives them byte for byte."""
    if design != DIRECT:
        try:
            _check_designs(design, out, splits)
        except CSRError as error:
            raise _fail(error) from error
        return
    try:
        folder = out or default_output()
        typer.echo(f"results: {folder}")
        typer.echo("new run:")
        check = check_comparison(folder, splits=splits, progress=_progress)
    except CSRError as error:
        raise _fail(error) from error
    for name in check.checked:
        mark = "✗" if any(p.startswith(f"{name}:") for p in check.problems) else "✓"
        typer.echo(f"  {mark} {name}")
    for problem in check.problems:
        typer.echo(f"  ✗ {problem}")
    if not check.same_versions:
        recorded = ", ".join(f"{k} {v}" for k, v in check.recorded_versions.items()) or "—"
        installed = ", ".join(f"{k} {v}" for k, v in check.installed_versions.items())
        typer.echo(f"  written with {recorded}; installed: {installed}")
    if not check.passed:
        typer.echo("comparison check FAILED", err=True)
        raise typer.Exit(EXIT_FAILED)
    typer.echo("comparison check passed")


@compare_app.command("predict")
def compare_predict(
    split: Annotated[
        str,
        typer.Option(
            "--split",
            help="The split, by key (German-341) or training size (341); default: German-336.",
        ),
    ] = "German-336",
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", "-o", help="The CSV file; default: predictions-<key>.csv in this folder."
        ),
    ] = None,
    splits: SplitsFolder = None,
    design: Annotated[
        str,
        typer.Option(
            "--design",
            help="direct (default): train on the training sample, predict the test objects; "
            "reversed: train on the test sample, predict the training objects.",
        ),
    ] = DIRECT,
) -> None:
    """Train on a split's training sample; write the blind predictions of its test objects."""

    def progress(what: str, done: int, total: int) -> None:
        if what.rpartition(" · ")[2] != "done":
            typer.echo(f"  {what}")

    try:
        predictions = blind_predictions(split, splits, progress, design=design)
        (sample,) = predictions.trained.samples
        path = write_csv(
            out or Path(f"predictions-{sample.key}.csv"), predictions_csv(predictions, sample.key)
        )
    except CSRError as error:
        raise _fail(error) from error
    (objects,) = predictions.objects
    sizes = ", ".join(map(str, sample.data.class_sizes))
    classified = "training" if design == "reversed" else "test"
    trained_on = (
        f"the {sample.data.m} test" if design == "reversed" else f"{sample.data.m} training"
    )
    typer.echo(
        f"trained on {trained_on} objects ({sizes}); "
        f"{objects.m} {classified} objects classified without their class by "
        f"{len(predictions.decisions[sample.key])} methods"
    )
    typer.echo(f"written to {path} (no class column)")


# ---------------------------------------------------------------- csr gui


@app.command("gui")
def gui(
    source: Annotated[
        str | None,
        typer.Argument(help="Dataset file or name to open; default: the project's default."),
    ] = None,
    config_path: ConfigOption = None,
    run: Annotated[
        Path | None, typer.Option("--run", "-r", help="Run folder to repeat and show.")
    ] = None,
) -> None:
    """Start the desktop application (needs PySide6: the optional extra "gui")."""
    try:
        from context_synthetic_recognition.gui.app import launch
    except ImportError as error:
        typer.echo(f"error: {GUI_EXTRA_HINT} ({error.name})", err=True)
        raise typer.Exit(EXIT_FAILED) from error
    raise typer.Exit(launch(dataset=source, config=config_path, run=run))


def _utf8_console() -> None:
    """Formulas use Unicode (ρ, θ, ⚠); Windows code pages cannot encode them."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    """Entry point of the ``csr`` console script."""
    _utf8_console()
    app()
