from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import typer

app = typer.Typer()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_sections(value: str) -> list[int]:
    sections = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not sections:
        raise ValueError("At least one section is required.")
    return sections


def _step(label: str, script: str, *args: object) -> dict[str, object]:
    return {
        "label": label,
        "script": str(Path("scripts") / script),
        "args": [str(arg) for arg in args],
    }


def _build_steps(
    sections: list[int],
    window_seconds: int,
    overlap: float,
    skip_prepare: bool,
    skip_overview_plots: bool,
    skip_features: bool,
    skip_ml: bool,
    skip_dl_windows: bool,
    skip_dl: bool,
    skip_sequence_dataset: bool,
    skip_sequence: bool,
    sequence_epochs: int,
    skip_ensemble: bool,
    skip_publication_figures: bool,
    skip_phase_evidence: bool,
    skip_label_refinement: bool,
    skip_uncertainty: bool,
) -> list[dict[str, object]]:
    steps: list[dict[str, object]] = []
    if not skip_prepare:
        steps.append(_step("Prepare processed metadata", "prepare_hollin_hill.py"))
    if not skip_overview_plots:
        for section in sections:
            steps.append(
                _step(
                    f"Plot overview section {section}",
                    "plot_hollin_hill_overview.py",
                    "--section",
                    section,
                    "--output",
                    Path("reports/figures") / f"hollin_hill_overview_s{section}.png",
                )
            )
    if not skip_features:
        steps.append(
            _step(
                "Build 60-second DAS feature windows",
                "make_hollin_hill_features.py",
                "--window-seconds",
                window_seconds,
                "--overlap",
                overlap,
            )
        )
    steps.extend(
        [
            _step("Replay transparent DAS-rain baseline", "run_hollin_hill_baseline_warning.py"),
            _step("Evaluate accepted-label warning metrics", "evaluate_hollin_hill_warning.py"),
            _step("Compare baseline warning families", "compare_hollin_hill_baselines.py"),
        ]
    )
    if not skip_ml:
        steps.extend(
            [
                _step("Train classical ML models", "train_hollin_hill_ml.py"),
                _step("Replay ML warning models", "replay_hollin_hill_ml_warning.py"),
            ]
        )
    if not skip_dl:
        if not skip_dl_windows:
            steps.append(_step("Build real-DAS DL tensor windows", "make_hollin_hill_dl_windows.py"))
        steps.extend(
            [
                _step("Train real-DAS DL models", "train_hollin_hill_dl.py"),
                _step("Replay DL warning models", "replay_hollin_hill_dl_warning.py"),
                _step("Analyze DL threshold sensitivity", "analyze_hollin_hill_dl_thresholds.py"),
                _step("Explain hybrid DL warning by occlusion", "explain_hollin_hill_dl_occlusion.py"),
            ]
        )
    if not skip_sequence:
        if not skip_sequence_dataset:
            steps.append(_step("Build real-DAS temporal sequence windows", "make_hollin_hill_sequence_dataset.py"))
        steps.extend(
            [
                _step(
                    "Train temporal sequence AI models",
                    "train_hollin_hill_sequence_model.py",
                    "--epochs",
                    sequence_epochs,
                ),
                _step("Replay temporal sequence warning models", "replay_hollin_hill_sequence_warning.py"),
                _step("Analyze temporal sequence threshold sensitivity", "analyze_hollin_hill_sequence_thresholds.py"),
            ]
        )
    if not skip_ensemble:
        steps.extend(
            [
                _step("Build calibrated model ensembles", "build_hollin_hill_ensemble.py"),
                _step(
                    "Replay ensemble warning models",
                    "replay_hollin_hill_sequence_warning.py",
                    "--predictions",
                    Path("reports/metrics/hollin_hill_ensemble_predictions.csv"),
                    "--output",
                    Path("reports/metrics/hollin_hill_ensemble_warning_comparison.csv"),
                    "--figure-output",
                    Path("reports/figures/hollin_hill_ensemble_warning_comparison.png"),
                ),
                _step(
                    "Analyze ensemble threshold sensitivity",
                    "analyze_hollin_hill_sequence_thresholds.py",
                    "--predictions",
                    Path("reports/metrics/hollin_hill_ensemble_predictions.csv"),
                    "--sensitivity-output",
                    Path("reports/metrics/hollin_hill_ensemble_threshold_sensitivity.csv"),
                    "--operating-points-output",
                    Path("reports/metrics/hollin_hill_ensemble_operating_points.csv"),
                    "--figure-output",
                    Path("reports/figures/hollin_hill_ensemble_threshold_sensitivity.png"),
                ),
            ]
        )
    steps.append(_step("Analyze threshold sensitivity and calibration", "analyze_hollin_hill_thresholds.py"))
    if not skip_phase_evidence:
        steps.append(_step("Generate phase-evidence figures", "generate_hollin_hill_phase_evidence.py"))
    if not skip_label_refinement:
        steps.append(_step("Audit phase-label refinement candidates", "refine_hollin_hill_phase_labels.py"))
    if not skip_uncertainty:
        steps.append(
            _step("Estimate warning robustness intervals", "bootstrap_hollin_hill_warning_metrics.py")
        )
    steps.append(_step("Run rainfall and event-clock leakage controls", "train_hollin_hill_leakage_controls.py"))
    steps.append(_step("Write paper-ready tables and results brief", "make_hollin_hill_paper_tables.py"))
    if not skip_publication_figures:
        steps.append(_step("Write publication summary figures", "make_hollin_hill_publication_figures.py"))
    return steps


def _run_step(step: dict[str, object], env: dict[str, str], dry_run: bool) -> dict[str, object]:
    command = [sys.executable, str(step["script"]), *list(step["args"])]
    record: dict[str, object] = {
        "label": step["label"],
        "command": command,
        "started_at": _now(),
        "returncode": None,
        "duration_seconds": 0.0,
        "stdout_tail": "",
        "stderr_tail": "",
    }
    print(f"\n=== {step['label']} ===")
    print(" ".join(command))
    if dry_run:
        record["returncode"] = 0
        record["ended_at"] = _now()
        return record

    start = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True, env=env, check=False)
    duration = time.perf_counter() - start
    record["returncode"] = int(result.returncode)
    record["duration_seconds"] = round(duration, 3)
    record["ended_at"] = _now()
    record["stdout_tail"] = result.stdout[-4000:]
    record["stderr_tail"] = result.stderr[-4000:]
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    print(f"Finished in {duration:.1f}s with return code {result.returncode}.")
    return record


@app.command()
def main(
    sections: str = typer.Option("1,2,3,4,5,6", "--sections"),
    window_seconds: int = typer.Option(60, "--window-seconds", min=10),
    overlap: float = typer.Option(0.5, "--overlap", min=0.0, max=0.95),
    manifest_output: Path = typer.Option(
        Path("reports/metrics/hollin_hill_full_benchmark_manifest.json"),
        "--manifest-output",
    ),
    skip_prepare: bool = typer.Option(False, "--skip-prepare"),
    skip_overview_plots: bool = typer.Option(False, "--skip-overview-plots"),
    skip_features: bool = typer.Option(False, "--skip-features"),
    skip_ml: bool = typer.Option(False, "--skip-ml"),
    skip_dl_windows: bool = typer.Option(False, "--skip-dl-windows"),
    skip_dl: bool = typer.Option(False, "--skip-dl"),
    skip_sequence_dataset: bool = typer.Option(False, "--skip-sequence-dataset"),
    skip_sequence: bool = typer.Option(False, "--skip-sequence"),
    sequence_epochs: int = typer.Option(6, "--sequence-epochs", min=1),
    skip_ensemble: bool = typer.Option(False, "--skip-ensemble"),
    skip_publication_figures: bool = typer.Option(False, "--skip-publication-figures"),
    skip_phase_evidence: bool = typer.Option(False, "--skip-phase-evidence"),
    skip_label_refinement: bool = typer.Option(False, "--skip-label-refinement"),
    skip_uncertainty: bool = typer.Option(False, "--skip-uncertainty"),
    keep_going: bool = typer.Option(False, "--keep-going"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    selected_sections = _parse_sections(sections)
    steps = _build_steps(
        sections=selected_sections,
        window_seconds=window_seconds,
        overlap=overlap,
        skip_prepare=skip_prepare,
        skip_overview_plots=skip_overview_plots,
        skip_features=skip_features,
        skip_ml=skip_ml,
        skip_dl_windows=skip_dl_windows,
        skip_dl=skip_dl,
        skip_sequence_dataset=skip_sequence_dataset,
        skip_sequence=skip_sequence,
        sequence_epochs=sequence_epochs,
        skip_ensemble=skip_ensemble,
        skip_publication_figures=skip_publication_figures,
        skip_phase_evidence=skip_phase_evidence,
        skip_label_refinement=skip_label_refinement,
        skip_uncertainty=skip_uncertainty,
    )
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")

    manifest: dict[str, object] = {
        "started_at": _now(),
        "python": sys.executable,
        "cwd": str(Path.cwd()),
        "dry_run": dry_run,
        "steps": [],
    }
    failures = 0
    for step in steps:
        record = _run_step(step, env=env, dry_run=dry_run)
        manifest["steps"].append(record)
        if record["returncode"] != 0:
            failures += 1
            if not keep_going:
                break

    manifest["ended_at"] = _now()
    manifest["n_steps"] = len(steps)
    manifest["n_completed_steps"] = len(manifest["steps"])
    manifest["n_failures"] = failures
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote benchmark manifest: {manifest_output}")
    if failures:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
