from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
import yaml

app = typer.Typer(add_completion=False)

ROOT = Path(__file__).resolve().parents[1]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _select(frame: pd.DataFrame, **filters: object) -> pd.Series:
    selected = frame
    for column, value in filters.items():
        selected = selected[selected[column].astype(str) == str(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(selected)}.")
    return selected.iloc[0]


def _f(value: object, digits: int = 2) -> str:
    number = float(value)
    if not np.isfinite(number):
        return "--"
    return f"{number:.{digits}f}"


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copernicus_source(text: str) -> str:
    """Use only table rules available without adding packages to the template."""
    return (
        text.replace("\\toprule", "\\hline")
        .replace("\\midrule", "\\hline")
        .replace("\\bottomrule", "\\hline")
    )


def _generate_graphical_abstract(report: Path, output: Path) -> None:
    counts = pd.read_csv(report / "table_1_hollin_independence_counts.csv").iloc[0]
    timeline = pd.read_csv(
        report / "hollin_causal_replay_timeline.csv", parse_dates=["timestamp"]
    )
    thresholds = pd.read_csv(report / "hollin_fixed_thresholds.csv")
    split = pd.read_csv(report / "brienz_split_protocol_audit.csv").set_index(
        "protocol"
    )
    brienz = pd.read_csv(report / "table_4_brienz_event_results.csv")
    overall = brienz[
        (brienz["stratum_type"] == "overall") & (brienz["stratum"] == "all")
    ].iloc[0]

    colors = {
        "red": "#b73b3e",
        "amber": "#d69220",
        "green": "#267a68",
        "blue": "#3477a8",
        "ink": "#20262b",
        "gray": "#68737d",
    }
    fig = plt.figure(figsize=(13.28, 5.31), facecolor="white", constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=[5.2, 1.25])
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    footer = fig.add_subplot(grid[1, :])

    row_counts = [int(counts["section_rows"]), int(counts["unique_sequence_endpoints"])]
    axes[0].bar(
        [0, 1],
        row_counts,
        color=[colors["red"], colors["green"]],
        width=0.62,
    )
    axes[0].set_xticks([0, 1], ["Section rows", "Unique times"])
    axes[0].set_ylabel("Nominal observations")
    axes[0].set_ylim(0, 6200)
    axes[0].set_title("A  Replication is not event support", loc="left", fontweight="bold")
    for index, value in enumerate(row_counts):
        axes[0].text(index, value + 100, f"{value:,}", ha="center", fontweight="bold")
    axes[0].text(
        0.5,
        0.91,
        "844 / 844 test timestamps recur in fitting",
        transform=axes[0].transAxes,
        ha="center",
        va="center",
        color=colors["red"],
        fontsize=9,
        fontweight="bold",
    )
    axes[0].spines[["top", "right"]].set_visible(False)

    view = timeline[
        (timeline["timestamp"] >= pd.Timestamp("2021-01-13 18:00"))
        & (timeline["timestamp"] <= pd.Timestamp("2021-01-14 08:00"))
    ]
    axes[1].plot(view["timestamp"], view["slope_score"], color=colors["ink"], lw=1.0)
    watch = float(
        thresholds.loc[thresholds["level"] == "watch_or_higher", "threshold_value"].iloc[0]
    )
    high = float(
        thresholds.loc[thresholds["level"] == "high_alert", "threshold_value"].iloc[0]
    )
    axes[1].axhline(watch, color=colors["amber"], lw=1.2, label="Illustrative q=.990")
    axes[1].axhline(high, color=colors["red"], lw=1.2, label="Illustrative q=.995")
    axes[1].axvspan(
        pd.Timestamp("2021-01-13 19:00"),
        pd.Timestamp("2021-01-13 21:00"),
        color=colors["blue"],
        alpha=0.14,
    )
    axes[1].axvspan(
        pd.Timestamp("2021-01-14 02:00"),
        pd.Timestamp("2021-01-14 04:00"),
        color=colors["red"],
        alpha=0.12,
    )
    axes[1].set_title("B  Freeze parameters before rainfall", loc="left", fontweight="bold")
    axes[1].set_ylabel("Slope score")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d Jan\n%H:%M"))
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].text(
        0.98,
        0.06,
        "Onset interval changes episode status\nCalibration ESS is low",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
    axes[1].spines[["top", "right"]].set_visible(False)

    protocols = [
        "naive_augmented_view_split",
        "grouped_label_split",
        "published_date_split",
    ]
    labels = ["Naive views", "Grouped labels", "Future dates"]
    values = [float(split.loc[item, "group_balanced_accuracy"]) for item in protocols]
    axes[2].bar(
        range(3),
        values,
        color=[colors["red"], colors["amber"], colors["green"]],
        width=0.62,
    )
    axes[2].set_xticks(range(3), labels, rotation=12, ha="right")
    axes[2].set_ylim(0.7, 1.0)
    axes[2].set_ylabel("Group balanced accuracy")
    axes[2].set_title("C  Group views, then score events", loc="left", fontweight="bold")
    for index, value in enumerate(values):
        axes[2].text(index, value + 0.008, f"{value:.3f}", ha="center", fontsize=9)
    axes[2].text(
        0.98,
        0.95,
        f"Catalog-event match fraction: {overall['observed_radar_event_match_fraction']:.3f}\n"
        f"Unconfirmed episodes: {overall['unmatched_detections_per_monitored_hour']:.3f} h$^{{-1}}$",
        transform=axes[2].transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
    )
    axes[2].spines[["top", "right"]].set_visible(False)

    footer.axis("off")
    footer.text(
        0.5,
        0.9,
        "Evaluation units must match engineering claims",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color=colors["ink"],
    )
    steps = [
        "Count events and unique times",
        "Separate detection from horizon occupancy",
        "Compare episodes with partial catalogs",
    ]
    for index, label in enumerate(steps):
        x = 0.17 + index * 0.33
        footer.text(x, 0.22, label, ha="center", va="center", fontsize=10)
        if index < 2:
            footer.annotate(
                "",
                xy=(x + 0.12, 0.22),
                xytext=(x + 0.20, 0.22),
                arrowprops={"arrowstyle": "<-", "lw": 1.6, "color": colors["gray"]},
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


ABSTRACT_TEMPLATE = Template(
    """Dense distributed acoustic sensing (DAS) records can contain thousands of sensor rows but only one hazard trajectory, allowing row-wise evaluation to overstate warning evidence. We present a finite-record framework linking each claim to its valid unit, split, target provenance, background support, metric, and interpretation boundary. Hollin Hill contains one rainfall-triggered event. In a controlled section-split stress test, every one of 844 evaluation timestamps recurs in fitting, and clock probes reconstruct the shared chronology; purges from 30 min to 24 h reduce usable class support but cannot create independent events. A causal retrospective replay therefore reports alert burden, anchor-relative declaration delay, and rupture-horizon occupancy separately. Brienz provides a second, clustered collapse sequence. Across ten grouped partitions, the balanced-accuracy increase from full sibling-view exposure is positive in every partition, while the one-sibling matched contrast is small. Forty-three of $brienz_events radar intervals match $brienz_matched_detections of $brienz_detections DAS episodes; a 5,000-draw within-day circular-shift null yields a median of $null_all_median matches (95\\% range $null_all_low--$null_all_high; empirical $$p<0.001$$), with the association persisting after excluding 15 June. Sensor-dense data are not event-dense, and chronology, augmentation, episode construction, and incomplete reference catalogs must be represented before DAS results support engineering-warning claims."""
)


MAIN_TEMPLATE = Template(
    r"""
\documentclass[nhess, manuscript]{copernicus}
\setlength{\emergencystretch}{3em}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}

\begin{document}

\title{From Sensor-Wise Accuracy to Episode-Wise Evidence: Auditing DAS Slope Monitoring at Hollin Hill and Brienz}

\Author[1][mgunjan67@gmail.com]{Gunjan Kumar}{Mishra}
\Author[1]{Bijaya}{Ghimire}
\affil[1]{Department of Electronics and Computer Engineering, Institute of Engineering, Pashchimanchal Campus, Tribhuvan University, P.O. Box 46, Lamachaur, Pokhara, Nepal}

\runningtitle{Auditing finite-record DAS slope-monitoring evidence}
\runningauthor{Mishra and Ghimire}
\received{}
\pubdiscuss{}
\revised{}
\accepted{}
\published{}
\firstpage{1}
\maketitle
\hypersetup{pdfauthor={Gunjan Kumar Mishra and Bijaya Ghimire},pdfkeywords={distributed acoustic sensing, slope monitoring, grouped evaluation, chronology confounding, event-based evaluation, interval-censored targets}}

\begin{abstract}
$abstract
\end{abstract}

\keywords{distributed acoustic sensing, slope monitoring, grouped evaluation, chronology confounding, event-based evaluation, interval-censored targets}

\introduction

Distributed acoustic sensing (DAS) converts an optical fibre into a dense array of axial-strain observations and now supports applications from seismic imaging to near-surface monitoring \citep{jousset2018,ajofranklin2019,lindsey2021}. A single cable can sample deformation along a slope more densely than conventional point instruments \citep{rossi2022,wang2017,schenato2017}. At Hollin Hill, low-frequency DAS revealed head-scarp straining, rupture-zone development, retrogression, and lobe motion at nanostrain-rate sensitivity \citep{ouellet2024}. That observational richness makes the record valuable for asking how DAS evidence should enter an engineering-warning evaluation.

The statistical unit, however, remains the event rather than the channel or cable section. When one rainfall-triggered sequence is represented by many sensor rows, splitting by sensor can place the same timestamps, rainfall history, and global target in both model fitting and evaluation. The section-specific DAS features are not literal duplicates; the dependence arises because their chronology, target, and global covariates are shared. Classification scores can then answer whether another section reconstructs a known event phase while appearing to answer whether a future landslide is detected. This distinction is consequential for engineering decisions because an operational warning assessment must jointly describe detection timing, exceedance burden, missed events, non-event monitoring, and target provenance \citep{intrieri2012,piciullo2018,staehli2015}.

This paper asks a bounded question: \emph{what can be inferred from finite, multi-sensor DAS records, and which evaluation choices create misleading apparent skill?} It contributes (1) a claim--unit--split protocol for finite-record warning evaluation; (2) a Hollin section-split stress test and retrospective burden analysis with declaration-time persistence and uncertain onset scenarios; and (3) a Brienz grouped-view experiment and partial-catalog episode audit. Hollin is not presented as operational prediction, and Brienz does not validate Hollin timing. The physical-grid ablation is confined to the Supplement.

\section{Background}

\subsection{DAS slope monitoring and warning validation}

DAS response depends on gauge length, cable direction, coupling, and the physical relation between axial strain and the incident wave or deformation field \citep{daley2013,mateeva2014,dean2017,fichtner2022}. Hollin Hill concerns slowly evolving low-frequency strain rate \citep{ouellet2024,ouellet2024data}; Brienz concerns short rock-slope signals amid vehicle, random, and narrow-band noise \citep{kang2024,kang2024data}. A 2026 typhoon case reports public 1 Hz DAS and meteorological data at two confirmed landslide locations, illustrating the emerging opportunity for multi-location evaluation while also showing that weather-correlated disturbance is not automatically landslide-specific \citep{zhu2026}. These process domains differ, but all require explicit grouping, event definitions, and background burden.

Rainfall thresholds and local or territorial landslide early-warning systems have long required explicit treatment of threshold exceedance, missed events, false alarms, warning duration, and decision context \citep{caine1980,guzzetti2008,aleotti2004,baum2010,crosta2003,segoni2018}. Frameworks for local and regional warning systems emphasize that a warning event is not interchangeable with a row-wise classification \citep{intrieri2012,calvello2016,piciullo2017,piciullo2018,piciullo2020}. Displacement-based time-of-failure methods similarly depend on how alarm thresholds are set and on whether apparently accelerating motion is sustained \citep{rose2007,dick2015,carla2017,intrieri2019,carla2019}. These studies motivate our decision to report anchor-relative declaration delay and alert occupancy separately, without turning a pre-anchor alarm into a detection success.

\subsection{Dependent samples, grouped evaluation, and leakage}

Pseudoreplication arises when multiple measurements are analysed as if they were independent experimental units \citep{hurlbert1984,lazic2010}. In predictive modelling, leakage occurs whenever information unavailable for the intended target setting enters fitting, selection, or evaluation \citep{kaufman2012,kapoor2023}. Grouped, temporal, and spatial data require splits that respect the dependence structure \citep{roberts2017,bergmeir2018,cerqueira2020,tashman2000}. Time-series anomaly research has further exposed run-to-failure bias, flawed benchmark composition, and point-adjusted or event scoring that can reward trivial detectors \citep{wu2023,kim2022,liu2024}. A section split can be useful for studying same-time spatial phase reconstruction, but it cannot substitute for future-event or cross-storm validation.

\subsection{Event metrics and uncertain targets}

Precision--recall, ROC, and proper scoring rules summarize row-wise discrimination or probability quality, but they do not by themselves define an alert episode \citep{brier1950,fawcett2006,davis2006,gneiting2007,hand2001,saito2015}. Event-based scoring must define episode merging, tolerance, latency, and burden \citep{molchan1990,tatbul2018}. When onset is known only between observations or from approximate published anchors, interval-censoring principles require the interval to remain visible rather than being converted into artificial temporal precision \citep{turnbull1976,finkelstein1986}. We accordingly report deterministic scenario ranges, not confidence intervals. Empirical day resampling for Brienz is explicitly conditional on the observed monitored days and is not interpreted as population uncertainty. More generally, stating the target setting before fitting is an estimand problem, not just a model-choice problem \citep{hernan2016}.

\section{Finite-record evaluation framework}

We distinguish six conceptual claim levels: in-event description; same-time cross-section reconstruction; future-time performance within a storm; cross-storm performance at one site; cross-event performance; and cross-site prospective performance. Table~\ref{tab:protocol} consolidates them into four broader validation classes and adds partial-catalog agreement as a separate catalog estimand. Before fitting, an evaluation should state its intended claim, independent unit, permissible split, target provenance, non-event support, metric, and prohibited interpretation. The present audit applies this prospective template retrospectively; it does not imply that the case-study analyses were preregistered.

The framework treats sensor replication, same-time target exposure, circular target provenance, overlapping windows, chronology confounding, threshold selection, and domain ambiguity as distinct failure modes. Each generated result carries an estimand label. Table~\ref{tab:protocol} condenses the framework; its ``do not claim'' column is part of the protocol rather than a repeated narrative disclaimer.

\begin{table}[t]
\caption{A prospective evaluation template applied retrospectively in the present audit.}
\label{tab:protocol}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\textwidth}{@{}L{0.16\textwidth}L{0.23\textwidth}L{0.28\textwidth}Y@{}}
\toprule
Intended claim & Valid unit and split & Evidence requirements & Report / do not claim \\
\midrule
Same-record reconstruction & Timestamp or label group; group all replicated views & Disclose sensor-derived targets and shared chronology & Group AP/BAcc and recall / future-event skill \\
Retrospective event description & One slope timestamp and declared episode; forward replay & Sequential pre-event estimation; interval-valued targets & Burden, occupancy, scenario-relative delay / preregistration or false-alarm rate \\
Future-period event detection & Independent episode; forward date split with grouped views & External or blind intervals and representative background & Event match, declaration delay, unmatched burden / window precision as event skill \\
Cross-event or cross-site warning & Independent events, storms, or sites; prospective holdout & Multiple failures and non-failures with independent adjudication & Detection, misses, burden, calibration / rows, channels, seeds, or days as event replicates \\
Partial-catalog agreement & Catalog and DAS episodes; one-to-one assignment & Explicit monitored duration, tolerance, and catalog limitations & Conditional agreement fractions / false positives, F1, or complete-ground-truth precision \\
\bottomrule
\end{tabularx}
\end{table}

\section{Study records}

\subsection{Hollin Hill}

The public Hollin Hill release contains six processed 1 Hz strain-rate NetCDF files, 30 min rainfall observations, ShapeArray records, and channel coordinates in OSGB36 \citep{ouellet2024,ouellet2024data}. The record spans 12 January 2021 11:38:10 to 15 January 14:39:59 UTC and contains one rainfall-triggered slope event. A controlled audit construction created here assigns 5,064 section rows to 844 common sequence endpoints. Each trailing 30 min sequence contains six 5 min frames; 201 endpoints belong to the published head-scarp, rupture-triggering, or peak-deformation phases. This section-split stress test represents a realistic failure mode whenever spatial sensor rows share one chronology and target trajectory. It was not proposed as a benchmark by the field-study authors.

The separate retrospective replay contains $causal_times slope-level timestamps ($causal_hours monitored h) after validity filtering and seven acquisition gaps. Rainfall begins at 13 January 12:00 UTC. Approximate published DAS anchors, deterministic timing intervals, and the ShapeArray-derived movement proxy are described with their provenance in Methods. Figure~\ref{fig:site} shows the public cable geometry and the evaluation sequence used in this audit.

\begin{figure}[!t]
\centering
\includegraphics[width=\textwidth]{figures/figure_1_hollin_site_and_waterfalls.png}
\caption{Site geometry and evaluation framework. (a) Public Hollin Hill cable coordinates; points mark upslope endpoints and arrows the common downslope orientation. (b) The claim--unit--split--target--metric sequence used to determine the allowed interpretation before fitting.}
\label{fig:site}
\end{figure}

\subsection{Brienz}

The Brienz release supplies 1,491 manually labelled groups with 15 augmented views per group, four-class probability outputs, radar intervals, and noise summaries \citep{kang2024,kang2024data}. The classes are C0 vehicle noise, C1 random noise, C2 slope failure, and C3 narrow-band noise. The published protocol fits on 1--14 June 2023 and evaluates from 15 June onward. Radar informed the original label development and is incomplete as a failure catalog; the 97 future-date intervals are therefore a partial sensor reference, not complete ground truth. Table~\ref{tab:counts} distinguishes rows, grouped units, events, and monitored duration for both records.

\begin{table}[!htbp]
\caption{Observation, grouping, event support, and monitored duration. Counts describe data layout rather than independent scientific replicates.}
\label{tab:counts}
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\textwidth}{@{}L{0.22\textwidth}L{0.25\textwidth}L{0.29\textwidth}Y@{}}
\toprule
Component & Records / grouped unit & Event support & Duration \\
\midrule
Hollin section stress test & $section_rows rows / $unique_sequence_times endpoints & One target trajectory; one storm/event & $sequence_hours h \\
Hollin retrospective replay & $causal_times slope timestamps & Same Hollin storm/event & $causal_hours h after gaps \\
Brienz labels & $brienz_views views / $brienz_groups groups & $brienz_date_groups future-date groups & 1--30 June protocol \\
Brienz event replay & $brienz_windows windows / $brienz_detections episodes & $brienz_events partial-catalog intervals over $brienz_days days & $brienz_hours h \\
\bottomrule
\end{tabularx}
\end{table}

\section{Methods}

\subsection{Hollin section-split stress test and clock probes}

We first reproduce the section split. Sections 1--4 form the nominal fitting rows and section 6 the nominal evaluation rows; because global rainfall and labels are copied, all $unique_sequence_times evaluation timestamps also occur in fitting. We then collapse to one row per timestamp and use 6 h calendar blocks with 30 min, 6 h, and 24 h purges. The 24 h setting also removes overlap in the longest rainfall-history feature. These blocked analyses are support diagnostics, not event-generalization estimates, because the positive state is contiguous and most test blocks contain one class.

Clock probes use elapsed hours only: a linear logistic model, a cubic spline of degree 3 with six knots, a depth-4 tree, 1-nearest-neighbour time, and an exact timestamp lookup oracle. A flexible clock can represent a bounded phase interval, unlike a monotone linear score. Perfect oracle reconstruction is expected whenever the same timestamp occurs on both sides of the section split.

The reported DAS-only and DAS-plus-rain stress-test models use six consecutive 5 min frames per endpoint. Each frame is a nearest-neighbour-resampled \(96\times96\) time--channel array, robust-normalized by section over 12 January 2021 11:38:10 through 13 January 05:38:10 UTC (inclusive) and clipped to \(\pm8\). A three-block CNN (8/16/32 channels) produces 48-dimensional frame embeddings; a one-layer 56-unit GRU, 24-unit attention layer, and 32-unit dropout head produce the binary score. The rain variant adds endpoint rainfall over 30 min, 1 h, 6 h, and 24 h through a 16-unit encoder. Sections 1--4 fit the model, section 5 selects the best of six AdamW epochs by average precision, and section 6 is evaluated; batch size is 32, learning rate \(8\times10^{-4}\), weight decay \(10^{-4}\), and seed 42. The rainfall logistic uses the same four rain features, training-set median imputation and standardization, class balancing, and 5,000 maximum iterations on the same section split. A paired sensitivity refits both neural variants for seeds 42, 61, and 101 using either section-specific pre-event parameters or one center and scale pooled only from sections 1--4; the latter never uses sections 5 or 6 to fit normalization. Supplement Sect.~S2.1 gives the exact model, interval, and fitting specification.

\subsection{Trailing-window slope score}

For section \(s\), component \(k\in\{\mathrm{RMS},p95\}\), and score time \(t\), let \(x_{s,k}(t)\) use only samples in \([t-59\,\mathrm{s},t]\). The \(p95\) component is the 95th percentile of absolute strain rate over the section-window cells. Values below \(10^{-30}\) are floored before \(\log_{10}\), and any zero or extremely small MAD is floored at \(10^{-12}\). The normalization-fit segment \(\mathcal N\) defines
\begin{equation}
z_{s,k}(t)=\frac{\log_{10}x_{s,k}(t)-\operatorname{median}_{\mathcal N}(\log_{10}x_{s,k})}{1.4826\,\operatorname{MAD}_{\mathcal N}(\log_{10}x_{s,k})},
\end{equation}
where \(\mathcal N=[\text{12 January 2021 11:38:10},\text{13 January 06:00:00})\) UTC. Threshold calibration uses [13 January 06:00, 10:00) UTC, the untouched background holdout uses [10:00, 12:00) UTC, and rainfall begins at 12:00 UTC. The section score is \(a_s(t)=\max_k z_{s,k}(t)\). The slope-level score is the mean of the two largest available section scores,
\begin{equation}
A(t)=\tfrac12\{a_{(1)}(t)+a_{(2)}(t)\},
\end{equation}
so each timestamp is one slope observation rather than six nominal samples. Requiring two elevated sections reduces sensitivity to an isolated section spike, while retaining a distributed response; it may miss a genuinely local precursor and is therefore treated as a fixed transparent design choice, not an optimized rule. Because top-two order statistics depend on the number of available sections, the generated records include the valid section identities at every timestamp, section-availability summaries around each target and horizon, and sensitivity rows for a fixed complete-section subset, a five-of-six support rule, and conditional-by-support-count calibration.

The primary displayed threshold range is 0.95--0.995, crossed with persistence lengths of 1, 2, 5, 10, and 20 steps. The 0.999 quantile is retained in the complete 25-setting archive only as an exploratory empirical-resolution sensitivity. The illustrative lower and upper levels are the 0.990 and 0.995 quantiles of 13 January 2021 06:00--10:00 UTC ($watch_threshold and $high_threshold robust-score units). NumPy linear quantiles (Hyndman--Fan type 7) are used. With \(n=480\), the 0.995 value interpolates between the fourth- and third-largest scores. The calibration diagnostics therefore report raw exceedance rows and contiguous exceedance clusters; calibration-length and boundary sensitivities support the tail assessment.

Score-series dependence is summarized separately. Let \(x_{ci}\) be score \(i\) in contiguous segment \(c\), and let \(\bar{x}\) be the pooled mean. The biased autocorrelation estimate is
\begin{equation}
\hat\rho_k=\frac{\sum_c\sum_{i=1}^{n_c-k}(x_{ci}-\bar{x})(x_{c,i+k}-\bar{x})}
{\sum_c\sum_{i=1}^{n_c}(x_{ci}-\bar{x})^2},
\end{equation}
so no lag pair crosses an acquisition gap. Lags extend to \(\min(240,\lfloor n/2\rfloor)\). Following Geyer's initial-positive-sequence rule \citep{geyer1992}, define \(\hat P_0=\hat\rho_0+\hat\rho_1=1+\hat\rho_1\) and \(\hat P_j=\hat\rho_{2j}+\hat\rho_{2j+1}\) for \(j\geq1\). Let \(J\) be the last consecutive pair before the first non-positive \(\hat P_j\). Then
\begin{equation}
n_{\mathrm{eff}}=\frac{n}{-1+2\sum_{j=0}^{J}\hat P_j}.
\end{equation}
The calibration segment has no acquisition gap and yields \(n_{\mathrm{eff}}\approx$calibration_ess\). This is a dependence diagnostic for the score series, not an effective sample size for an extreme quantile.

For persistence \(m\) and 30 s stride \(\Delta t\), \(t_{\mathrm{run}}\) is the first threshold exceedance and the causal declaration time is
\begin{equation}
t_{\mathrm{declare}}=t_{\mathrm{run}}+(m-1)\Delta t.
\end{equation}
Thus five-step and 20-step declarations occur 120 and 570 s after run onset. Anchor-relative declaration delay and active-state burden use \(t_{\mathrm{declare}}\); run onset is retained only for retrospective signal description. State terminates below level or at an acquisition gap. Parameters are estimated from sequential pre-rain segments and remain fixed during replay; the overall design is retrospective. The 0.999 quantile is an empirical-resolution diagnostic, and the short background holdout does not estimate a false-alarm rate.

\subsection{Anchor-relative timing, horizons, and label provenance}

Anchor-relative timing uses the first \emph{new declared} exceedance episode whose declaration is at or after the target anchor. An episode declared earlier remains pre-anchor burden even if it crosses the anchor. For every possible 30 s anchor throughout each analyst-defined interval, we report active-at-anchor state, preceding burden, and delay to the next declaration. Fixed 1, 3, 6, and 12 h pre-rupture occupancy is reported separately and is not a true-positive count. Structured output fields retain the earlier \texttt{onset\_detection} and \texttt{latency} names for backward traceability; the article interprets them only as analyst-anchor-relative quantities.

The public analysis notebook is available at \url{https://github.com/smouellet/hhdas}. The inspected commit was\linebreak \texttt{2b6179395531a3f07964cbb2c535e5e2d53bff50}. The notebook plots the event record but contains no recoverable sequence-box coordinates. We therefore use deterministic \(\pm 60\) min intervals around the approximate published anchors: head-scarp onset, 13 January 2021 19:00--21:00 UTC; rupture-zone triggering, 14 January 2021 02:00--04:00 UTC; and peak strain rate, 14 January 2021 11:00--13:00 UTC. The one-hour half-width is an analyst scenario choice for approximate clock descriptions; it is not estimated from the data and is not a confidence interval. Their provenance remains circular with DAS to the degree stated in Table~\ref{tab:targets}.

The separate ShapeArray-derived movement proxy is reconstructed sensor-first. For each lobe, sensors with complete XYZ support form a fixed set. Vector velocity is calculated per sensor before aggregation; the primary statistic is the 90th percentile of sensor speed. Onset requires two consecutive post-rain statistics above the pre-rain median plus 3 unscaled MAD, with 2/3/4-MAD and leave-one-sensor-out sensitivities. ShapeArray is not treated as rupture truth.

\begin{table}[t]
\caption{Target and reference ontology. Independence is stated relative to the evaluated DAS score, not as a claim that sensors measure identical physical constructs.}
\label{tab:targets}
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\textwidth}{@{}L{0.20\textwidth}L{0.31\textwidth}L{0.18\textwidth}Y@{}}
\toprule
Target or reference & Source and definition & Timing / provenance & Independence from evaluated DAS score \\
\midrule
Hollin head-scarp and rupture anchors & DAS; approximate interpretations with analyst \(\pm60\) min scenarios & Interval-valued; analyst scenario & No; DAS-derived \\
Hollin ShapeArray proxy & ShapeArray; two samples above pre-rain median \(+3\) MAD & Observation interval & Separate sensor and score; different construct \\
Brienz C2 labels & Manual slope-failure class groups & Window labels & Not blind; radar informed development \\
Brienz radar intervals & Ground-based radar start/end intervals & Interval-valued partial catalog & Separate sensor; incomplete reference \\
Article confirmation stage & Unreleased adjudication; 54 aggregate confirmations & Individual timings unavailable & Cannot be independently audited \\
\bottomrule
\end{tabularx}
\end{table}

Physical-grid construction and the ten-seed DAS-only preprocessing ablation are documented in the Supplement. They check geometry, masking, and normalization but do not supply independent event evidence or select the replay score.

\subsection{Brienz grouped-view experiment}

The released Brienz table has 1,491 label groups, 15 views per group, and 14,336 features per view. This audit deterministically compacts each view to 448 values: mean and RMS within 16 channel blocks for each of 14 frequency rows. Released view 0 is the first stored view; the release does not establish that it is an unaugmented raw observation. The split is applied only after this released representation exists, so the controlled estimand is downstream sibling-view exposure within the released table. Raw-signal feature construction and any upstream global exposure remain unresolved; Supplement Sect.~S5 provides the information-flow ledger.

All 15 released views remain attached to their manual label group. The broad naive-view, grouped-label, and published-date splits are reported as different estimands. The original controlled experiment fixes one class-stratified partition (seed 20260712) with 373 held-out groups for ten ExtraTrees algorithmic repetitions. A robustness audit instead uses ten independently generated class-stratified group partitions, three independent class-matched removal draws per partition, and fixed model randomness. Evaluation always uses released view 0. The grouped baseline excludes all sibling views. Full exposure includes the other 14 siblings and more fitting rows. Class-matched controls expose 1, 5, or 14 siblings per test group while removing the same number of baseline rows without replacement, preserving fitting-row and class counts. The model uses 160 extremely randomized trees, square-root feature sampling, minimum leaf size two, and class balancing.

\subsection{Brienz protocol reconciliation and episode matching}

The reconciliation ladder separates the released notebook's automatic stage from the article's unreleased manual-confirmation stage, then applies the future-date restriction and a 0.75 audit threshold. A qualifying output has argmax class C2 and \(P(C2)\geq0.75\). Let \(u_i\) be qualifying window-start times on the 20.48 s grid. Adjacent windows merge when \(u_i-u_{i-1}<60\) s; this is start-to-start separation, not silent time. An episode support is \([u_{\mathrm{first}},u_{\mathrm{last}}+25.6\,\mathrm{s}]\), and its first classifier decision is available at \(u_{\mathrm{first}}+25.6\) s.

For radar interval \(R=[r_s,r_e]\), DAS episode \(D=[d_s,d_e]\) is eligible when \(d_e\ge r_s-60\,\mathrm{s}\) and \(d_s\le r_e+60\,\mathrm{s}\). Thus a long episode can be eligible through any support overlap. Pairwise boundary distance is
\begin{equation}
b(R,D)=
\begin{cases}
r_s-d_e,&d_e<r_s,\\
d_s-r_e,&d_s>r_e,\\
0,&\text{otherwise}.
\end{cases}
\end{equation}
Chronologically sorted eligible pairs receive a one-to-one assignment that first maximizes cardinality, then minimizes total \(b\), then total absolute support-start offset; exact residual ties follow chronological indices. The support-start offset \(d_s-r_s\) describes signal support. The first-window-completion offset is \((d_s+25.6\,\mathrm{s})-r_s\); it assumes zero acquisition, computation, and telemetry delay and is neither measured operational latency nor warning lead time. Negative support offsets therefore need not imply an available early decision.

The 108-setting surface is \(3\) probability thresholds \(\times3\) start gaps \(\times3\) tolerances \(\times2\) assignment modes \(\times2\) June-15 policies. The primary 43/97 quantity is maximum-cardinality agreement conditional on the selected episode definition and \(\pm60\) s tolerance. We also report episode confirmation, unmatched episodes per monitored hour, unmatched duration, size/noise strata, daily counts, leave-one-day-out values, and 2,000 calendar-day resamples. The resamples describe the observed days rather than population uncertainty. A separate 5,000-draw temporal null circularly shifts each day's complete episode sequence within monitored support, preserving episode number, durations, within-day relative spacing, radar intervals, and the one-to-one matching rule. It tests whether temporal alignment exceeds that expected from the observed clustering; it does not create independent events or estimate out-of-sample detection probability.

\section{Results}

\subsection{Hollin timestamp reuse and clock probes}

The 5,064 Hollin rows are six section-indexed observations at each of 844 endpoints: DAS features differ, while timestamp, target, and global covariates are shared. All 844 nominal section-6 timestamps occur in the section 1--4 fitting rows. The actual DAS-only temporal model reaches AP 0.514 and the DAS-plus-rain model AP 0.982 on section 6, but these remain same-time cross-section estimates. The rainfall logistic reaches AP $rain_ap. The spline reaches AP $spline_ap and the tree, 1-nearest-neighbour, and timestamp oracle reach 1.00. These probes demonstrate vulnerability to chronology reconstruction; they do not establish the fitted neural model's decision mechanism.

Purging removes endpoint overlap, but it does not manufacture event support: only $supported_folds of $blocked_folds six-hour test blocks contain both target classes at each of the 30 min, 6 h, and 24 h purges. At 24 h, only $purge24_train_supported of $blocked_folds folds also retain both classes in fitting. Paired normalization transfer is likewise model- and seed-dependent: pooled training-section parameters change DAS-only BAcc by $norm_das_min--$norm_das_max and DAS-plus-rain BAcc by $norm_rain_min--$norm_rain_max across three paired seeds. Neither sensitivity supplies independent-event evidence. Table~\ref{tab:leakage} reports the intervention-specific estimands, and Fig.~\ref{fig:leakage} shows the complete ladder.

\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/figure_2_leakage_ladder.png}
\caption{Leakage ladder for Hollin Hill. Replicated section rows reduce to unique timestamps (left). Under the section split, global rainfall and flexible clock probes reconstruct the repeated target trajectory (centre). Purged time blocks remove exact endpoint overlap, but only two test folds contain both classes at every purge duration; the 24 h purge further reduces fitting support (right). Empty-class folds are not pooled into a generalization score.}
\label{fig:leakage}
\end{figure}

\begin{table}[H]
\caption{Leakage interventions and conditional results. AP is average precision; BAcc is balanced accuracy; \(\Delta\) is exposed minus grouped baseline on identical evaluation rows.}
\label{tab:leakage}
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\textwidth}{@{}L{0.18\textwidth}L{0.31\textwidth}L{0.18\textwidth}Y@{}}
\toprule
Construction & Split / intervention and support & Result & Interpretation \\
\midrule
Hollin section split & Rainfall logistic; $unique_sequence_times/$unique_sequence_times times reused & AP $rain_ap; BAcc $rain_bacc & Shared rainfall and target chronology \\
Hollin section split & Cubic-spline clock; same times reused & AP $spline_ap; BAcc $spline_bacc & Flexible time reconstructs phase \\
Hollin section split & Timestamp oracle; same times reused & AP/BAcc 1.000 & Exact same-time target exposure \\
Hollin blocked time & 6 h blocks; 30 min--24 h purges; 0 endpoint overlaps & $supported_folds/$blocked_folds mixed test folds & One event leaves inadequate class support \\
Brienz paired control & Full sibling exposure; ten grouped partitions & median \(\Delta\)BAcc $partition_full_median ($partition_full_min--$partition_full_max) & Positive in $partition_full_positive/10 partitions \\
Brienz paired control & One sibling; size/class matched & median \(\Delta\)BAcc $partition_one_median ($partition_one_min--$partition_one_max) & Positive in $partition_one_positive/10 partitions \\
Brienz published dates & Group all 15 views; 0 group overlap & BAcc $date_bacc & Future-date group estimand only \\
\bottomrule
\end{tabularx}
\end{table}

\subsection{Hollin burden and anchor-state results}

The replay has $causal_times unique score times and $causal_hours monitored h, including $post_rain_hours h after rainfall. The background holdout contains $watch_background_minutes min of lower and $high_background_minutes min of upper exceedance; this is only short-record behavior. Post-rain valid sections range from $valid_section_min to $valid_section_max, with complete support for $complete_section_fraction\% of times. The 0.95--0.995 threshold--persistence surface is primary; 0.999 remains an exploratory archived sensitivity. The illustrative 0.990/0.995 traces occupy $watch_burden/$high_burden h ($watch_occupancy/$high_occupancy\%) after rainfall in $watch_episodes/$high_episodes episodes. Timing is not summarized as a precise post-rupture delay: Fig.~\ref{fig:pareto} evaluates every possible anchor throughout the rupture interval and shows the discontinuity when an episode changes from a future declaration to active-at-anchor burden.

At the rupture point anchor, both illustrative exceedance states have zero occupancy in fixed 1, 3, 6, and 12 h horizons. Across the full 14 January 2021 02:00--04:00 UTC anchor interval, however, early scenarios await a new episode whereas late scenarios begin inside an existing episode (Table~\ref{tab:causal}). The latter state is burden/coverage, not detection. Guaranteed occupancy is zero, while non-zero occupancy is possible for $lower_horizon_nonzero\% of lower-level and $upper_horizon_nonzero\% of upper-level anchor scenarios; the complete horizon matrix is in the Supplement. The sensor-first 3-MAD ShapeArray proxy is $saa_start--$saa_end UTC and follows the DAS-derived peak interval rather than establishing an independent pre-rupture warning. The score is strongly associated with rainfall and cannot separate movement from hydrological strain, temperature, coupling, or common-mode environmental response because no rainfall-without-failure period exists. Section-localization summaries are therefore descriptive, not attribution of mechanism.

\begin{table}[!htbp]
\caption{Rupture-anchor state segments on 14 January 2021 (UTC). Run onset is the first threshold exceedance and is available only retrospectively; declaration follows the fifth consecutive exceedance, 120 s later. State and anchor-relative delay use declaration time. Scenario segments are exhaustive deterministic timings, not probability or confidence intervals.}
\label{tab:causal}
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}L{0.13\textwidth}L{0.19\textwidth}L{0.18\textwidth}L{0.22\textwidth}Y@{}}
\toprule
Level & Anchor scenario & State at anchor & Run onset / declaration & Quantity \\
\midrule
$interval_state_rows
\bottomrule
\end{tabularx}
\end{table}

Fig.~\ref{fig:causal} aligns the finite record without assigning causal meaning to the score. Fig.~\ref{fig:pareto} shows burden trade-offs and continuous onset-scenario timing; it does not select a setting against the event.

\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/figure_3_hollin_causal_replay.png}
\caption{Retrospective Hollin replay with rainfall, the slope-level DAS score, and a separate ShapeArray-derived movement proxy. DAS windows are strictly trailing, and normalization and thresholds are estimated from sequential pre-rain segments; the overall protocol was designed retrospectively. Markers show declaration after five consecutive exceedances, not backdated run onset. Shading denotes deterministic anchor scenarios. Acquisition gaps remain unmonitored and reset persistence.}
\label{fig:causal}
\end{figure}

\clearpage

\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{figures/figure_4_hollin_alert_pareto.png}
\caption{Burden and continuous anchor-scenario timing. Panel (a) shows post-rain exceedance burden for the full archived quantile--persistence surface; 0.999 is exploratory. Panel (b) shows declaration delay from the exact 13 January 2021 20:00 UTC head-scarp point anchor. Panel (c) evaluates every possible anchor in the 14 January 2021 02:00--04:00 UTC rupture scenario; an already declared episode is pre-anchor burden, not a new declaration.}
\label{fig:pareto}
\end{figure}

\subsection{Brienz grouped-view and episode results}

The broad Brienz splits change both leakage and test composition, so their BAcc values ($naive_bacc, $grouped_bacc, and $date_bacc) are different estimands. In the ten-partition robustness audit, the full 14-sibling contrast has median \(\Delta\)BAcc $partition_full_median (range $partition_full_min--$partition_full_max) and is positive in $partition_full_positive/10 partitions. Size/class-matched medians are $partition_one_median, $partition_five_median, and $partition_fourteen_median for 1, 5, and 14 exposed siblings; the one-sibling range is $partition_one_min--$partition_one_max and is positive in $partition_one_positive/10 partitions. The original fixed-partition ten-seed means ($paired_bacc_delta for full exposure and $paired_size_bacc_delta for one matched sibling) remain archived as optimization sensitivity, not scientific replication. The full contrast combines sibling exposure with additional fitting rows, and all inference is confined to the released feature table because upstream representation exposure is unresolved.

The released notebook's automatic stage rerun contains 727 radar events, 993 C2 windows, 295 matched radar events (0.406), and 896 radar/day-rule window hits (0.902). The article adds manual confirmation of 54 of the remaining 97 windows, giving 950/993 (0.957); those individual adjudications are not released, so we do not claim to reproduce that manual stage. After future-date restriction and the primary episode protocol, $brienz_detections episodes are compared with $brienz_events radar-catalog intervals. Maximum-cardinality matching gives $brienz_matched/$brienz_events conditional agreements (catalog fraction $brienz_probability) and pairs $brienz_matched_detections/$brienz_detections DAS episodes (radar-confirmation fraction $brienz_precision). The temporal null gives a median of $null_all_median matches (95\% range $null_all_low--$null_all_high) versus 43 observed, with empirical \(p=$null_all_p\). Excluding 15 June gives $null_excl_observed observed versus a null median of $null_excl_median (95\% range $null_excl_low--$null_excl_high; \(p=$null_excl_p\)), showing alignment beyond the preserved within-day clustering without implying event independence. Median support-start offset is $brienz_support_offset s, whereas the median first-window-completion offset is $brienz_completion_offset s after adding the 25.6 s window duration; the latter excludes acquisition, processing, and telemetry delay. There are $brienz_unmatched unconfirmed episodes, or $brienz_unmatched_rate per monitored hour; they are not labelled false detections. Table~\ref{tab:brienz} reports the conditional episode results, and Fig.~\ref{fig:brienz} shows their temporal and stratified context. The complete reconciliation ladder and 108-setting sensitivity surface are supplied.

\begin{table}[!htbp]
\caption{Brienz episode-level partial-catalog results overall and by radar-event size. Agreement is matched/catalog events (fraction). Negative support offsets begin before the radar interval. The first-window-completion offset adds the 25.6 s window but excludes acquisition, processing, and telemetry delay. Timing values are median [IQR] in seconds.}
\label{tab:brienz}
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\textwidth}{@{}L{0.18\textwidth}L{0.24\textwidth}L{0.29\textwidth}Y@{}}
\toprule
Stratum & Catalog agreement & Support-start offset & First-window completion offset \\
\midrule
$brienz_main_rows
\bottomrule
\end{tabularx}

\vspace{2pt}
\parbox{\textwidth}{\scriptsize Overall DAS-episode radar-confirmation fraction: $brienz_precision. The $brienz_unmatched unconfirmed episodes contribute $brienz_unmatched_duration_rate h of unmatched episode state per monitored hour. Overall episode duration is $brienz_episode_duration_median s (90th percentile $brienz_episode_duration_q90 s). The 2,000 day-resampling range is an empirical sensitivity, not a population confidence interval.}
\end{table}

\begin{figure}[!t]
\centering
\includegraphics[width=\textwidth]{figures/figure_5_brienz_event_replication.png}
\caption{Brienz second-dataset triangulation. (a) Future-date C2 probabilities with merged DAS episodes, radar starts, and the timing-preserving null summary. (b) BAcc differences across ten class-stratified label-group partitions; each point is one partition after averaging its three removal draws. (c) Conditional radar-catalog agreement by event-size and pre-event RMS-noise strata.}
\label{fig:brienz}
\end{figure}

\section{Discussion}

\subsection{What the Hollin benchmark estimates}

The central result is not that rainfall or a clock is an excellent predictor. It is that the section split exposes the same target trajectory at the same timestamps. The flexible probes and oracle make that estimand visible. A high score under this protocol measures within-event chronology or spatial phase reconstruction. It cannot estimate future-event detection probability, cross-storm calibration, or an operational false-alarm rate. Collapsing evaluation rows after fitting is also insufficient because the repeated timestamp has already entered fitting.

The forward-only retrospective replay answers a narrower question: after sequential pre-rain fitting, calibration, and holdout, when would this statistic have exceeded fixed levels during the observed record, and at what burden? It is not causal inference and its design is retrospective. Continuous anchor sensitivity prevents an episode that crosses an uncertain interval from being relabelled as a precise detection success.

\subsection{Target provenance and physical interpretation}

The head-scarp and rupture anchors remain partly circular because published DAS evidence helped define them. Their intervals are analyst scenarios, not confidence bounds. Sensor-first ShapeArray velocity moves the 3-MAD proxy to $saa_start--$saa_end; this change from the earlier maximum-first calculation demonstrates sensitivity to proxy construction. Its hourly sampling, fixed-sensor choice, p90 aggregation, MAD floor, and leave-one-sensor-out results remain visible. Stronger studies should preregister targets from blind field observations, radar, GNSS, pore pressure, or independent expert annotation.

\subsection{Second-dataset triangulation and evaluation implications}

Brienz shows that the evaluation critique is not confined to the Hollin construction. Partition-level controls quantify sibling-view exposure, while the date split asks a separate temporal-shift question. The temporal null shows that the observed episode--radar alignment is much stronger than expected after preserving the observed within-day episode clustering and monitored support. It remains an association within one collapse sequence: the 97 radar intervals are not 97 independent geotechnical validation events. Partial-catalog terminology prevents unmatched DAS episodes from being treated as known false positives.

Day sensitivity is dominated by 15 June. Resampling 16 consecutive dates cannot create new collapse mechanisms, background regimes, or sites; its percentile range is therefore not inferential uncertainty. Engineering decisions require multiple failure and non-failure periods, explicit costs for missed and prolonged exceedances, and thresholds frozen before deployment.

\subsection{Limitations and evidence needed next}

Hollin Hill supplies one rainfall episode and one interpreted process sequence. There are no independent non-failure storms, and the background record is short. The transparent score is not claimed optimal. Its top-two aggregation can suppress a genuinely local one-section precursor, while reducing sensitivity to isolated section noise; the availability records show the section support under which that order statistic is evaluated. The ShapeArray rule is an audit target with hourly resolution.

Brienz concerns a different rock-slope process and signal band. Radar intervals are an external sensing reference but informed the original labels, so this is an episode-level replication of evaluation effects rather than sensor-blind discovery. The released feature table predates every split available to this audit; view 0 is merely the first released view, and raw-signal feature construction cannot be reconstructed from the release. One-to-one matching prevents a single DAS episode from crediting multiple radar events. Operational claims would additionally require multiple failures and non-failures, independent targets, long background monitoring, and fixed event-level partitions.

\conclusions

Sensor-dense records can look large while containing one target trajectory. At Hollin Hill, a section split repeats every evaluated timestamp in fitting, and flexible clock or exact-time probes reconstruct the labels; longer purges and transferred normalization do not create event independence. In the pre-rain-fixed replay, point-anchor rupture-horizon occupancy is zero and is not guaranteed across the anchor interval; late scenarios instead begin within pre-existing burden. At Brienz, sibling-view effects persist across grouped partitions and episode--radar alignment exceeds a timing-preserving null, but both findings remain conditional on one released feature table and one clustered collapse sequence.

The practical lesson is procedural: count events and unique times before windows; separate detection from horizon occupancy; preserve interval-valued provenance; freeze parameters before replay; report the complete burden surface; group augmented observations; and compare episodes with qualified external references. These safeguards prevent one event from being mistaken for a validation cohort.

\codedataavailability{Hollin Hill data are available from Zenodo (\url{https://doi.org/10.5281/zenodo.8356348}), and Brienz data from EnviDat (\url{https://doi.org/10.16904/envidat.541}). Version-controlled analysis source is available at \url{https://github.com/mgunjan67/das-himalayan-geohazard-ai}. The exact frozen source-and-results snapshot used here is submitted for peer review as the review asset \texttt{NHESS\_DAS\_Audit\_REVIEW\_ASSET\_2026-07-18.zip}; it contains the configuration, structured results, commands, SHA-256 checksums, source, tests, environment locks, and number provenance. The reproducible tensor cache is represented by metadata and a checksum. Analyses use NumPy, SciPy, scikit-learn, PyTorch, and xarray \citep{harris2020,virtanen2020,pedregosa2011,paszke2019,hoyer2017}.}

\authorcontribution{GKM conceived and led the study, developed the methodology and software, curated and formally analysed the data, performed validation and visualization, and wrote and finalized the manuscript. BG independently reviewed the methodology, results, and scientific interpretation and contributed to validation and manuscript revision. Both authors approved the submitted manuscript and accept responsibility for their contributions.}

\competinginterests{The authors declare no conflict of interest.}

\begin{acknowledgements}
The authors thank the Hollin Hill and Brienz investigators for making their data and analysis materials publicly available. No external funding was received.
\end{acknowledgements}

\sloppy
\hbadness=10000
\bibliographystyle{copernicus}
\bibliography{references}

\end{document}
"""
)


SUPPLEMENT_TEMPLATE = Template(
    r"""
\documentclass[nhess, manuscript]{copernicus}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\begin{document}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thesubsection}{S\arabic{section}.\arabic{subsection}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}

\begin{abstract}
This supplement documents label provenance, purge and normalization sensitivities, physical preprocessing, the complete threshold--persistence surface, Brienz information flow, grouped-partition robustness, the temporal null, and reproducibility assertions. It contains no additional Hollin performance claim beyond the single observed event.
\end{abstract}

\section{Label provenance}

The public Hollin analysis notebook is available at \url{https://github.com/smouellet/hhdas}. The inspected commit was\linebreak \texttt{2b6179395531a3f07964cbb2c535e5e2d53bff50}. It plots selected channels over the event record but provides no explicit sequence-box coordinates. Table~\ref{tab:s1-provenance} therefore records deterministic scenario intervals around approximate anchors. These ranges are not confidence intervals.

\begin{table}[ht]
\caption{Target provenance and independence.}
\label{tab:s1-provenance}
\centering\small
\begin{tabularx}{\textwidth}{@{}lYYY@{}}
\toprule
Target & Interval (UTC) & Provenance class & Independence \\
\midrule
Head-scarp onset & 13 Jan 2021 19:00--21:00 UTC & Approximate published point \(\pm\)60 min & Circular with DAS input \\
Rupture-zone trigger & 14 Jan 2021 02:00--04:00 UTC & Approximate published point \(\pm\)60 min & Circular with DAS input \\
Peak strain rate & 14 Jan 2021 11:00--13:00 UTC & Approximate published point \(\pm\)60 min & Circular with DAS input \\
ShapeArray onset & $saa_start--$saa_end UTC & Two consecutive samples above pre-rain median + 3 unscaled MAD & Separate from evaluated DAS score \\
\bottomrule
\end{tabularx}
\end{table}

The ShapeArray calculation is repeated independently for each lobe and for 2-, 3-, and 4-MAD thresholds (Table~\ref{tab:s2-saa}). The onset interval starts at the observation preceding the first exceedance and ends at the second, confirming exceedance. This preserves the hourly sampling uncertainty rather than assigning a false point time.

\begin{table}[ht]
\caption{ShapeArray onset sensitivity. Thresholds use pre-rain data only.}
\label{tab:s2-saa}
\centering\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrlll@{}}
\toprule
Lobe & MAD & Threshold (\(10^{-5}\) m s\(^{-1}\)) & Onset interval & Detected & Primary lobe \\
\midrule
$saa_sensitivity_rows
\bottomrule
\end{tabular*}
\end{table}

\section{Replay and physical preprocessing assertions}

\subsection{Stress-test model specification}

The section-split neural inputs are six trailing 5 min frames at 5 min stride. Each frame is nearest-neighbour resampled to \(96\times96\), robust-normalized separately by cable section using all finite samples from 12 January 2021 11:38:10 through 13 January 05:38:10 UTC (inclusive), and clipped to \(\pm8\). The frame encoder has convolutional channels 8, 16, and 32 with kernels 5, 3, and 3, batch normalization, GELU activation, two max-pooling stages, global average pooling, and a 48-unit projection. A one-layer 56-unit GRU is pooled by a 24-unit attention network and passed through a 32-unit head with dropout 0.25. The rain variant encodes endpoint rainfall totals over 30 min, 1 h, 6 h, and 24 h into 16 units before concatenation. Rain covariates are standardized from sections 1--4 only. Both models use class-weighted binary cross-entropy, AdamW (learning rate \(8\times10^{-4}\), weight decay \(10^{-4}\)), batch size 32, seed 42, and at most six epochs; section 5 validation average precision selects the epoch and section 6 is the reported test. The rainfall logistic uses those four totals, training-set median imputation and standardization, class balancing, seed 42, and 5,000 maximum iterations on the same 1--4/6 split. These models estimate same-event cross-section reconstruction only.

The blocked sensitivity uses 6 h test blocks and removes fitting endpoints within 30 min, 6 h, or 24 h of each block. The 24 h purge also covers the longest rainfall-history support. Table~\ref{tab:s-purge} reports class support without pooling empty-class folds.

\begin{table}[ht]
\caption{Hollin purge sensitivity. Test and train support count folds containing both target classes.}
\label{tab:s-purge}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rrrrl@{}}
\toprule
Purge (h) & Blocks & Mixed test & Mixed train & Removes 24 h rain support \\
\midrule
$purge_rows
\bottomrule
\end{tabular*}
\end{table}

The paired normalization sensitivity refits both neural variants on the same GPU for seeds 42, 61, and 101. Section-specific parameters use each section's pre-event segment, including the evaluation section. The transferred alternative pools robust centers and scales only across sections 1--4 and applies them unchanged to sections 5 and 6. Table~\ref{tab:s-normalization-transfer} reports transferred minus section-specific differences; the sign changes across models or seeds, so this is sensitivity rather than model selection.

\begin{table}[ht]
\caption{Paired normalization-transfer sensitivity. Ranges span the three paired seeds.}
\label{tab:s-normalization-transfer}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
Model & Seeds & \(\Delta\)BAcc range & \(\Delta\)AP range \\
\midrule
$normalization_transfer_rows
\bottomrule
\end{tabular*}
\end{table}

\subsection{Replay chronology controls}

Every transparent score uses a 60 s trailing window and is emitted at its final sample. Normalization fitting uses [12 January 2021 11:38:10, 13 January 06:00:00) UTC, threshold calibration uses [13 January 06:00, 10:00) UTC, and the background holdout uses [13 January 10:00, 12:00) UTC. The latest threshold-calibration input is $calibration_max UTC, before rainfall at 13 January 2021 12:00 UTC. Seven acquisition gaps split the persistence stream. No score, normalization parameter, or threshold uses a later timestamp than the state it supports. Anchor-relative timing requires a new alert-episode start after the scenario anchor; an episode already active at that anchor is retained as pre-anchor burden.

\begin{table}[ht]
\caption{Design provenance for the fixed retrospective replay. ``Selected using event timing'' refers to rupture-time outcome selection, not to whether the design was chosen during a retrospective study.}
\centering\tiny
\setlength{\tabcolsep}{2pt}
\begin{tabularx}{\textwidth}{@{}L{0.13\textwidth}L{0.16\textwidth}L{0.24\textwidth}L{0.13\textwidth}Y@{}}
\toprule
Choice & Value & Basis & Selected using event timing? & Sensitivity or caveat \\
\midrule
$design_provenance_rows
\bottomrule
\end{tabularx}
\end{table}

\begin{table}[ht]
\caption{Section availability and monitoring support. Complete support is the fraction of score timestamps with all six sections valid.}
\centering\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}Yrrrr@{}}
\toprule
Window & Timestamps & Valid sections & Complete support \% & Distinct section sets \\
\midrule
$availability_rows
\bottomrule
\end{tabularx}
\end{table}

\begin{table}[ht]
\caption{Top-two aggregation sensitivity to section support.}
\centering\tiny
\setlength{\tabcolsep}{2pt}
\begin{tabularx}{\textwidth}{@{}L{0.28\textwidth}rrrrY@{}}
\toprule
Variant & Usable times & Threshold rows & Lower-state burden h & 6 h occupancy & Status \\
\midrule
$availability_sensitivity_rows
\bottomrule
\end{tabularx}
\end{table}

The physical artifact contains $physical_records records with shape 60 by 38 in \(\mathrm{s}^{-1}\), plus an equal-sized Boolean mask. Time blocks are arithmetic means over five 1 s samples. Distance blocks use the public along-cable coordinate and 4 m bins after orienting from high to low elevation. Sections shorter than 152 m are padded; the longest section extends $tail_m m beyond the common support. No future-value interpolation fills a missing cell.

\section{DAS-only preprocessing ablation}

A small masked autoencoder is fitted only before 13 January 06:00. A held-out pre-rain interval from 06:00 to 12:00 sets the 99th percentile reconstruction threshold. The ablation compares two representations and two normalization modes with identical ten paired seeds. It is an algorithmic-sensitivity experiment, not a multi-event uncertainty analysis.

The representation changes both timing and burden. The pooled physical grid gives mean burden $physical_pooled_burden h and mean anchor-relative declaration delay $physical_pooled_latency h, compared with $square_pooled_burden h and $square_pooled_latency h for the pooled 96 by 96 square. The physically scaled grid is therefore not declared superior: it preserves a 5 s by 4 m receptive field and mask, but the single event cannot identify a deployable preprocessing choice.

\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/figure_s2_physical_representation_comparison.png}
\caption{The same section-4 trailing window under the physical 5 s by 4 m representation and the legacy nearest-neighbour square, before and after section-specific pre-rain robust normalization. White cells are masked. The square changes the sampling geometry; normalization does not restore physical scale.}
\label{fig:s1}
\end{figure}

\begin{table}[ht]
\caption{Ten-seed preprocessing summary. Mean and SD describe algorithmic variability only.}
\centering\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
Representation & Norm. & Seeds & Burden h, mean (SD) & Delay h, mean (SD) & 6 h occupancy \\
\midrule
$physical_summary_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/figure_s1_physical_ablation_seeds.png}
\caption{Every random-seed repetition for the DAS-only preprocessing ablation. Each condition contains the same ten seed identifiers. No confidence bars are shown.}
\label{fig:s2}
\end{figure}

\section{Threshold--persistence surface}

The primary displayed range contains the 20 combinations of pre-rain quantiles 0.95--0.995 and five persistence lengths. The complete archived surface also retains five 0.999 rows as exploratory empirical-resolution sensitivities. The generated CSV records calibration burden, post-rain burden, delay to a new post-anchor episode, pre-anchor burden, and fixed 6 h rupture-horizon occupancy. No row is ranked against rupture timing. At the rupture point anchor every 6 h occupancy is zero. The 0.995 trace is illustrative because the calibration segment has approximate effective sample size $calibration_ess; it is not treated as a stable tail estimate. ``Pre-rain-fixed'' means that fitted parameters remained frozen during replay, not that the retrospective design was preregistered.

\begin{table}[ht]
\caption{Complete fixed surface summarized by threshold quantile. Ranges span persistence settings.}
\centering\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rrrr@{}}
\toprule
Quantile & Persistence steps & Burden range h & Head-point delay range h \\
\midrule
$pareto_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[ht]
\caption{Fixed rupture-horizon occupancy across 241 possible onsets from 14 January 2021 02:00--04:00 UTC. The point anchor is 03:00 UTC. Guaranteed and maximum are the minimum and maximum scenario occupancies; values are not true-positive rates.}
\label{tab:s-horizons}
\centering
\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Level & Horizon (h) & Point anchor & Guaranteed & Non-zero scenarios (\%) & Maximum \\
\midrule
$horizon_rows
\bottomrule
\end{tabular*}
\end{table}

\section{Brienz split and event details}

All grouped and date protocols keep the 15 augmented views together. The published-date test contains $brienz_date_groups label groups, all dated on or after 15 June 2023. One label timestamp at 31 May 2023 23:59:57.120 UTC is outside the literal 1 June training boundary and is excluded, leaving $brienz_date_train_groups training groups. Table~\ref{tab:s-info-flow} identifies where splitting enters the released processing chain and where upstream exposure cannot be recovered.

\begin{table}[!htbp]
\caption{Brienz information-flow ledger. Exposure status is bounded by the public release.}
\label{tab:s-info-flow}
\centering\scriptsize
\begin{tabularx}{\textwidth}{@{}L{0.20\textwidth}L{0.18\textwidth}L{0.25\textwidth}Y@{}}
\toprule
Stage & Unit & Dimensions & Exposure status \\
\midrule
$information_flow_rows
\bottomrule
\end{tabularx}
\end{table}

The event replay contains $brienz_events radar events and $brienz_detections merged DAS episodes over $brienz_hours monitored h. A qualifying output has argmax C2 and probability at least 0.75. Outputs represent 25.6 s windows on a 20.48 s start grid. An episode runs from the first qualifying start through the end of the final qualifying window, and starts merge only when their start-to-start separation is strictly less than 60 s. An episode is eligible when its support intersects a radar interval expanded by 60 s at each boundary. Maximum-cardinality one-to-one assignment then minimizes boundary distance and absolute support-start offset lexicographically and is invariant to input row order. Support-start offset is DAS support start minus radar start; the first-window-completion offset adds 25.6 s but excludes acquisition, processing, and telemetry delay. Five-minute aggregation is used only in Figure 5. The primary setting uses no date-level exception.

\begin{table}[!htbp]
\caption{Brienz split support and grouped metrics.}
\centering\scriptsize
\begin{tabularx}{\textwidth}{@{}lrrrrY@{}}
\toprule
Protocol & Train & Test & Overlap & BAcc & Estimand \\
\midrule
$brienz_split_rows
\bottomrule
\end{tabularx}
\end{table}

\begin{table}[!htbp]
\caption{Complete Brienz partial-catalog results by radar-event size and pre-event RMS-noise stratum. Agreement is matched/catalog events (fraction); timing values are median [IQR] in seconds. Size bins are [0,2.5), [2.5,3.0), and [3.0,10.0].}
\label{tab:s-brienz-strata}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}L{0.18\textwidth}L{0.24\textwidth}L{0.29\textwidth}Y@{}}
\toprule
Stratum & Catalog agreement & Support-start offset & First-window completion offset \\
\midrule
$brienz_supplement_rows
\bottomrule
\end{tabularx}
\end{table}

The original paired test uses one class-stratified partition (seed 20260712), the same 373 held-out groups, and released view 0 for evaluation in every condition (C0/C1/C2/C3 test counts 198/31/96/48). The grouped baseline and each 1/5/14-sibling size-matched exposure control contain 16,770 fitting rows with class counts 8,910/1,380/4,320/2,160; the full 14-sibling exposure contains 21,992 rows with counts 11,682/1,814/5,664/2,832. Removed baseline rows are sampled without replacement within class and fixed before the ten model-seed repetitions. Table~\ref{tab:s-paired-summary} retains those algorithmic-sensitivity means. The stronger robustness check repeats the group partition ten times, uses three removal draws per partition, and fixes model randomness; Table~\ref{tab:s-partitions} therefore uses the label-group partition as its variation unit. The structured CSV files retain every confusion matrix and class recall.

\begin{table}[!htbp]
\caption{Paired sibling-exposure contrasts. SD and range describe algorithmic variability, not scientific replication.}
\label{tab:s-paired-summary}
\centering\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Contrast & Exposed rows & Baseline rows & Mean \(\Delta\)BAcc & SD & Range \\
\midrule
$paired_summary_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[!htbp]
\caption{Grouped-partition robustness. Ranges span partition-level mean differences after averaging three class-matched removal draws.}
\label{tab:s-partitions}
\centering\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
Exposure & Partitions & Median \(\Delta\)BAcc & Range & Positive partitions \\
\midrule
$partition_robustness_rows
\bottomrule
\end{tabular*}
\end{table}

The temporal null applies one common circular shift to each day's complete episode sequence, preserving episode count, duration, relative spacing, monitored support, and radar intervals. Table~\ref{tab:s-temporal-null} reports all event-size strata. The empirical probability is \((1+\#\{N_{\mathrm{null}}\geq N_{\mathrm{obs}}\})/(5000+1)\); it is a conditional timing test, not an event-generalization probability.

\begin{table}[!htbp]
\caption{Timing-preserving Brienz temporal null. Null values are median [2.5th, 97.5th percentile] matched radar events.}
\label{tab:s-temporal-null}
\centering\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
Policy & Size stratum & Radar events & Observed & Null matches & Empirical \(p\) \\
\midrule
$temporal_null_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[!htbp]
\caption{Reconciliation of the article, released notebook automatic stage, and audit interventions. The article's 54 manual confirmations are not individually released.}
\centering\tiny
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
Stage & C2 threshold & Radar & DAS units & Radar matched & Automatic hits & Manual added & DAS confirmation \\
\midrule
$brienz_reconciliation_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[!htbp]
\caption{Complete future-date daily counts and leave-one-day-out (LODO) catalog-match fraction. Match entries are numerator/denominator.}
\centering\tiny
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Date (UTC) & Radar match & DAS confirmed & Unconfirmed DAS & Monitored h & LODO radar match \\
\midrule
$brienz_daily_rows
\bottomrule
\end{tabular*}
\end{table}

\begin{table}[!htbp]
\caption{Brienz strict one-to-one sensitivity summarized by C2 threshold. Ranges span merge gaps of 30, 60, and 120 s and match tolerances of 30, 60, and 120 s.}
\centering\scriptsize
\begin{tabularx}{\textwidth}{@{}L{0.11\textwidth}YYYY@{}}
\toprule
C2 threshold & Catalog match fraction & Radar-confirmation fraction & Unconfirmed episodes & Detection-state h \\
\midrule
$brienz_sensitivity_table_rows
\bottomrule
\end{tabularx}
\end{table}

The full Brienz sensitivity CSV contains $brienz_sensitivity_rows combinations, including one-to-one versus many-to-one matching and a labelled day-level 15 June sensitivity. The latter is reported only as a sensitivity to sustained activity on that date, not as the headline strict estimand. Removing 15 June changes the catalog match fraction to $june15_loo_probability; the day contributes $june15_event_fraction\% of the radar-event count.

\clearpage
\section{Reproducibility assertions}

The test suite and artifact generator verify: one global rainfall/label value per timestamp; zero prohibited timestamp overlap at every purge; ordered target intervals; exact reporting of events, storms, unique times, monitored hours, and overlapping frames; no future input in an alert; no credit for a pre-anchor episode; pre-rain-only normalization and thresholds; transferred normalization fitted without held-out sections; grouped Brienz views; future-date Brienz tests; ten grouped partitions; 5,000 temporal-null draws per policy; 2,000 empirical calendar-day resampling rows; ten paired seeds per physical-preprocessing condition; and five main figures plus six main tables. The command manifest and SHA-256 inventories are included in the release candidate.

\end{document}
"""
)


def _make_context(config: dict[str, Any]) -> tuple[dict[str, str], dict[str, object]]:
    report = _project_path(config["revision"]["output_root"])
    counts = pd.read_csv(report / "table_1_hollin_independence_counts.csv")
    leakage = pd.read_csv(report / "table_2_hollin_leakage_ladder.csv")
    support = pd.read_csv(report / "hollin_block_support.csv")
    causal = pd.read_csv(report / "table_3_hollin_causal_replay.csv")
    interval_states = pd.read_csv(report / "hollin_interval_state_summary.csv")
    thresholds = pd.read_csv(report / "hollin_fixed_thresholds.csv")
    availability = pd.read_csv(report / "hollin_section_availability.csv")
    monitoring_support = pd.read_csv(report / "hollin_target_monitoring_support.csv")
    availability_sensitivity = pd.read_csv(report / "hollin_top_two_availability_sensitivity.csv")
    provenance = pd.read_csv(report / "hollin_label_provenance.csv")
    saa_sensitivity = pd.read_csv(report / "hollin_shapearray_onset_sensitivity.csv")
    pareto = pd.read_csv(report / "hollin_alert_pareto_surface.csv")
    split = pd.read_csv(report / "brienz_split_protocol_audit.csv")
    paired_split = pd.read_csv(report / "brienz_paired_augmentation_audit.csv")
    paired_differences = pd.read_csv(report / "brienz_paired_augmentation_differences.csv")
    partition_summary = pd.read_csv(report / "brienz_partition_robustness_summary.csv")
    temporal_null = pd.read_csv(report / "brienz_temporal_null_summary.csv")
    information_flow = pd.read_csv(report / "brienz_information_flow.csv")
    normalization_transfer = pd.read_csv(
        report / "hollin_normalization_transfer_paired_differences.csv"
    )
    brienz_table = pd.read_csv(report / "table_4_brienz_event_results.csv")
    brienz_daily = pd.read_csv(report / "brienz_calendar_day_clusters.csv")
    brienz_sensitivity = pd.read_csv(report / "brienz_event_matching_sensitivity.csv")
    brienz_leave_one_day = pd.read_csv(report / "brienz_leave_one_day_out.csv")
    brienz_reconciliation = pd.read_csv(report / "brienz_published_protocol_reconciliation.csv")
    physical_summary = json.loads(
        (_project_path(config["revision"]["processed_root"]) / "hollin_physical_grid_summary.json").read_text(encoding="utf-8")
    )
    ablation = pd.read_csv(report / "supplementary_physical_ablation_summary.csv")
    causal_summary = json.loads((report / "hollin_causal_replay_summary.json").read_text(encoding="utf-8"))
    brienz_summary = json.loads((report / "brienz_event_evaluation_summary.json").read_text(encoding="utf-8"))

    count = counts.iloc[0]
    rain = _select(leakage, protocol="naive_section_split", model="rainfall_logistic")
    linear = _select(leakage, protocol="naive_section_split", model="clock_linear")
    spline = _select(leakage, protocol="naive_section_split", model="clock_cubic_spline")
    naive = _select(split, protocol="naive_augmented_view_split")
    grouped = _select(split, protocol="grouped_label_split")
    date = _select(split, protocol="published_date_split")
    overall = _select(brienz_table, stratum_type="overall", stratum="all")
    small = _select(brienz_table, stratum_type="radar_size", stratum="small")
    large = _select(brienz_table, stratum_type="radar_size", stratum="large")
    watch_head = _select(causal, task="onset_detection", target="head_scarp_onset", level="watch_or_higher")
    watch_rupture = _select(causal, task="onset_detection", target="rupture_zone_triggering", level="watch_or_higher")
    high_rupture = _select(causal, task="onset_detection", target="rupture_zone_triggering", level="high_alert")
    watch_saa = _select(causal, task="onset_detection", target="shapearray_onset_3mad", level="watch_or_higher")
    high_saa = _select(causal, task="onset_detection", target="shapearray_onset_3mad", level="high_alert")
    watch_threshold = _select(thresholds, level="watch_or_higher")
    high_threshold = _select(thresholds, level="high_alert")
    saa_target = _select(provenance, target_id="shapearray_onset_3mad")
    post_rain_availability = monitoring_support[
        monitoring_support["support_window"] == "post_rain_replay"
    ].iloc[0]
    support_primary = support[support["purge_minutes"] == 30.0].copy()
    support_24h = support[support["purge_minutes"] == 1440.0].copy()
    partition_full = _select(
        partition_summary, exposed_protocol="sibling_views_exposed_full"
    )
    partition_one = _select(
        partition_summary, exposed_protocol="sibling_views_exposed_size_matched_1"
    )
    partition_five = _select(
        partition_summary, exposed_protocol="sibling_views_exposed_size_matched_5"
    )
    partition_fourteen = _select(
        partition_summary, exposed_protocol="sibling_views_exposed_size_matched_14"
    )
    null_all = _select(temporal_null, policy="all_test_days", stratum="all")
    null_excluding = _select(
        temporal_null, policy="excluding_2023_06_15", stratum="all"
    )

    level_labels = {
        "lower_exceedance": "Lower (0.990)",
        "upper_exceedance": "Upper (0.995)",
    }
    interval_state_rows = []
    rupture_states = interval_states[
        interval_states["target"] == "rupture_zone_triggering"
    ].sort_values(["level", "onset_scenario_start"])
    for _, row in rupture_states.iterrows():
        start = pd.Timestamp(row["onset_scenario_start"])
        end = pd.Timestamp(row["onset_scenario_end"])
        scenario = f"{start:%H:%M:%S}--{end:%H:%M:%S}"
        if row["timing_state"] == "awaiting_new_episode":
            declaration = pd.Timestamp(row["next_new_episode_start"])
            run_onset = declaration - pd.Timedelta(seconds=120)
            minimum_seconds = float(row["next_new_episode_latency_min_h"]) * 3600
            maximum_seconds = float(row["next_new_episode_latency_max_h"]) * 3600
            if maximum_seconds < 120:
                quantity = f"{minimum_seconds:.0f}--{maximum_seconds:.0f} s delay"
            elif maximum_seconds < 7200:
                quantity = f"{minimum_seconds / 60:.1f}--{maximum_seconds / 60:.1f} min delay"
            else:
                quantity = (
                    f"{_f(row['next_new_episode_latency_min_h'], 2)}--"
                    f"{_f(row['next_new_episode_latency_max_h'], 2)} h delay"
                )
            state = "Awaiting declaration"
        else:
            declaration = pd.Timestamp(row["active_episode_start"])
            run_onset = declaration - pd.Timedelta(seconds=120)
            quantity = (
                f"{float(row['pre_existing_burden_min_h']) * 60:.1f}--"
                f"{float(row['pre_existing_burden_max_h']) * 60:.1f} min prior burden"
            )
            state = "Declared state active"
        interval_state_rows.append(
            f"{level_labels[row['level']]} & {scenario} & {state} & "
            f"{run_onset:%H:%M:%S} / {declaration:%H:%M:%S} & {quantity} \\\\"
        )

    horizon_rows = []
    horizon_data = causal[causal["task"] == "rupture_horizon_occupancy"].copy()
    horizon_data["level_order"] = horizon_data["level"].map(
        {"watch_or_higher": 0, "high_alert": 1}
    )
    horizon_data = horizon_data.sort_values(["level_order", "horizon_hours"])
    causal_level_labels = {
        "watch_or_higher": "Lower (0.990)",
        "high_alert": "Upper (0.995)",
    }
    for _, row in horizon_data.iterrows():
        horizon_rows.append(
            f"{causal_level_labels[row['level']]} & {_f(row['horizon_hours'], 0)} & "
            f"{_f(row['horizon_occupancy_point_anchor'], 3)} & "
            f"{_f(row['horizon_occupancy_scenario_min'], 3)} & "
            f"{_f(row['horizon_scenarios_with_nonzero_occupancy_fraction'] * 100, 1)}\\% & "
            f"{_f(row['horizon_occupancy_scenario_max'], 3)} \\\\"
        )

    brienz_main_rows = []
    brienz_supplement_rows = []
    for _, row in brienz_table.iterrows():
        support_timing = (
            f"{_f(row['support_start_offset_median_seconds'], 1)} "
            f"[{_f(row['support_start_offset_q25_seconds'], 1)}, "
            f"{_f(row['support_start_offset_q75_seconds'], 1)}]"
        )
        completion = (
            f"{_f(row['first_window_completion_offset_median_seconds'], 1)} "
            f"[{_f(row['first_window_completion_offset_q25_seconds'], 1)}, "
            f"{_f(row['first_window_completion_offset_q75_seconds'], 1)}]"
        )
        stratum_type = str(row["stratum_type"])
        if stratum_type == "overall":
            stratum_label = "All future-date events"
        elif stratum_type == "radar_size":
            stratum_label = f"Size: {row['stratum']}"
        else:
            stratum_label = f"Noise: {row['stratum']}"
        agreement = (
            f"{int(row['matched_radar_events'])}/{int(row['radar_events'])} "
            f"({_f(row['observed_radar_event_match_fraction'], 3)})"
        )
        formatted_row = (
            f"{stratum_label} & {agreement} & {support_timing} & {completion} \\\\"
        )
        brienz_supplement_rows.append(formatted_row)
        if stratum_type in {"overall", "radar_size"}:
            brienz_main_rows.append(formatted_row)

    paired_comparison_labels = {
        "sibling_views_exposed_full_minus_held_out_groups": "Full exposure - grouped",
        "sibling_views_exposed_size_matched_minus_held_out_groups": "1 sibling, size matched - grouped",
        "sibling_views_exposed_size_matched_5_minus_held_out_groups": "5 siblings, size matched - grouped",
        "sibling_views_exposed_size_matched_14_minus_held_out_groups": "14 siblings, size matched - grouped",
    }
    paired_summary_rows = []
    for comparison, group in paired_differences.groupby("comparison", sort=False):
        values = group["balanced_accuracy_paired_difference"].astype(float)
        paired_summary_rows.append(
            f"{paired_comparison_labels[comparison]} & {int(group['train_rows_exposed'].iloc[0])} & "
            f"{int(group['train_rows_baseline'].iloc[0])} & {_f(values.mean(), 3)} & "
            f"{_f(values.std(ddof=1), 3)} & {_f(values.min(), 3)}--{_f(values.max(), 3)} \\\\"
        )

    paired_seed_rows = []
    for _, row in paired_differences.sort_values(["comparison", "seed"]).iterrows():
        paired_seed_rows.append(
            f"{paired_comparison_labels[row['comparison']]} & {int(row['seed'])} & "
            f"{_f(row['balanced_accuracy_paired_difference'], 3)} & "
            f"{_f(row['recall_c0_paired_difference'], 3)} & "
            f"{_f(row['recall_c1_paired_difference'], 3)} & "
            f"{_f(row['recall_c2_paired_difference'], 3)} & "
            f"{_f(row['recall_c3_paired_difference'], 3)} \\\\"
        )

    reconciliation_rows = []
    reconciliation_labels = {
        "published_article_report": "Article, automatic + manual",
        "released_notebook_automatic_stage_rerun": "Notebook automatic rerun",
        "future_date_restriction": "Future-date windows",
        "episode_merging_and_optimal_assignment": "Future-date episodes, q=.70",
        "strict_primary_audit": "Future-date episodes, q=.75",
    }
    for _, row in brienz_reconciliation.iterrows():
        automatic = "--" if pd.isna(row["automatic_radar_or_day_rule_hits"]) else str(
            int(row["automatic_radar_or_day_rule_hits"])
        )
        manual = "--" if pd.isna(row["manual_das_confirmations_added"]) else str(
            int(row["manual_das_confirmations_added"])
        )
        reconciliation_rows.append(
            f"{reconciliation_labels[row['step']]} & {_f(row['threshold'], 2)} & "
            f"{int(row['radar_events'])} & {int(row['das_detections'])} & "
            f"{int(row['matched_radar_events'])} & {automatic} & {manual} & "
            f"{_f(row['das_radar_confirmation_fraction'], 3)} \\\\"
        )

    daily_rows = []
    loo_by_day = brienz_leave_one_day.set_index("excluded_calendar_day")
    for _, row in brienz_daily.iterrows():
        day_key = str(row["calendar_day"])
        loo_row = loo_by_day.loc[day_key]
        day_label = pd.Timestamp(day_key).strftime("%d %b %Y")
        daily_rows.append(
            f"{day_label} & {int(row['matched_radar_events'])}/{int(row['radar_events'])} & "
            f"{int(row['radar_confirmed_detection_episodes'])}/{int(row['detection_episodes'])} & "
            f"{int(row['unmatched_detection_episodes'])} & {_f(row['monitored_hours'], 2)} & "
            f"{_f(loo_row['observed_radar_event_match_fraction'], 3)} \\\\"
        )

    availability_rows = []
    support_labels = {
        "normalization_fit": "Normalization fit",
        "threshold_calibration": "Threshold calibration",
        "background_holdout": "Background holdout",
        "post_rain_replay": "Post-rain replay",
        "rupture_zone_triggering:point_anchor:pre_6h": "Rupture point, pre-6 h",
    }
    for _, row in monitoring_support[
        monitoring_support["support_window"].isin(
            [
                "normalization_fit",
                "threshold_calibration",
                "background_holdout",
                "post_rain_replay",
                "rupture_zone_triggering:point_anchor:pre_6h",
            ]
        )
    ].iterrows():
        support_label = support_labels.get(str(row["support_window"]), str(row["support_window"]).replace("_", " "))
        availability_rows.append(
            f"{support_label} & {int(row['monitored_timestamps'])} & "
            f"{_f(row['min_valid_sections'], 0)}--{_f(row['max_valid_sections'], 0)} & "
            f"{_f(row['complete_section_fraction'] * 100, 1)} & "
            f"{int(row['distinct_valid_section_sets'])} \\\\"
        )

    availability_sensitivity_rows = []
    for _, row in availability_sensitivity.iterrows():
        status = str(row["status"]).replace("_", " ")
        if status == "identical to reported when valid section count is constant":
            status = "constant support; same as reported"
        availability_sensitivity_rows.append(
            f"{str(row['variant']).replace('_', ' ')} & {int(row.get('usable_timestamps', 0))} & "
            f"{int(row.get('threshold_rows', 0))} & {_f(row.get('post_rain_watch_burden_hours', np.nan), 2)} & "
            f"{_f(row.get('rupture_point_6h_watch_occupancy', np.nan), 3)} & "
            f"{status} \\\\"
        )

    design_rows = [
        "Window & 60 s trailing & Engineering resolution choice & No & Not varied \\\\",
        "Stride & 30 s & Replay cadence & No & Persistence varied \\\\",
        "Normalize & 12 Jan 11:38:10--13 Jan 06:00 & Sequential pre-rain split & No & End exclusive \\\\",
        "Thresholds & 13 Jan 06:00--10:00 & Sequential pre-rain split & No & Quantiles 95--99.9\\% \\\\",
        "Background & 13 Jan 10:00--12:00 & Untouched pre-rain holdout & No & Not used to select thresholds \\\\",
        "Aggregation & Top-two mean & Distributed response assumption & Not tuned & Availability sensitivity \\\\",
        "Target interval & +/-60 min & Analyst timing scenario & Yes, interval width & Source-author bounds requested \\\\",
        "ShapeArray & 2 samples above median + 3 MAD & Movement proxy & Rule introduced here & 2/3/4 MAD \\\\",
    ]

    brienz_sensitivity_rows = []
    strict_one_to_one = brienz_sensitivity[
        (brienz_sensitivity["matching_mode"] == "one_to_one")
        & (brienz_sensitivity["june15_policy"] == "strict_no_adjustment")
    ]
    for threshold_value, group in strict_one_to_one.groupby("probability_threshold", sort=True):
        brienz_sensitivity_rows.append(
            f"{float(threshold_value):.2f} & "
            f"{_f(group['observed_radar_event_match_fraction'].min(), 3)}--{_f(group['observed_radar_event_match_fraction'].max(), 3)} & "
            f"{_f(group['das_episode_radar_confirmation_fraction'].min(), 3)}--{_f(group['das_episode_radar_confirmation_fraction'].max(), 3)} & "
            f"{int(group['unmatched_detection_episodes'].min())}--{int(group['unmatched_detection_episodes'].max())} & "
            f"{_f(group['detection_state_hours'].min(), 2)}--{_f(group['detection_state_hours'].max(), 2)} \\\\"
        )

    loo = brienz_leave_one_day.copy()
    loo["excluded_calendar_day"] = pd.to_datetime(loo["excluded_calendar_day"])
    june15_loo = loo[loo["excluded_calendar_day"].dt.strftime("%Y-%m-%d") == "2023-06-15"].iloc[0]

    physical_rows = []
    for _, row in ablation.sort_values(["representation", "normalization"]).iterrows():
        representation = "Physical 60x38" if row["representation"] == "physical_60x38" else "Square 96x96"
        normalization = "Section" if row["normalization"] == "section_specific" else "Pooled"
        physical_rows.append(
            f"{representation} & {normalization} & {int(row['seeds'])} & "
            f"{_f(row['alert_burden_mean_h'], 2)} ({_f(row['alert_burden_sd_h'], 2)}) & "
            f"{_f(row['onset_latency_mean_h'], 2)} ({_f(row['onset_latency_sd_h'], 2)}) & "
            f"{_f(row['rupture_6h_occupancy_mean'], 3)} \\\\"
        )

    pareto_rows = []
    for quantile, group in pareto.groupby("threshold_quantile", sort=True):
        pareto_rows.append(
            f"{float(quantile):.3f} & 1, 2, 5, 10, 20 & "
            f"{_f(group['post_rain_alert_burden_hours'].min(), 2)}--{_f(group['post_rain_alert_burden_hours'].max(), 2)} & "
            f"{_f(group['head_scarp_point_anchor_latency_h'].min(), 2)}--{_f(group['head_scarp_point_anchor_latency_h'].max(), 2)} \\\\"
        )

    split_rows = []
    labels = {
        "naive_augmented_view_split": "Naive augmented views",
        "grouped_label_split": "Grouped labels",
        "published_date_split": "Published dates",
    }
    for _, row in split.iterrows():
        split_rows.append(
            f"{labels[row['protocol']]} & {int(row['train_label_groups'])} & {int(row['test_label_groups'])} & "
            f"{int(row['train_test_group_overlap'])} & {_f(row['group_balanced_accuracy'], 3)} & "
            f"{str(row['estimand_label']).replace('_', ' ')} \\\\"
        )

    purge_rows = []
    for purge_minutes, group in support.groupby("purge_minutes", sort=True):
        purge_rows.append(
            f"{_f(float(purge_minutes) / 60, 1)} & {len(group)} & "
            f"{int(group['test_has_both_classes'].astype(bool).sum())} & "
            f"{int(group['train_has_both_classes'].astype(bool).sum())} & "
            f"{'yes' if bool(group['removes_full_24h_rainfall_support_overlap'].all()) else 'no'} \\\\"
        )

    normalization_rows = []
    normalization_labels = {
        "sequence_cnn_gru": "DAS only",
        "sequence_cnn_gru_rain": "DAS plus rain",
    }
    for model, group in normalization_transfer.groupby("model", sort=True):
        normalization_rows.append(
            f"{normalization_labels[model]} & {len(group)} & "
            f"{_f(group['balanced_accuracy_transferred_minus_section_specific'].min(), 3)}--"
            f"{_f(group['balanced_accuracy_transferred_minus_section_specific'].max(), 3)} & "
            f"{_f(group['average_precision_transferred_minus_section_specific'].min(), 3)}--"
            f"{_f(group['average_precision_transferred_minus_section_specific'].max(), 3)} \\\\"
        )

    partition_rows = []
    partition_labels = {
        "sibling_views_exposed_full": "Full exposure",
        "sibling_views_exposed_size_matched_1": "1 sibling, matched",
        "sibling_views_exposed_size_matched_5": "5 siblings, matched",
        "sibling_views_exposed_size_matched_14": "14 siblings, matched",
    }
    for _, row in partition_summary.iterrows():
        partition_rows.append(
            f"{partition_labels[row['exposed_protocol']]} & {int(row['partitions'])} & "
            f"{_f(row['balanced_accuracy_difference_median'], 3)} & "
            f"{_f(row['balanced_accuracy_difference_min'], 3)}--"
            f"{_f(row['balanced_accuracy_difference_max'], 3)} & "
            f"{int(round(float(row['partitions_with_positive_difference_fraction']) * int(row['partitions'])))}"
            f"/{int(row['partitions'])} \\\\"
        )

    null_rows = []
    null_policy_labels = {
        "all_test_days": "All test days",
        "excluding_2023_06_15": "Excluding 15 June",
    }
    for _, row in temporal_null.iterrows():
        null_rows.append(
            f"{null_policy_labels[row['policy']]} & {str(row['stratum']).title()} & "
            f"{int(row['radar_events'])} & {int(row['observed_matched_radar_events'])} & "
            f"{_f(row['null_matched_events_median'], 0)} "
            f"[{_f(row['null_matched_events_q025'], 0)}, {_f(row['null_matched_events_q975'], 0)}] & "
            f"{_f(row['empirical_exceedance_probability'], 4)} \\\\"
        )

    information_flow_rows = []
    for _, row in information_flow.iterrows():
        information_flow_rows.append(
            f"{str(row['stage']).replace('_', ' ')} & {str(row['unit']).replace('_', ' ')} & "
            f"{str(row['dimensions']).replace('_', ' ')} & "
            f"{str(row['exposure_status']).replace('_', ' ')} \\\\"
        )

    saa_sensitivity_rows = []
    for _, row in saa_sensitivity[saa_sensitivity["analysis"] == "primary"].sort_values(["lobe", "mad_multiplier"]).iterrows():
        if bool(row["detected"]):
            start = pd.Timestamp(row["onset_interval_start"])
            end = pd.Timestamp(row["confirmation_time"])
            interval = f"{start:%d Jan %H:%M}--{end:%d Jan %H:%M}"
        else:
            interval = "--"
        saa_sensitivity_rows.append(
            f"{str(row['lobe']).title()} & {int(row['mad_multiplier'])} & "
            f"{float(row['threshold_m_per_s']) * 1e5:.2f} & {interval} & "
            f"{'yes' if bool(row['detected']) else 'no'} & "
            f"{'yes' if bool(row['selected_earliest_lobe']) else 'no'} \\\\"
        )

    physical_pooled = _select(ablation, representation="physical_60x38", normalization="pooled")
    square_pooled = _select(ablation, representation="nearest_square_96x96", normalization="pooled")
    paired_full = paired_differences[
        paired_differences["comparison"]
        == "sibling_views_exposed_full_minus_held_out_groups"
    ]["balanced_accuracy_paired_difference"].astype(float)
    paired_size_matched = paired_differences[
        paired_differences["comparison"]
        == "sibling_views_exposed_size_matched_minus_held_out_groups"
    ]["balanced_accuracy_paired_difference"].astype(float)
    paired_size_matched_14 = paired_differences[
        paired_differences["comparison"]
        == "sibling_views_exposed_size_matched_14_minus_held_out_groups"
    ]["balanced_accuracy_paired_difference"].astype(float)
    saa_start = pd.Timestamp(saa_target["interval_start"]).strftime("%d Jan %H:%M")
    saa_end = pd.Timestamp(saa_target["interval_end"]).strftime("%d Jan %H:%M")
    watch_minutes = float(watch_rupture["latency_if_point_anchor_h"]) * 60
    brienz_label_count = len(
        pd.read_csv(_project_path(config["brienz"]["labels_csv"]))
    )
    brienz_view_count = (
        brienz_label_count * int(config["brienz"]["split_audit"]["views_per_label"])
    )
    context: dict[str, str] = {
        "section_rows": f"{int(count['section_rows']):,}",
        "unique_sequence_times": f"{int(count['unique_sequence_endpoints']):,}",
        "sequence_hours": _f(count["monitored_hours"], 2),
        "causal_times": f"{int(causal_summary['unique_score_timestamps']):,}",
        "causal_hours": _f(causal_summary["monitored_hours"], 2),
        "post_rain_hours": _f(causal_summary["post_rain_monitored_hours"], 1),
        "normalization_hours": _f(causal_summary["normalization_rows"] * config["hollin_hill"]["stride_seconds"] / 3600, 2),
        "threshold_calibration_hours": _f(causal_summary["threshold_calibration_rows"] * config["hollin_hill"]["stride_seconds"] / 3600, 2),
        "background_holdout_hours": _f(causal_summary["background_holdout_rows"] * config["hollin_hill"]["stride_seconds"] / 3600, 2),
        "watch_background_minutes": _f(
            causal_summary["background_holdout_watch_alert_hours"] * 60, 0
        ),
        "high_background_minutes": _f(
            causal_summary["background_holdout_high_alert_hours"] * 60, 0
        ),
        "calibration_max": str(causal_summary["maximum_calibration_input_time"]),
        "calibration_ess": _f(causal_summary["threshold_calibration_effective_sample_size_approx"], 1),
        "valid_section_min": _f(post_rain_availability["min_valid_sections"], 0),
        "valid_section_max": _f(post_rain_availability["max_valid_sections"], 0),
        "complete_section_fraction": _f(post_rain_availability["complete_section_fraction"] * 100, 1),
        "rain_ap": _f(rain["average_precision"], 3),
        "rain_bacc": _f(rain["balanced_accuracy"], 3),
        "linear_ap": _f(linear["average_precision"], 3),
        "spline_ap": _f(spline["average_precision"], 3),
        "spline_bacc": _f(spline["balanced_accuracy"], 3),
        "blocked_folds": str(len(support_primary)),
        "supported_folds": str(
            int(support_primary["test_has_both_classes"].astype(bool).sum())
        ),
        "purge24_train_supported": str(
            int(support_24h["train_has_both_classes"].astype(bool).sum())
        ),
        "norm_das_min": _f(
            normalization_transfer.loc[
                normalization_transfer["model"] == "sequence_cnn_gru",
                "balanced_accuracy_transferred_minus_section_specific",
            ].min(),
            3,
        ),
        "norm_das_max": _f(
            normalization_transfer.loc[
                normalization_transfer["model"] == "sequence_cnn_gru",
                "balanced_accuracy_transferred_minus_section_specific",
            ].max(),
            3,
        ),
        "norm_rain_min": _f(
            normalization_transfer.loc[
                normalization_transfer["model"] == "sequence_cnn_gru_rain",
                "balanced_accuracy_transferred_minus_section_specific",
            ].min(),
            3,
        ),
        "norm_rain_max": _f(
            normalization_transfer.loc[
                normalization_transfer["model"] == "sequence_cnn_gru_rain",
                "balanced_accuracy_transferred_minus_section_specific",
            ].max(),
            3,
        ),
        "watch_threshold": _f(watch_threshold["threshold_value"], 3),
        "high_threshold": _f(high_threshold["threshold_value"], 3),
        "watch_burden": _f(watch_head["alert_burden_hours_after_rain"], 1),
        "high_burden": _f(high_rupture["alert_burden_hours_after_rain"], 1),
        "watch_occupancy": _f(watch_head["alert_occupancy_after_rain"] * 100, 1),
        "high_occupancy": _f(high_rupture["alert_occupancy_after_rain"] * 100, 1),
        "watch_episodes": str(int(float(watch_head["alert_episode_count_after_rain"]))),
        "high_episodes": str(int(float(high_rupture["alert_episode_count_after_rain"]))),
        "head_watch_latency": _f(watch_head["latency_if_point_anchor_h"], 1),
        "rupture_watch_min": _f(watch_rupture["latency_scenario_min_h"], 2),
        "rupture_watch_max": _f(watch_rupture["latency_scenario_max_h"], 2),
        "rupture_watch_point": _f(watch_rupture["latency_if_point_anchor_h"], 2),
        "rupture_high_point": _f(high_rupture["latency_if_point_anchor_h"], 2),
        "watch_latency": str(int(round(watch_minutes))),
        "saa_start": saa_start,
        "saa_end": saa_end,
        "saa_high_min": _f(high_saa["latency_scenario_min_h"], 2),
        "saa_high_max": _f(high_saa["latency_scenario_max_h"], 2),
        "saa_watch_point": _f(watch_saa["latency_if_point_anchor_h"], 2),
        "saa_watch_preburden": _f(
            watch_saa["pre_onset_alert_burden_if_point_anchor_h"], 2
        ),
        "interval_width": "2",
        "tail_m": _f(physical_summary["maximum_unrepresented_tail_m"], 2),
        "physical_records": str(int(physical_summary["records"])),
        "physical_pooled_burden": _f(physical_pooled["alert_burden_mean_h"], 1),
        "physical_pooled_latency": _f(physical_pooled["onset_latency_mean_h"], 1),
        "square_pooled_burden": _f(square_pooled["alert_burden_mean_h"], 1),
        "square_pooled_latency": _f(square_pooled["onset_latency_mean_h"], 1),
        "brienz_views": f"{brienz_view_count:,}",
        "brienz_groups": f"{brienz_label_count:,}",
        "brienz_date_groups": f"{int(date['test_label_groups']):,}",
        "brienz_date_train_groups": f"{int(date['train_label_groups']):,}",
        "brienz_windows": f"{int(brienz_summary['prediction_windows']):,}",
        "brienz_events": f"{int(brienz_summary['radar_events']):,}",
        "brienz_hours": _f(brienz_summary["monitored_hours"], 1),
        "brienz_days": str(len(brienz_daily)),
        "brienz_overlap": str(int(naive["train_test_group_overlap"])),
        "brienz_naive_test_groups": str(int(naive["test_label_groups"])),
        "naive_bacc": _f(naive["group_balanced_accuracy"], 3),
        "grouped_bacc": _f(grouped["group_balanced_accuracy"], 3),
        "date_bacc": _f(date["group_balanced_accuracy"], 3),
        "paired_bacc_delta": _f(paired_full.mean(), 3),
        "paired_bacc_delta_sd": _f(paired_full.std(ddof=1), 3),
        "paired_bacc_delta_min": _f(paired_full.min(), 3),
        "paired_bacc_delta_max": _f(paired_full.max(), 3),
        "paired_size_bacc_delta": _f(paired_size_matched.mean(), 3),
        "paired_size_bacc_delta_sd": _f(paired_size_matched.std(ddof=1), 3),
        "paired_size_bacc_delta_min": _f(paired_size_matched.min(), 3),
        "paired_size_bacc_delta_max": _f(paired_size_matched.max(), 3),
        "paired_size14_bacc_delta": _f(paired_size_matched_14.mean(), 3),
        "partition_full_median": _f(
            partition_full["balanced_accuracy_difference_median"], 3
        ),
        "partition_full_min": _f(
            partition_full["balanced_accuracy_difference_min"], 3
        ),
        "partition_full_max": _f(
            partition_full["balanced_accuracy_difference_max"], 3
        ),
        "partition_full_positive": str(
            int(
                round(
                    float(partition_full["partitions_with_positive_difference_fraction"])
                    * int(partition_full["partitions"])
                )
            )
        ),
        "partition_one_median": _f(
            partition_one["balanced_accuracy_difference_median"], 3
        ),
        "partition_one_min": _f(
            partition_one["balanced_accuracy_difference_min"], 3
        ),
        "partition_one_max": _f(
            partition_one["balanced_accuracy_difference_max"], 3
        ),
        "partition_one_positive": str(
            int(
                round(
                    float(partition_one["partitions_with_positive_difference_fraction"])
                    * int(partition_one["partitions"])
                )
            )
        ),
        "partition_five_median": _f(
            partition_five["balanced_accuracy_difference_median"], 3
        ),
        "partition_fourteen_median": _f(
            partition_fourteen["balanced_accuracy_difference_median"], 3
        ),
        "brienz_detections": f"{int(brienz_summary['detection_episodes']):,}",
        "brienz_matched": str(int(brienz_summary["matched_radar_events"])),
        "brienz_matched_detections": str(int(brienz_summary["matched_detection_episodes"])),
        "brienz_unmatched": str(int(brienz_summary["unmatched_detection_episodes"])),
        "brienz_multi_events": str(int(brienz_summary["radar_events_with_multiple_eligible_episodes"])),
        "brienz_multi_episodes": str(int(brienz_summary["das_episodes_with_multiple_eligible_events"])),
        "brienz_probability": _f(overall["observed_radar_event_match_fraction"], 3),
        "brienz_probability_low": _f(overall["radar_catalog_match_fraction_day_resampling_low"], 3),
        "brienz_probability_high": _f(overall["radar_catalog_match_fraction_day_resampling_high"], 3),
        "brienz_precision": _f(overall["das_episode_radar_confirmation_fraction"], 3),
        "brienz_support_offset": _f(overall["support_start_offset_median_seconds"], 1),
        "brienz_completion_offset": _f(overall["first_window_completion_offset_median_seconds"], 1),
        "brienz_episode_duration_median": _f(overall["episode_duration_median_seconds"], 1),
        "brienz_episode_duration_q90": _f(overall["episode_duration_q90_seconds"], 1),
        "brienz_unmatched_rate": _f(overall["unmatched_detections_per_monitored_hour"], 3),
        "brienz_unmatched_duration_rate": _f(overall["unmatched_detection_state_hours_per_monitored_hour"], 3),
        "brienz_unmatched_low": _f(overall["unmatched_detections_per_hour_day_resampling_low"], 3),
        "brienz_unmatched_high": _f(overall["unmatched_detections_per_hour_day_resampling_high"], 3),
        "brienz_sensitivity_rows": str(int(brienz_summary["event_sensitivity_rows"])),
        "null_all_median": _f(null_all["null_matched_events_median"], 0),
        "null_all_low": _f(null_all["null_matched_events_q025"], 0),
        "null_all_high": _f(null_all["null_matched_events_q975"], 0),
        "null_all_p": _f(null_all["empirical_exceedance_probability"], 4),
        "null_excl_observed": str(int(null_excluding["observed_matched_radar_events"])),
        "null_excl_median": _f(null_excluding["null_matched_events_median"], 0),
        "null_excl_low": _f(null_excluding["null_matched_events_q025"], 0),
        "null_excl_high": _f(null_excluding["null_matched_events_q975"], 0),
        "null_excl_p": _f(null_excluding["empirical_exceedance_probability"], 4),
        "june15_event_fraction": _f(brienz_summary["june15_event_fraction"] * 100, 1),
        "june15_loo_probability": _f(june15_loo["observed_radar_event_match_fraction"], 3),
        "small_probability": _f(small["observed_radar_event_match_fraction"], 3),
        "large_probability": _f(large["observed_radar_event_match_fraction"], 3),
        "interval_state_rows": "\n".join(interval_state_rows),
        "horizon_rows": "\n".join(horizon_rows),
        "lower_horizon_nonzero": _f(
            horizon_data.loc[
                horizon_data["level"] == "watch_or_higher",
                "horizon_scenarios_with_nonzero_occupancy_fraction",
            ].max()
            * 100,
            1,
        ),
        "upper_horizon_nonzero": _f(
            horizon_data.loc[
                horizon_data["level"] == "high_alert",
                "horizon_scenarios_with_nonzero_occupancy_fraction",
            ].max()
            * 100,
            1,
        ),
        "brienz_main_rows": "\n".join(brienz_main_rows),
        "brienz_supplement_rows": "\n".join(brienz_supplement_rows),
        "paired_summary_rows": "\n".join(paired_summary_rows),
        "paired_seed_rows": "\n".join(paired_seed_rows),
        "brienz_reconciliation_rows": "\n".join(reconciliation_rows),
        "brienz_daily_rows": "\n".join(daily_rows),
        "design_provenance_rows": "\n".join(design_rows),
        "availability_rows": "\n".join(availability_rows),
        "availability_sensitivity_rows": "\n".join(availability_sensitivity_rows),
        "physical_summary_rows": "\n".join(physical_rows),
        "pareto_rows": "\n".join(pareto_rows),
        "brienz_split_rows": "\n".join(split_rows),
        "purge_rows": "\n".join(purge_rows),
        "normalization_transfer_rows": "\n".join(normalization_rows),
        "partition_robustness_rows": "\n".join(partition_rows),
        "temporal_null_rows": "\n".join(null_rows),
        "information_flow_rows": "\n".join(information_flow_rows),
        "brienz_sensitivity_table_rows": "\n".join(brienz_sensitivity_rows),
        "saa_sensitivity_rows": "\n".join(saa_sensitivity_rows),
    }
    abstract = ABSTRACT_TEMPLATE.substitute(context)
    context["abstract"] = abstract
    provenance_values: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "abstract_words": _word_count(abstract),
        "context": context,
        "source_files": {
            "counts": "reports/engineering_geology/table_1_hollin_independence_counts.csv",
            "leakage": "reports/engineering_geology/table_2_hollin_leakage_ladder.csv",
            "causal": "reports/engineering_geology/table_3_hollin_causal_replay.csv",
            "shape_array": "reports/engineering_geology/hollin_shapearray_onset_sensitivity.csv",
            "brienz": "reports/engineering_geology/table_4_brienz_event_results.csv",
            "availability": "reports/engineering_geology/hollin_target_monitoring_support.csv",
            "purge_sensitivity": "reports/engineering_geology/hollin_block_support.csv",
            "normalization_transfer": "reports/engineering_geology/hollin_normalization_transfer_paired_differences.csv",
            "brienz_sensitivity": "reports/engineering_geology/brienz_event_matching_sensitivity.csv",
            "brienz_partitions": "reports/engineering_geology/brienz_partition_robustness_summary.csv",
            "brienz_temporal_null": "reports/engineering_geology/brienz_temporal_null_summary.csv",
            "brienz_information_flow": "reports/engineering_geology/brienz_information_flow.csv",
        },
    }
    return context, provenance_values


def _validate_source(main_text: str, supplement_text: str, abstract: str, short_summary: str) -> None:
    if "\\documentclass[nhess, manuscript]{copernicus}" not in main_text:
        raise ValueError("Main manuscript must use the NHESS manuscript document class.")
    if "\\Author[1][mgunjan67@gmail.com]{Gunjan Kumar}{Mishra}" not in main_text:
        raise ValueError("The corresponding author's full name and email are required.")
    if "\\Author[1]{Bijaya}{Ghimire}" not in main_text:
        raise ValueError("The co-author's full name is required.")
    if not 100 <= _word_count(abstract) <= 200:
        raise ValueError(
            f"Abstract has {_word_count(abstract)} words; NHESS requires 100--200."
        )
    keyword_block = main_text.split("\\keywords{", 1)[1].split("}", 1)[0]
    keyword_count = keyword_block.count(",") + 1
    if not 1 <= keyword_count <= 7:
        raise ValueError(f"Keyword count is {keyword_count}; expected 1--7.")
    if len(short_summary) > 500:
        raise ValueError(f"NHESS short summary has {len(short_summary)} characters; maximum is 500.")
    if main_text.count("\\begin{table}") != 6:
        raise ValueError("Main manuscript must contain exactly six focused tables.")
    if main_text.count("\\begin{figure}") != 5:
        raise ValueError("Main manuscript must contain exactly five figures.")
    if main_text.find("figure_1_hollin_site") > main_text.find("figure_2_leakage"):
        raise ValueError("The site/layout figure must precede the leakage figure.")
    combined_source = main_text + supplement_text
    if "\\usepackage" in combined_source:
        raise ValueError("Generated TeX must not add packages to the Copernicus template.")
    if "\\href{" in combined_source:
        raise ValueError("NHESS review URLs must be printed in full with \\url.")
    if any(rule in combined_source for rule in ("\\toprule", "\\midrule", "\\bottomrule")):
        raise ValueError("Generated tables must use package-free Copernicus-compatible rules.")
    if supplement_text.count("\\Author") or supplement_text.count("\\affil"):
        raise ValueError("The supplement must not include its own author title page.")
    if "\\codedataavailability{" not in main_text:
        raise ValueError("NHESS requires a code and data availability statement.")
    float_labels = (
        "fig:site",
        "fig:leakage",
        "fig:causal",
        "fig:pareto",
        "fig:brienz",
        "tab:protocol",
        "tab:counts",
        "tab:targets",
        "tab:leakage",
        "tab:causal",
        "tab:brienz",
    )
    for label in float_labels:
        reference = main_text.find(f"\\ref{{{label}}}")
        definition = main_text.find(f"\\label{{{label}}}")
        if reference < 0 or definition < 0 or reference > definition:
            raise ValueError(f"Float {label} must be called out before it is defined.")
    combined = combined_source.lower()
    prohibited_claims = [
        "demonstrates event-level generalization",
        "operational false-alarm rate was",
        "independently validated rupture prediction",
        "statistically significant across events",
        "cross-site alert generalization",
    ]
    found = [phrase for phrase in prohibited_claims if phrase in combined]
    if found:
        raise ValueError(f"Acceptance-gate claim language found: {found}")
    if "transfer learning" in combined or "model zoo" in combined:
        raise ValueError("Excluded transfer/model-zoo material entered the article package.")


def _write_package(
    output: Path,
    config: dict[str, Any],
    context: dict[str, str],
    number_provenance: dict[str, object],
) -> None:
    output = output.resolve()
    if ROOT.resolve() not in output.parents:
        raise ValueError("Submission output must remain inside the repository.")
    output.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "NHESS_Manuscript_Mishra_Ghimire_2026.pdf",
        "pdf_integrity_audit.json",
    ):
        stale = output / stale_name
        if stale.exists():
            stale.unlink()
    for stem in ("main", "supplement"):
        for suffix in (".aux", ".bbl", ".blg", ".log", ".out", ".fls", ".fdb_latexmk", ".pdf"):
            intermediate = output / f"{stem}{suffix}"
            if intermediate.exists():
                intermediate.unlink()
    figures = output / "figures"
    data = output / "structured_outputs"
    frozen = output / "frozen_inputs"
    figures.mkdir(exist_ok=True)
    data.mkdir(exist_ok=True)
    frozen.mkdir(exist_ok=True)

    main_text = _copernicus_source(MAIN_TEMPLATE.substitute(context)).strip() + "\n"
    supplement_text = _copernicus_source(
        SUPPLEMENT_TEMPLATE.substitute(context)
    ).strip() + "\n"
    short_summary = (
        "Dense fibre-optic records can contain thousands of sensor rows but only one hazard event. "
        "Using public slope-monitoring data, we show how sensor-wise splitting can reuse the same "
        "timeline in model fitting and evaluation. A forward-only replay and partial-catalog event "
        "matching illustrate how to report timing, alert burden, and target uncertainty without "
        "claiming unsupported operational prediction."
    )
    plain_abstract = (
        context["abstract"]
        .replace("--", "-")
        .replace(r"\%", "%")
        .replace("$", "")
    )
    _validate_source(main_text, supplement_text, context["abstract"], short_summary)

    (output / "main.tex").write_text(main_text, encoding="utf-8")
    (output / "supplement.tex").write_text(supplement_text, encoding="utf-8")
    (output / "abstract.txt").write_text(
        plain_abstract + "\n", encoding="utf-8"
    )
    (output / "short_summary.txt").write_text(short_summary + "\n", encoding="utf-8")
    (output / "keywords.txt").write_text(
        "distributed acoustic sensing; slope monitoring; grouped evaluation; "
        "chronology confounding; event-based evaluation; interval-censored targets\n",
        encoding="utf-8",
    )
    submission_form = {
        "journal": "Natural Hazards and Earth System Sciences",
        "journal_abbreviation": "NHESS",
        "manuscript_type": "Research article",
        "title": config["paper"]["title"],
        "corresponding_author": {
            "given_names": "Gunjan Kumar",
            "surname": "Mishra",
            "email": "mgunjan67@gmail.com",
            "affiliation": (
                "Department of Electronics and Computer Engineering, Institute of "
                "Engineering, Pashchimanchal Campus, Tribhuvan University, P.O. Box "
                "46, Lamachaur, Pokhara, Nepal"
            ),
        },
        "coauthors": [
            {
                "given_names": "Bijaya",
                "surname": "Ghimire",
                "email": "vijay.gh74@gmail.com",
                "affiliation": (
                    "Department of Electronics and Computer Engineering, Institute "
                    "of Engineering, Pashchimanchal Campus, Tribhuvan University, "
                    "P.O. Box 46, Lamachaur, Pokhara, Nepal"
                ),
            }
        ],
        "abstract": plain_abstract,
        "short_summary": short_summary,
        "keywords": [
            "distributed acoustic sensing",
            "slope monitoring",
            "grouped evaluation",
            "chronology confounding",
            "event-based evaluation",
            "interval-censored targets",
        ],
        "funding": "No external funding",
        "competing_interests": "The authors declare that they have no conflict of interest.",
        "special_issue": None,
        "data_doi_hollin_hill": "https://doi.org/10.5281/zenodo.8356348",
        "data_doi_brienz": "https://doi.org/10.16904/envidat.541",
        "source_repository": "https://github.com/mgunjan67/das-himalayan-geohazard-ai",
    }
    (output / "submission_form_values.json").write_text(
        json.dumps(submission_form, indent=2), encoding="utf-8"
    )
    _copy(ROOT / "docs" / "engineering_geology_references.bib", output / "references.bib")
    copernicus_root = ROOT / "vendor" / "Copernicus_LaTeX_Package_7.14"
    for name in (
        "copernicus.cls",
        "copernicus.cfg",
        "copernicus.bst",
        "pdfscreen.sty",
        "pdfscreencop.sty",
        "README_copernicus_package_7_14.txt",
    ):
        _copy(copernicus_root / name, output / name)

    report_root = _project_path(config["revision"]["output_root"])
    _generate_graphical_abstract(report_root, output / "graphical_abstract.png")
    figure_map = {
        "figure_1_hollin_site_and_waterfalls.png": "figure_1_hollin_site_and_waterfalls.png",
        "figure_2_leakage_ladder.png": "figure_2_leakage_ladder.png",
        "figure_3_hollin_causal_replay.png": "figure_3_hollin_causal_replay.png",
        "figure_4_hollin_alert_pareto.png": "figure_4_hollin_alert_pareto.png",
        "figure_5_brienz_event_replication.png": "figure_5_brienz_event_replication.png",
        "figure_s1_physical_ablation_seeds.png": "figure_s1_physical_ablation_seeds.png",
        "figure_s2_physical_representation_comparison.png": "figure_s2_physical_representation_comparison.png",
    }
    for source_name, destination_name in figure_map.items():
        _copy(report_root / source_name, figures / destination_name)

    structured_names = [
        "table_1_hollin_independence_counts.csv",
        "table_2_hollin_leakage_ladder.csv",
        "hollin_block_support.csv",
        "table_3_hollin_causal_replay.csv",
        "hollin_alert_pareto_surface.csv",
        "hollin_fixed_thresholds.csv",
        "hollin_section_availability.csv",
        "hollin_target_monitoring_support.csv",
        "hollin_top_two_availability_sensitivity.csv",
        "hollin_label_provenance.csv",
        "hollin_shapearray_onset_sensitivity.csv",
        "hollin_shapearray_sensor_velocity.csv",
        "hollin_calibration_order_statistics.csv",
        "hollin_calibration_segment_sensitivity.csv",
        "hollin_continuous_onset_sensitivity.csv",
        "hollin_interval_state_summary.csv",
        "hollin_episode_interval_relations.csv",
        "hollin_rainfall_localization_diagnostics.csv",
        "hollin_derived_benchmark_labels.csv",
        "hollin_derived_benchmark_specification.json",
        "hollin_actual_sequence_model_metrics.csv",
        "hollin_normalization_transfer_sensitivity.csv",
        "hollin_normalization_transfer_paired_differences.csv",
        "hollin_normalization_transfer_summary.json",
        "supplementary_physical_ablation_seed_metrics.csv",
        "supplementary_physical_ablation_summary.csv",
        "supplementary_physical_ablation_paired_differences.csv",
        "supplementary_physical_normalization_parameters.csv",
        "brienz_split_protocol_audit.csv",
        "brienz_event_matching_sensitivity.csv",
        "brienz_radar_event_matches.csv",
        "brienz_detection_episodes.csv",
        "brienz_calendar_day_clusters.csv",
        "brienz_leave_one_day_out.csv",
        "brienz_calendar_day_bootstrap_2000.csv",
        "brienz_paired_augmentation_audit.csv",
        "brienz_paired_augmentation_differences.csv",
        "brienz_partition_robustness_audit.csv",
        "brienz_partition_robustness_differences.csv",
        "brienz_partition_robustness_summary.csv",
        "brienz_information_flow.csv",
        "brienz_temporal_null_5000.csv",
        "brienz_temporal_null_summary.csv",
        "brienz_published_protocol_reconciliation.csv",
        "brienz_episode_protocol.json",
        "table_4_brienz_event_results.csv",
    ]
    for name in structured_names:
        _copy(report_root / name, data / name)
    processed = _project_path(config["revision"]["processed_root"])
    for name in ("hollin_physical_grid_metadata.csv", "hollin_cable_geometry.csv", "hollin_physical_grid_summary.json"):
        _copy(processed / name, data / name)

    _copy(ROOT / "configs" / "engineering_geology_revision.yaml", frozen / "engineering_geology_revision.yaml")
    for name in ("pyproject.toml", "requirements.txt", "environment.lock.txt", "environment.yml", "uv.lock", "CITATION.cff", "LICENSE"):
        _copy(ROOT / name, frozen / name)
    for name in (
        "audit_hollin_hill_leakage.py",
        "run_hollin_hill_causal_replay.py",
        "run_hollin_physical_ablation.py",
        "run_hollin_normalization_sensitivity.py",
        "evaluate_brienz_events.py",
        "generate_engineering_geology_submission.py",
        "prepare_nhess_submission_bundle.py",
    ):
        _copy(ROOT / "scripts" / name, frozen / name)
    _copy(ROOT / "src" / "das_geohazard" / "evaluation_audit.py", frozen / "evaluation_audit.py")
    tests_dir = frozen / "tests"
    tests_dir.mkdir(exist_ok=True)
    _copy(ROOT / "tests" / "test_evaluation_audit.py", tests_dir / "test_evaluation_audit.py")
    _copy(
        ROOT / "tests" / "test_engineering_geology_revision.py",
        tests_dir / "test_engineering_geology_revision.py",
    )

    cover_letter = """Dear Editor,\n\nPlease consider our Research Article, \"From Sensor-Wise Accuracy to Episode-Wise Evidence: Auditing DAS Slope Monitoring at Hollin Hill and Brienz,\" for Natural Hazards and Earth System Sciences. The article addresses a hazard-evaluation problem: dense multi-sensor records can yield apparently strong scores even when fitting and evaluation reuse chronology or augmented views. We audit an explicitly author-created Hollin Hill section-split stress test, apply a retrospective replay with parameters estimated only from sequential pre-rain segments and interval-valued targets, and evaluate Brienz sibling-view effects across ten grouped partitions. A 5,000-draw timing-preserving null further tests future-date episode alignment against the partial radar catalog.\n\nThe paper does not claim operational landslide prediction, a false-alarm rate, or cross-event generalization. Its reusable finite-record protocol links the intended claim to the valid experimental unit, split, target provenance, background support, metric, and interpretation boundary. The submission includes the main article, supplement, complete structured sensitivity records, source code, exact commands, environment locks, and a SHA-256 manifest in a versioned reviewer archive.\n\nThe work uses public datasets, received no external funding, and is not under consideration elsewhere. Both authors reviewed and approved the manuscript.\n\nSincerely,\nGunjan Kumar Mishra (corresponding author)\non behalf of Gunjan Kumar Mishra and Bijaya Ghimire\nDepartment of Electronics and Computer Engineering\nInstitute of Engineering, Pashchimanchal Campus, Tribhuvan University\nmgunjan67@gmail.com\n"""
    (output / "cover_letter.txt").write_text(cover_letter, encoding="utf-8")
    _copy(
        ROOT / "docs" / "engineering_geology_revision_response.md",
        output / "revision_response_matrix.md",
    )
    outreach = """Subject: Request for precise Hollin Hill event-annotation metadata\n\nDear Dr Ouellet and colleagues,\n\nWe are preparing a methodological audit of single-event DAS alert evaluation using the public Hollin Hill release. To improve target provenance, could you share or confirm: (1) exact time bounds for the sequence boxes or interpreted onset intervals used in the article; (2) the definitive as-built cable/section geometry and section-boundary rationale; (3) any phase intervals annotated independently or blind to the evaluated DAS sections; and (4) any additional non-failure rainfall periods or DAS event records suitable for independent evaluation? We would cite and document any material you provide and would not treat approximate points as exact ground truth.\n\nThank you for making the data and notebooks public.\n"""
    (output / "author_outreach_draft.txt").write_text(outreach, encoding="utf-8")
    commands = """# From repository root
.\\.venv\\Scripts\\python.exe scripts\\audit_hollin_hill_leakage.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe scripts\\run_hollin_hill_causal_replay.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe scripts\\run_hollin_normalization_sensitivity.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe scripts\\run_hollin_physical_ablation.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe scripts\\evaluate_brienz_events.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe scripts\\generate_engineering_geology_submission.py --config configs\\engineering_geology_revision.yaml
.\\.venv\\Scripts\\python.exe -m pytest -q

# From submission\\nhess_final_package_2026-07-18
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
"""
    (output / "COMMANDS.txt").write_text(commands, encoding="utf-8")
    (output / "number_provenance.json").write_text(
        json.dumps(number_provenance, indent=2, default=str), encoding="utf-8"
    )
    readiness = {
        "proposed_tag": "nhess-finite-record-audit-v1.0",
        "status": "nhess_submission_bundle_complete",
        "submission_ready": True,
        "remaining_author_actions": [
            "register the manuscript in Copernicus Office Editor",
            "upload the prepared files",
            "optionally authorize a Zenodo DOI for the frozen code archive",
        ],
        "remote_mutations_performed": False,
        "doi_created": False,
    }
    (output / "release_readiness.json").write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    zenodo = {
        "title": config["paper"]["title"],
        "upload_type": "software",
        "description": "Reproducible source, structured results, and submission artifacts for an NHESS finite-record DAS evaluation audit.",
        "creators": [
            {
                "name": "Mishra, Gunjan Kumar",
                "affiliation": "Department of Electronics and Computer Engineering, Institute of Engineering, Pashchimanchal Campus, Tribhuvan University",
            },
            {
                "name": "Ghimire, Bijaya",
                "affiliation": "Department of Electronics and Computer Engineering, Institute of Engineering, Pashchimanchal Campus, Tribhuvan University",
            },
        ],
        "keywords": ["distributed acoustic sensing", "landslides", "data leakage", "early warning"],
        "license": "MIT",
        "version": "1.0",
    }
    (output / "zenodo_metadata.json").write_text(json.dumps(zenodo, indent=2), encoding="utf-8")
    readme = """# NHESS release candidate

This directory is generated from structured outputs. `main.tex` is the authoritative manuscript and uses the official Copernicus 7.14 `nhess, manuscript` class with author-year citations. `supplement.tex` contains targeted controls only. The local NHESS submission package is complete. Repository release and Zenodo publication remain author-controlled actions recorded in `release_readiness.json`.

The package deliberately excludes raw public data and the 129 MB reproducible tensor cache. Source-data checksums, exact commands, environment locks, compact generated records, figures, and number provenance are included.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")


def _compile_package(output: Path) -> None:
    commands = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplement.tex"],
    ]
    transcripts: list[dict[str, object]] = []
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=output,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        transcript = (completed.stdout or "") + (completed.stderr or "")
        transcripts.append(
            {
                "command": command,
                "returncode": completed.returncode,
            }
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"LaTeX command failed ({' '.join(command)}):\n{transcript[-4000:]}"
            )
        if command == ["bibtex", "main"]:
            # Copernicus' style groups long article identifiers with thin spaces.
            # Preserve identifiers exactly as issued (for example, 100804).
            bbl_path = output / "main.bbl"
            bbl_text = bbl_path.read_text(encoding="utf-8", errors="replace")
            bbl_path.write_text(bbl_text.replace("\\,", ""), encoding="utf-8")

    findings: list[dict[str, str]] = []
    prohibited = (
        "undefined references",
        "undefined citations",
        "there were undefined references",
        "there were undefined citations",
        "label(s) may have changed",
        "overfull \\hbox",
        "overfull \\vbox",
    )
    for name in ("main.log", "supplement.log"):
        log_path = output / name
        log_text = log_path.read_text(encoding="utf-8", errors="replace").lower()
        for phrase in prohibited:
            if phrase in log_text:
                findings.append({"file": name, "finding": phrase})

    for name in ("main.pdf", "supplement.pdf"):
        pdf = output / name
        if not pdf.exists() or pdf.stat().st_size == 0:
            findings.append({"file": name, "finding": "missing or empty PDF"})

    audit = {
        "copernicus_package_version": "7.14 (12 March 2026)",
        "document_class": "nhess, manuscript",
        "commands": transcripts,
        "unresolved_or_overfull_findings": findings,
        "passed": not findings,
    }
    (output / "latex_build_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if findings:
        raise ValueError(f"LaTeX build audit failed: {findings}")
    for stem in ("main", "supplement"):
        for suffix in (".aux", ".blg", ".log", ".out"):
            path = output / f"{stem}{suffix}"
            if path.exists():
                path.unlink()


def _write_checksums_and_archive(output: Path, archive: Path, config: dict[str, Any]) -> None:
    for stale_name in ("PACKAGE_SHA256SUMS.txt", "metadata_scrub_audit.json"):
        stale = output / stale_name
        if stale.exists():
            stale.unlink()

    text_suffixes = {".tex", ".txt", ".md", ".json", ".yaml", ".yml", ".csv", ".bib", ".cff"}
    root_variants = {str(ROOT), str(ROOT).replace("\\", "/")}
    for path in output.rglob("*"):
        if path.is_file() and path.suffix.lower() in text_suffixes:
            content = path.read_text(encoding="utf-8", errors="replace")
            scrubbed = content
            for root in root_variants:
                scrubbed = scrubbed.replace(root, ".")
            if scrubbed != content:
                path.write_text(scrubbed, encoding="utf-8")

    raw = _project_path(config["hollin_hill"]["raw_dir"])
    source_paths = [raw / f"srate{section}.nc" for section in range(1, 7)]
    source_paths += [
        raw / "HOLLN-2021-01.csv",
        raw / "SAA_eastern_lobe_new_2022_all.csv",
        raw / "SAA_western_lobe_new_2022_all.csv",
        _project_path(config["brienz"]["labels_csv"]),
        _project_path(config["brienz"]["labelled_features_npz"]),
        _project_path(config["brienz"]["class_path"]),
        _project_path(config["brienz"]["probability_path"]),
        _project_path(config["brienz"]["radar_csv"]),
    ]
    source_lines = [f"{_sha256(path)}  {path.relative_to(ROOT).as_posix()}" for path in source_paths]
    (output / "SOURCE_DATA_SHA256SUMS.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")

    # The corresponding-author email is intentionally public in the submission.
    # Scrub only machine-specific paths from the release package.
    forbidden = ["C:\\Users\\", "D:\\das_research"]
    findings = []
    for path in output.rglob("*"):
        if path.is_file() and path.suffix.lower() in text_suffixes:
            text = path.read_text(encoding="utf-8", errors="replace")
            for token in forbidden:
                if token.lower() in text.lower():
                    findings.append({"file": path.relative_to(output).as_posix(), "token": token})
    audit = {
        "forbidden_token_categories": [
            "Windows user-profile path",
            "absolute local workspace path",
        ],
        "findings": findings,
        "passed": not findings,
    }
    (output / "metadata_scrub_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if findings:
        raise ValueError(f"Metadata scrub failed: {findings}")

    package_files = [
        path
        for path in output.rglob("*")
        if path.is_file() and path.name not in {"PACKAGE_SHA256SUMS.txt"}
    ]
    package_lines = [
        f"{_sha256(path)}  {path.relative_to(output).as_posix()}"
        for path in sorted(package_files)
    ]
    (output / "PACKAGE_SHA256SUMS.txt").write_text(
        "\n".join(package_lines) + "\n", encoding="utf-8"
    )

    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
        for path in sorted(path for path in output.rglob("*") if path.is_file()):
            handle.write(path, arcname=(Path(output.name) / path.relative_to(output)).as_posix())


@app.command()
def main(
    config_path: Path = typer.Option(
        Path("configs/engineering_geology_revision.yaml"), "--config"
    ),
    output: Path = typer.Option(
        Path("submission/nhess_final_package_2026-07-18"), "--output"
    ),
    archive: Path = typer.Option(
        Path("release_candidates/NHESS_DAS_Audit_REVIEW_ASSET_2026-07-18.zip"),
        "--archive",
    ),
) -> None:
    config = _read_yaml(_project_path(config_path))
    context, number_provenance = _make_context(config)
    output_path = _project_path(output)
    _write_package(output_path, config, context, number_provenance)
    _compile_package(output_path)
    _write_checksums_and_archive(output_path, _project_path(archive), config)
    result = {
        "output": str(output_path),
        "archive": str(_project_path(archive)),
        "abstract_words": number_provenance["abstract_words"],
        "reference_entries": sum(
            1 for line in (output_path / "references.bib").read_text(encoding="utf-8").splitlines() if line.startswith("@")
        ),
        "main_tables": (output_path / "main.tex").read_text(encoding="utf-8").count("\\begin{table}"),
        "main_figures": (output_path / "main.tex").read_text(encoding="utf-8").count("\\begin{figure}"),
        "remote_mutations_performed": False,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    app()
