from __future__ import annotations

import csv
import re
import shutil
from pathlib import Path

import typer

app = typer.Typer()


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "docs" / "manuscript_final_hollin_hill_landslide_das.md"
CAPTIONS = ROOT / "docs" / "publication_figure_captions.md"
FIGURES_DIR = ROOT / "reports" / "figures" / "publication"
TABLES_DIR = ROOT / "reports" / "tables"
DEFAULT_OUTPUT = ROOT / "overleaf_package" / "das_hollin_hill_overleaf"


CITATION_MAP = {
    "1": "ouellet2024nature",
    "2": "ouellet2024zenodo",
    "3": "kang2024brienz",
    "4": "bao2012distributed",
    "5": "masoudi2016das",
    "6": "lindsey2021fiber",
    "7": "zhan2020das",
    "8": "intrieri2012lews",
    "9": "piciullo2018lews",
    "10": "caine1980rainfall",
    "11": "guzzetti2008rainfall",
    "12": "saito2015pr",
    "13": "brier1950probability",
    "14": "guo2017calibration",
    "15": "he2016resnet",
    "16": "cho2014gru",
    "17": "pan2010transfer",
    "18": "harris2020numpy",
    "19": "virtanen2020scipy",
    "20": "pedregosa2011sklearn",
    "21": "paszke2019pytorch",
    "22": "hoyer2017xarray",
}


FIGURE_FILES = {
    1: "figure_1_hollin_phase_evidence.pdf",
    2: "figure_6_leakage_control_summary.pdf",
    3: "figure_4_warning_tradeoff_summary.pdf",
    4: "figure_5_brienz_transfer_summary.pdf",
}


FIGURE_LABELS = {
    1: "fig:phase-evidence",
    2: "fig:leakage-control",
    3: "fig:warning-tradeoff",
    4: "fig:brienz-transfer",
}


SUPPLEMENTARY_FIGURE_FILES = [
    "figure_2_reproducible_workflow.png",
    "figure_3_model_classification_summary.png",
    "figure_1_hollin_phase_evidence.png",
    "figure_6_leakage_control_summary.png",
    "figure_4_warning_tradeoff_summary.png",
    "figure_5_brienz_transfer_summary.png",
]


BIBTEX = r"""@article{ouellet2024nature,
  author  = {Ouellet, S. M. and others},
  title   = {Previously hidden landslide processes revealed using distributed acoustic sensing with nanostrain-rate sensitivity},
  journal = {Nature Communications},
  volume  = {15},
  pages   = {6239},
  year    = {2024},
  doi     = {10.1038/s41467-024-50604-6}
}

@misc{ouellet2024zenodo,
  author = {Ouellet, S. M. and others},
  title  = {Dataset for Previously hidden landslide processes revealed using distributed acoustic sensing with nanostrain-rate sensitivity},
  year   = {2024},
  doi    = {10.5281/zenodo.8356348},
  url    = {https://zenodo.org/records/8356348}
}

@misc{kang2024brienz,
  author = {Kang, Jiahui and Walter, Fabian and Paitz, Patrick and Aichele, Johannes and Edme, Pascal and Meier, Lorenz and Fichtner, Andreas},
  title  = {Distributed Acoustic Sensing Brienz},
  howpublished = {EnviDat dataset, version 1.0},
  year   = {2024},
  doi    = {10.16904/envidat.541},
  url    = {https://doi.org/10.16904/envidat.541}
}

@article{bao2012distributed,
  author  = {Bao, Xiaoyi and Chen, Liang},
  title   = {Recent progress in distributed fiber optic sensors},
  journal = {Sensors},
  volume  = {12},
  pages   = {8601--8639},
  year    = {2012},
  doi     = {10.3390/s120708601}
}

@article{masoudi2016das,
  author  = {Masoudi, A. and Newson, T. P.},
  title   = {Contributed review: distributed optical fibre dynamic strain sensing},
  journal = {Review of Scientific Instruments},
  volume  = {87},
  pages   = {011501},
  year    = {2016},
  doi     = {10.1063/1.4939482}
}

@article{lindsey2021fiber,
  author  = {Lindsey, N. J. and Martin, E. R.},
  title   = {Fiber-optic seismology},
  journal = {Annual Review of Earth and Planetary Sciences},
  volume  = {49},
  pages   = {309--336},
  year    = {2021},
  doi     = {10.1146/annurev-earth-072420-065213}
}

@article{zhan2020das,
  author  = {Zhan, Zhongwen},
  title   = {Distributed acoustic sensing turns fiber-optic cables into sensitive seismic antennas},
  journal = {Seismological Research Letters},
  volume  = {91},
  pages   = {1--15},
  year    = {2020},
  doi     = {10.1785/0220190112}
}

@article{intrieri2012lews,
  author  = {Intrieri, E. and Gigli, G. and Mugnai, F. and Fanti, R. and Casagli, N.},
  title   = {Design and implementation of a landslide early warning system},
  journal = {Engineering Geology},
  volume  = {147--148},
  pages   = {124--136},
  year    = {2012},
  doi     = {10.1016/j.enggeo.2012.07.017}
}

@article{piciullo2018lews,
  author  = {Piciullo, L. and Calvello, M. and Cepeda, J. M.},
  title   = {Territorial early warning systems for rainfall-induced landslides},
  journal = {Earth-Science Reviews},
  volume  = {179},
  pages   = {228--247},
  year    = {2018},
  doi     = {10.1016/j.earscirev.2018.02.013}
}

@article{caine1980rainfall,
  author  = {Caine, N.},
  title   = {The rainfall intensity-duration control of shallow landslides and debris flows},
  journal = {Geografiska Annaler: Series A, Physical Geography},
  volume  = {62},
  pages   = {23--27},
  year    = {1980},
  doi     = {10.2307/520449}
}

@article{guzzetti2008rainfall,
  author  = {Guzzetti, F. and Peruccacci, S. and Rossi, M. and Stark, C. P.},
  title   = {The rainfall intensity-duration control of shallow landslides and debris flows: an update},
  journal = {Landslides},
  volume  = {5},
  pages   = {3--17},
  year    = {2008},
  doi     = {10.1007/s10346-007-0112-1}
}

@article{saito2015pr,
  author  = {Saito, T. and Rehmsmeier, M.},
  title   = {The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets},
  journal = {PLOS ONE},
  volume  = {10},
  pages   = {e0118432},
  year    = {2015},
  doi     = {10.1371/journal.pone.0118432}
}

@article{brier1950probability,
  author  = {Brier, G. W.},
  title   = {Verification of forecasts expressed in terms of probability},
  journal = {Monthly Weather Review},
  volume  = {78},
  pages   = {1--3},
  year    = {1950},
  doi     = {10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2}
}

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On calibration of modern neural networks},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning},
  pages     = {1321--1330},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.04599}
}

@inproceedings{he2016resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep residual learning for image recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition},
  pages     = {770--778},
  year      = {2016},
  doi       = {10.1109/CVPR.2016.90}
}

@inproceedings{cho2014gru,
  author    = {Cho, Kyunghyun and others},
  title     = {Learning phrase representations using RNN encoder-decoder for statistical machine translation},
  booktitle = {Proceedings of EMNLP},
  pages     = {1724--1734},
  year      = {2014},
  url       = {https://arxiv.org/abs/1406.1078}
}

@article{pan2010transfer,
  author  = {Pan, Sinno Jialin and Yang, Qiang},
  title   = {A survey on transfer learning},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  volume  = {22},
  pages   = {1345--1359},
  year    = {2010},
  doi     = {10.1109/TKDE.2009.191}
}

@article{harris2020numpy,
  author  = {Harris, Charles R. and others},
  title   = {Array programming with NumPy},
  journal = {Nature},
  volume  = {585},
  pages   = {357--362},
  year    = {2020},
  doi     = {10.1038/s41586-020-2649-2}
}

@article{virtanen2020scipy,
  author  = {Virtanen, Pauli and others},
  title   = {SciPy 1.0: fundamental algorithms for scientific computing in Python},
  journal = {Nature Methods},
  volume  = {17},
  pages   = {261--272},
  year    = {2020},
  doi     = {10.1038/s41592-019-0686-2}
}

@article{pedregosa2011sklearn,
  author  = {Pedregosa, Fabian and others},
  title   = {Scikit-learn: machine learning in Python},
  journal = {Journal of Machine Learning Research},
  volume  = {12},
  pages   = {2825--2830},
  year    = {2011}
}

@inproceedings{paszke2019pytorch,
  author    = {Paszke, Adam and others},
  title     = {PyTorch: an imperative style, high-performance deep learning library},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {32},
  year      = {2019}
}

@article{hoyer2017xarray,
  author  = {Hoyer, Stephan and Hamman, Joe},
  title   = {xarray: N-D labeled arrays and datasets in Python},
  journal = {Journal of Open Research Software},
  volume  = {5},
  pages   = {10},
  year    = {2017},
  doi     = {10.5334/jors.148}
}
"""


def expand_citation_numbers(raw: str) -> list[str]:
    out: list[str] = []
    for part in raw.split(","):
        part = part.strip()
        if "-" in part:
            start, end = [int(x.strip()) for x in part.split("-", 1)]
            out.extend(str(i) for i in range(start, end + 1))
        else:
            out.append(part)
    return out


def latex_escape(text: str) -> str:
    citation_tokens: dict[str, str] = {}
    code_tokens: dict[str, str] = {}

    def save_citation(match: re.Match[str]) -> str:
        numbers = expand_citation_numbers(match.group(1))
        keys = [CITATION_MAP[number] for number in numbers if number in CITATION_MAP]
        token = f"@@CITE{len(citation_tokens)}@@"
        citation_tokens[token] = "\\citep{" + ",".join(keys) + "}"
        return token

    def save_code(match: re.Match[str]) -> str:
        token = f"@@TT{len(code_tokens)}@@"
        code_tokens[token] = match.group(1)
        return token

    def escape_code(raw: str) -> str:
        code_replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "<": r"$<$",
            ">": r"$>$",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }
        return "".join(code_replacements.get(char, char) for char in raw)

    text = re.sub(r"\[([0-9,\-\s]+)\]", save_citation, text)
    text = re.sub(r"`([^`]+)`", save_code, text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "<": r"$<$",
        ">": r"$>$",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = "".join(replacements.get(char, char) for char in text)
    escaped = escaped.replace("+/-", r"$\pm$")
    for token, raw_code in code_tokens.items():
        escaped = escaped.replace(token, r"\texttt{" + escape_code(raw_code) + "}")
    for token, command in citation_tokens.items():
        escaped = escaped.replace(token, command)
    escaped = escaped.replace("ROC-AUC", r"ROC--AUC")
    escaped = escaped.replace("pre-rainfall", r"pre-rainfall")
    return escaped


def strip_reference_section(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if line.strip() == "## References":
            break
        out.append(line)
    return out


def read_figure_captions() -> dict[int, str]:
    text = CAPTIONS.read_text(encoding="utf-8")
    captions: dict[int, str] = {}
    for match in re.finditer(r"> Figure\s+(\d+)\.\s+(.+?)(?=\n\n###|\n\n##|\Z)", text, re.S):
        figure_number = int(match.group(1))
        caption = " ".join(line.strip().lstrip("> ").strip() for line in match.group(2).splitlines())
        captions[figure_number] = caption
    return captions


def figure_block(number: int, captions: dict[int, str]) -> str:
    filename = FIGURE_FILES[number]
    label = FIGURE_LABELS[number]
    caption = latex_escape(captions[number])
    return "\n".join(
        [
            r"\begin{figure}[!htbp]",
            r"\centering",
            rf"\includegraphics[width=0.92\textwidth]{{figures/{filename}}}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\end{figure}",
            "",
        ]
    )


def _read_table_rows(filename: str) -> list[dict[str, str]]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _fmt_cell(value: str) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.upper() == "NA":
        return "NA"
    try:
        number = float(text)
    except ValueError:
        return text.replace("_", " ")
    if abs(number) >= 100:
        return f"{number:.0f}"
    if abs(number) >= 10:
        return f"{number:.2f}"
    return f"{number:.3f}".rstrip("0").rstrip(".")


def _fmt4(value: str) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def _short_feature(value: str) -> str:
    return {
        "rainfall_only": "Rainfall only",
        "event_clock_only": "Event clock only",
        "rainfall_plus_event_clock": "Rainfall + clock",
        "das_rain": "DAS + rain",
        "das_only": "DAS only",
        "das_sequence": "DAS sequence",
        "das_sequence_rain": "DAS sequence + rain",
        "das_sequence_residual": "DAS residual sequence",
        "das_sequence_residual_rain": "DAS residual sequence + rain",
    }.get(value, value.replace("_", " "))


def _short_model(value: str) -> str:
    replacements = {
        "logistic_regression_control": "Logistic control",
        "logistic_regression": "Logistic regression",
        "hist_gradient_boosting": "Hist. gradient boosting",
        "random_forest": "Random forest",
        "sequence_cnn_gru": "CNN-GRU",
        "sequence_cnn_gru_rain": "CNN-GRU + rain",
        "residual_sequence_cnn_gru_brienz_autoencoder": "Brienz residual CNN-GRU",
        "residual_sequence_cnn_gru_scratch": "Scratch residual CNN-GRU",
        "residual_sequence_cnn_gru_rain_brienz_autoencoder": "Brienz residual CNN-GRU + rain",
        "residual_sequence_cnn_gru_rain_scratch": "Scratch residual CNN-GRU + rain",
        "frozen_residual_gru_brienz_autoencoder": "Frozen Brienz GRU",
        "frozen_residual_gru_random": "Frozen random GRU",
    }
    return replacements.get(value, value.replace("_", " "))


def _selected_rows(filename: str, columns: list[str], transform: dict[str, str] | None = None) -> list[list[str]]:
    rows = _read_table_rows(filename)
    out: list[list[str]] = []
    transform = transform or {}
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if transform.get(column) == "feature":
                values.append(_short_feature(value))
            elif transform.get(column) == "model":
                values.append(_short_model(value))
            elif transform.get(column) == "baseline":
                values.append(value.replace("_", " "))
            elif transform.get(column) == "initialization":
                values.append(value.replace("_", " "))
            elif column in {"n_alerts", "false_alerts_before_rainfall", "n_sections", "total_channels"}:
                try:
                    values.append(str(int(float(value))))
                except ValueError:
                    values.append(value)
            else:
                values.append(_fmt_cell(value))
        out.append(values)
    return out


def main_table_block(
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
    note: str | None = None,
    column_spec: str | None = None,
    fit_to_width: bool = False,
) -> str:
    if not rows:
        return ""
    column_spec = column_spec or "@{}" + "l" * len(headers) + "@{}"
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"{\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
    ]
    if fit_to_width:
        lines.append(r"\begin{adjustbox}{max width=\textwidth}")
    lines.extend(
        [
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        " & ".join(latex_escape(header) for header in headers) + r" \\",
        r"\midrule",
        ]
    )
    for row in rows:
        lines.append(" & ".join(latex_escape(cell) for cell in row) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
        ]
    )
    if fit_to_width:
        lines.append(r"\end{adjustbox}")
    lines.append(r"}")
    if note:
        lines.append(r"\caption*{\footnotesize " + latex_escape(note) + "}")
    lines.extend([r"\end{table}", ""])
    return "\n".join(lines)


def sequence_count_rows() -> list[list[str]]:
    path = ROOT / "data" / "processed" / "hollin_hill" / "sequence_windows_30min_metadata.csv"
    if not path.exists():
        return []
    counts: dict[int, dict[str, int]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            section = int(row["section"])
            target = int(row["target"])
            counts.setdefault(section, {"n": 0, "positive": 0})
            counts[section]["n"] += 1
            counts[section]["positive"] += target
    rows = []
    for section in sorted(counts):
        n = counts[section]["n"]
        positive = counts[section]["positive"]
        split = "train" if section <= 4 else "validation" if section == 5 else "test"
        rows.append(
            [
                str(section),
                split,
                str(n),
                str(positive),
                str(n - positive),
                f"{positive / max(n, 1):.3f}",
            ]
        )
    return rows


def architecture_rows() -> list[list[str]]:
    return [
        [
            "Single-window CNN",
            "96 x 96 x 1 DAS tensor",
            "Conv blocks 16/32/64 or residual 16/32/64; adaptive average pool; optional 16-unit rain encoder",
            "AdamW, LR 1e-3, WD 1e-4",
            "10 epochs, batch 64",
            "Seed 42",
        ],
        [
            "Temporal CNN-GRU",
            "Six 5 min DAS tensors (30 min)",
            "Frame encoder 8/16/32 conv channels, 48-d embedding, GRU hidden 56, attention head, optional 16-unit rain encoder",
            "AdamW, LR 8e-4, WD 1e-4",
            "6 epochs, batch 32",
            "Seed 42",
        ],
        [
            "Frozen Brienz temporal transfer",
            "Brienz residual DAS embeddings",
            "Frozen 64-d residual encoder plus GRU hidden 64 and attention head",
            "AdamW, LR 1e-3, WD 1e-4",
            "20 epochs, batch 128",
            "Seed 42 and seed summaries",
        ],
        [
            "End-to-end Brienz temporal transfer",
            "Brienz-pretrained residual sequence tensors",
            "Residual temporal CNN-GRU, hidden 64, 1 epoch frozen encoder warm-up, full fine-tuning",
            "Pretrain LR 1e-3; fine-tune LR 8e-4; WD 1e-4",
            "8 pretrain + 8 fine-tune epochs, batch 48",
            "Seeds 7, 42, 123",
        ],
    ]


def architecture_summary_rows() -> list[list[str]]:
    return [
        [
            "Single-window CNN",
            "One 96 x 96 DAS tensor; optional rainfall vector",
            "Compact or residual convolutional encoder, adaptive pooling, binary phase head; rainfall-fused variants concatenate a small rainfall embedding before classification.",
        ],
        [
            "Temporal CNN-GRU",
            "Six consecutive 5 min DAS tensors (30 min history)",
            "Shared convolutional frame encoder, GRU temporal model, attention pooling, and binary phase head; evaluated as DAS-only and DAS + rainfall.",
        ],
        [
            "Frozen Brienz transfer",
            "Brienz-pretrained residual DAS embeddings",
            "Self-supervised residual encoder is frozen; a GRU/attention classification head is trained on Hollin Hill sequences to isolate transfer of DAS representation structure.",
        ],
        [
            "End-to-end Brienz transfer",
            "Brienz-initialized residual DAS sequence model",
            "Residual temporal CNN-GRU is initialized from Brienz pretraining and fine-tuned on Hollin Hill, with scratch models used as transfer controls.",
        ],
    ]


def baseline_operating_rows() -> list[list[str]]:
    return [
        ["Feature window", "60 s DAS feature windows with 50 percent overlap; replay timeline step is 30 s."],
        ["Baseline normalization", "First 18 h of the record; log-RMS and log-p95 strain-rate features robustly centered and scaled with median/MAD."],
        ["Risk score", "Max over sections of 0.45 log-RMS z + 0.35 log-p95 z + 0.20 scaled 6 h rainfall."],
        ["Rainfall gate", "6 h rainfall accumulation of at least 0.50 mm required before WATCH or high-alert states are allowed."],
        ["WATCH threshold", "Risk score at least 2.50 after the rainfall gate."],
        ["High-alert threshold", "Risk score at least 3.50 after the rainfall gate."],
        ["Persistence", "Alert emitted only after 5 consecutive replay steps meet WATCH/high-alert state logic."],
        ["Cooldown", "90 min cooldown after each emitted alert to reduce duplicate alert bursts."],
    ]


def warning_robustness_rows() -> list[list[str]]:
    rows = _read_table_rows("table_7_warning_uncertainty.csv")
    out = []
    for row in rows:
        try:
            n = int(float(row.get("n", "0")))
        except ValueError:
            n = 0
        if n <= 0:
            continue
        method = row.get("method", "").replace("_", " ")
        out.append(
            [
                row.get("analysis", "").replace("_", " "),
                row.get("analysis_group", "").replace("_", " "),
                method,
                str(n),
                _fmt_cell(row.get("estimate", "")),
                _fmt_cell(row.get("q025", "")),
                _fmt_cell(row.get("q500", "")),
                _fmt_cell(row.get("q975", "")),
            ]
        )
    return out


def _short_time(value: str) -> str:
    text = value.replace("T", " ")
    if "." in text:
        text = text.split(".", 1)[0]
    return text


def _mean_sd(row: dict[str, str], mean_key: str, sd_key: str) -> str:
    return f"{_fmt_cell(row.get(mean_key, ''))} +/- {_fmt_cell(row.get(sd_key, ''))}"


def benchmark_design_rows() -> list[list[str]]:
    dataset = _read_table_rows("table_1_dataset_summary.csv")
    phases = {row.get("phase", ""): row for row in _read_table_rows("table_2_phase_summary.csv")}
    sequence_rows = sequence_count_rows()
    if not dataset:
        return []

    row = dataset[0]
    total_sequences = sum(int(values[2]) for values in sequence_rows)
    total_positive = sum(int(values[3]) for values in sequence_rows)
    total_negative = sum(int(values[4]) for values in sequence_rows)
    positive_fraction = total_positive / max(total_sequences, 1)
    head_scarp = phases.get("head_scarp_initiation", {})
    rupture = phases.get("rupture_triggering", {})

    return [
        [
            "Record",
            f"{_short_time(row.get('start_time', ''))} to {_short_time(row.get('end_time', ''))}; "
            f"{_fmt_cell(row.get('sample_interval_s', ''))} s processed samples",
        ],
        [
            "DAS coverage",
            f"{_fmt_cell(row.get('n_sections', ''))} sections; "
            f"{_fmt_cell(row.get('total_channels', ''))} total channels; "
            "5 min windows resized to 96 x 96 tensors",
        ],
        ["Supervised split", "Sections 1-4 train, section 5 validation, section 6 test"],
        [
            "Temporal sequences",
            f"{total_sequences:,} total 30 min sequences; {total_positive:,} positive, "
            f"{total_negative:,} negative ({positive_fraction:.1%} positive)",
        ],
        [
            "Alert anchors",
            f"Head-scarp onset {_short_time(head_scarp.get('start', ''))}; "
            f"rupture-zone trigger {_short_time(rupture.get('start', ''))}",
        ],
        ["Label caveat", "Literature-derived approximate intervals, not dense expert annotations"],
    ]


def leakage_summary_rows() -> list[list[str]]:
    classification = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_28_leakage_control_classification_metrics.csv")
    }
    warning = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_29_leakage_control_warning_replay.csv")
    }
    rows = []
    for key in ["rainfall_only", "event_clock_only", "rainfall_plus_event_clock"]:
        cls = classification.get(key, {})
        replay = warning.get(key, {})
        rows.append(
            [
                _short_feature(key),
                _fmt_cell(cls.get("average_precision", "")),
                _fmt_cell(cls.get("balanced_accuracy", "")),
                _fmt_cell(cls.get("brier", "")),
                _fmt_cell(replay.get("lead_hours_first_warning_to_rupture", "")),
                _fmt_cell(replay.get("time_under_warning_hours", "")),
                _fmt_cell(replay.get("false_alerts_before_rainfall", "")),
            ]
        )
    return rows


def temporal_sequence_summary_rows() -> list[list[str]]:
    classification = {
        row.get("feature_set", ""): row for row in _read_table_rows("table_12_sequence_classification_metrics.csv")
    }
    fixed = {row.get("feature_set", ""): row for row in _read_table_rows("table_13_sequence_warning_replay.csv")}
    selected = {row.get("feature_set", ""): row for row in _read_table_rows("table_14_sequence_operating_points.csv")}
    rows = []
    for key in ["das_sequence_rain", "das_sequence"]:
        cls = classification.get(key, {})
        fixed_replay = fixed.get(key, {})
        selected_replay = selected.get(key, {})
        rows.append(
            [
                _short_feature(key),
                _fmt_cell(cls.get("average_precision", "")),
                _fmt_cell(cls.get("balanced_accuracy", "")),
                _fmt_cell(fixed_replay.get("lead_hours_first_warning_to_rupture", "")),
                _fmt_cell(selected_replay.get("lead_hours_first_warning_to_rupture", "")),
                _fmt_cell(selected_replay.get("time_under_warning_hours", "")),
                _fmt_cell(selected_replay.get("false_alerts_before_rainfall", "")),
            ]
        )
    return rows


def transfer_seed_summary_rows() -> list[list[str]]:
    rows = []
    for row in _read_table_rows("table_26_sequence_end_to_end_transfer_seed_summary.csv"):
        rows.append(
            [
                row.get("initialization", "").replace("_", " "),
                _mean_sd(row, "average_precision_mean", "average_precision_std"),
                _mean_sd(row, "balanced_accuracy_mean", "balanced_accuracy_std"),
                _mean_sd(row, "f1_mean", "f1_std"),
                _mean_sd(row, "brier_mean", "brier_std"),
            ]
        )
    return rows


def compact_warning_robustness_rows() -> list[list[str]]:
    rows = []
    method_names = {
        "das_rain_gated": "DAS + rain gated",
        "ml_das_rain_logistic_regression": "ML DAS + rain logistic",
        "baseline_das_rain": "Baseline DAS + rain",
    }
    keep = {
        ("label_timing_jitter", "baseline_comparison", "das_rain_gated"): "Label timing",
        ("label_timing_jitter", "ml_default_replay", "ml_das_rain_logistic_regression"): "Label timing",
        ("threshold_grid_sensitivity", "zero_false_positive_threshold_grid", "baseline_das_rain"): "Threshold grid",
        (
            "threshold_grid_sensitivity",
            "zero_false_positive_threshold_grid",
            "ml_das_rain_logistic_regression",
        ): "Threshold grid",
    }
    for row in _read_table_rows("table_7_warning_uncertainty.csv"):
        key = (row.get("analysis", ""), row.get("analysis_group", ""), row.get("method", ""))
        if key not in keep:
            continue
        method = method_names.get(row.get("method", ""), row.get("method", "").replace("_", " "))
        interval = f"{_fmt_cell(row.get('q025', ''))}-{_fmt_cell(row.get('q975', ''))}"
        try:
            n_value = str(int(float(row.get("n", "0"))))
        except ValueError:
            n_value = row.get("n", "")
        rows.append(
            [
                keep[key],
                method,
                _fmt_cell(row.get("estimate", "")),
                interval,
                n_value,
            ]
        )
    return rows


def evaluation_scope_rows() -> list[list[str]]:
    return [
        [
            "Transparent DAS-rain baseline",
            "none",
            "fixed rules only",
            "all sections in transparent replay",
            "Not a held-out-section supervised model; used as an interpretable alert-rule baseline.",
        ],
        [
            "ML/DL Hollin Hill models",
            "sections 1-4",
            "section 5",
            "section 6",
            "Same rainfall event and global phase labels; not event-independent validation.",
        ],
        [
            "Rainfall-only controls",
            "sections 1-4 rows",
            "section 5 rows",
            "section 6 rows and unique timestamps",
            "Repeated cable-section rows do not add independent rainfall information.",
        ],
        [
            "Brienz transfer",
            "Brienz pretraining plus Hollin 1-4",
            "section 5",
            "section 6",
            "Preliminary representation-transfer stress test, not direct lead-time validation.",
        ],
    ]


def rainfall_temporal_ablation_rows() -> list[list[str]]:
    metrics = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_30_rainfall_temporal_ablation_metrics.csv")
        if row.get("split", "") == "test"
    }
    replay = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_31_rainfall_temporal_ablation_operating_points.csv")
    }
    rows = []
    for key in ["rainfall_mlp", "rainfall_temporal_gru"]:
        m = metrics.get(key, {})
        r = replay.get(key, {})
        rows.append(
            [
                key.replace("_", " "),
                _fmt4(m.get("average_precision", "")),
                _fmt4(m.get("balanced_accuracy", "")),
                _fmt_cell(r.get("lead_hours_first_high_to_rupture", "")),
                _fmt_cell(r.get("time_in_high_alert_hours", "")),
                _fmt_cell(r.get("high_alert_hours_after_rain_before_rupture", "")),
            ]
        )
    return rows


def unique_timestamp_control_rows() -> list[list[str]]:
    rows_by_key = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_32_unique_timestamp_control_metrics.csv")
    }
    rows = []
    for key in ["rainfall_only", "rainfall_mlp", "rainfall_temporal_gru", "event_clock_only"]:
        row = rows_by_key.get(key, {})
        rows.append(
            [
                key.replace("_", " "),
                _fmt_cell(row.get("n_unique_timestamps", "")),
                _fmt4(row.get("average_precision", "")),
                _fmt4(row.get("balanced_accuracy", "")),
                _fmt_cell(row.get("brier", "")),
            ]
        )
    return rows


def alert_burden_rows() -> list[list[str]]:
    rows_by_key = {
        row.get("feature_set", ""): row
        for row in _read_table_rows("table_33_alert_burden_metrics.csv")
    }
    labels = {
        "rainfall_only": "rainfall logistic",
        "rainfall_temporal_gru": "rainfall temporal GRU",
        "das_sequence": "DAS-only CNN-GRU",
        "das_sequence_rain": "DAS + rain CNN-GRU",
    }
    rows = []
    for key, label in labels.items():
        row = rows_by_key.get(key, {})
        rows.append(
            [
                label,
                _fmt_cell(row.get("lead_hours_first_high_to_rupture", "")),
                _fmt_cell(row.get("time_in_high_alert_hours", "")),
                _fmt_cell(row.get("high_alert_hours_after_rain_before_rupture", "")),
                _fmt_cell(row.get("post_peak_high_alert_hours", "")),
                _fmt_cell(row.get("high_alert_time_precision", "")),
            ]
        )
    return rows


def brienz_collapse_window_rows() -> list[list[str]]:
    rows = []
    for row in _read_table_rows("table_34_brienz_collapse_window_audit.csv"):
        rows.append(
            [
                row.get("Date", ""),
                row.get("Input files", ""),
                row.get("Input coverage (h)", ""),
                row.get("C2 >= 0.75 (h)", ""),
                row.get("C2 p95", ""),
                row.get("Radar events", ""),
                row.get("STA/LTA events", ""),
            ]
        )
    return rows


def inline_table_for_heading(section: str, heading: str, inserted: set[str]) -> str:
    blocks = []

    def add(
        table_id: str,
        caption: str,
        headers: list[str],
        rows: list[list[str]],
        note: str | None = None,
        column_spec: str | None = None,
        fit_to_width: bool = False,
    ) -> None:
        if table_id in inserted:
            return
        block = main_table_block(
            caption,
            table_id,
            headers,
            rows,
            note=note,
            column_spec=column_spec,
            fit_to_width=fit_to_width,
        )
        if block:
            blocks.append(block)
            inserted.add(table_id)

    if (section, heading) == ("Data", "Hollin Hill"):
        add(
            "table:benchmark-design",
            "Compact Hollin Hill benchmark design summary.",
            ["Item", "Value"],
            benchmark_design_rows(),
            note=(
                "The full dataset, phase, and section-count tables are reported as "
                "Supplementary Tables S1-S34."
            ),
            column_spec=r"@{}p{0.22\textwidth}p{0.70\textwidth}@{}",
        )

    if (section, heading) == ("Methods", "Splitting Protocol"):
        add(
            "table:evaluation-scope",
            "Evaluation scope and section usage.",
            ["Model family", "Training", "Validation", "Replay", "Interpretation"],
            evaluation_scope_rows(),
            note=(
                "All Hollin Hill supervised results are same-event replay analyses. "
                "Only DAS sections are held out; rainfall chronology and phase anchors are shared."
            ),
            column_spec=r"@{}p{0.18\textwidth}p{0.14\textwidth}p{0.13\textwidth}p{0.16\textwidth}p{0.31\textwidth}@{}",
        )

    if (section, heading) == ("Methods", "Transparent Alert Baseline"):
        add(
            "table:baseline-operating-rules",
            "Transparent DAS-rain baseline operating rules.",
            ["Component", "Value"],
            baseline_operating_rows(),
            note=(
                "These rules define the transparent baseline replay; ML/DL operating points are "
                "selected separately on validation section 5 and replayed unchanged on test cable section 6."
            ),
            column_spec=r"@{}p{0.24\textwidth}p{0.68\textwidth}@{}",
        )

    if (section, heading) == ("Methods", "Deep Learning"):
        add(
            "table:architecture-summary",
            "Compact neural-model architecture summary.",
            ["Model family", "Input", "Architecture summary"],
            architecture_summary_rows(),
            note=(
                "Optimizer, learning-rate, batch-size, epoch, weight-decay, and seed settings are "
                "reported in Supplementary Tables S1-S34."
            ),
            column_spec=r"@{}p{0.21\textwidth}p{0.24\textwidth}p{0.47\textwidth}@{}",
        )

    if (section, heading) == ("Results", "Transparent Baselines"):
        add(
            "table:baseline-warning",
            "Transparent baseline alert replay.",
            ["Baseline", "Alerts", "Pre-rain FP", "WATCH lead", "High-alert lead", "Alert time"],
            _selected_rows(
                "table_3_baseline_warning_comparison.csv",
                [
                    "baseline",
                    "n_alerts",
                    "false_alerts_before_rainfall",
                    "lead_hours_first_watch_to_head_scarp_onset",
                    "lead_hours_first_warning_to_rupture",
                    "time_under_warning_hours",
                ],
                {"baseline": "baseline"},
            ),
            note=(
                "Lead and alert-duration columns are hours; Pre-rain FP is the number of "
                "pre-rainfall false-positive alerts. The DAS plus rainfall-gated baseline is the "
                "strongest transparent operating point without pre-rainfall false alerts."
            ),
            column_spec=r"@{}lccccc@{}",
            fit_to_width=True,
        )

    if (section, heading) == ("Results", "Chronology-Confounding Controls"):
        add(
            "table:unique-timestamp-controls",
            "Unique-timestamp chronology-control classification.",
            ["Control", "n times", "AP", "BA", "Brier"],
            unique_timestamp_control_rows(),
            note=(
                "Rows are grouped by sequence end time on same-event section 6 so repeated cable-section "
                "rows do not inflate rainfall-control sample counts."
            ),
            column_spec=r"@{}lcccc@{}",
            fit_to_width=True,
        )
        add(
            "table:rainfall-temporal-ablation",
            "Rainfall-only neural temporal ablations.",
            ["Control", "AP", "BA", "High-alert lead", "High-alert time", "Pre-rupture high-alert"],
            rainfall_temporal_ablation_rows(),
            note=(
                "Lead and duration columns are hours. These models use no DAS tensor input and therefore "
                "test whether temporal architecture alone explains the rainfall-fused neural score."
            ),
            column_spec=r"@{}lccccc@{}",
            fit_to_width=True,
        )
        add(
            "table:alert-burden",
            "High-alert burden for selected same-event replay models.",
            ["Model", "Lead", "High-alert time", "Pre-rupture high-alert", "Post-peak high-alert", "Time precision"],
            alert_burden_rows(),
            note=(
                "Duration columns are hours. Pre-rupture high-alert counts high-alert time after rainfall begins "
                "and before the approximate rupture anchor; time precision is the fraction of high-alert time within positive phases."
            ),
            column_spec=r"@{}lccccc@{}",
            fit_to_width=True,
        )
        add(
            "table:leakage-summary",
            "Chronology-confounding and event-clock control summary.",
            ["Control", "AP", "BA", "Brier", "High-alert lead", "Alert time", "Pre-rain FP"],
            leakage_summary_rows(),
            note=(
                "Lead and alert-duration columns are hours; Pre-rain FP is the number of "
                "pre-rainfall false-positive alerts. Rainfall-only performance shows that the "
                "single-event phase labels are strongly coupled to storm chronology; event-clock-only "
                "is an intentional non-deployable leakage probe."
            ),
            column_spec=r"@{}lcccccc@{}",
            fit_to_width=True,
        )

    if (section, heading) == ("Results", "Temporal CNN-GRU Models"):
        add(
            "table:sequence-summary",
            "Temporal CNN-GRU classification and alert replay summary.",
            [
                "Feature set",
                "AP",
                "BA",
                "Fixed lead",
                "Selected lead",
                "Selected alert",
                "Pre-rain FP",
            ],
            temporal_sequence_summary_rows(),
            note=(
                "Lead and alert-duration columns are hours; Pre-rain FP is the number of "
                "pre-rainfall false-positive alerts. Fixed replay uses default probabilities; selected "
                "replay uses thresholds chosen on validation section 5 and replayed unchanged on test cable section 6."
            ),
            column_spec=r"@{}lcccccc@{}",
            fit_to_width=True,
        )

    if (section, heading) == ("Results", "Brienz External Audit"):
        add(
            "table:brienz-collapse-window",
            "Brienz collapse-window compact DAS audit.",
            ["Date", "Files", "Coverage", "C2 high", "C2 p95", "Radar", "STA/LTA"],
            brienz_collapse_window_rows(),
            note=(
                "Coverage is clipped civil-day compact-file coverage in hours; C2 duration is hours at "
                "threshold 0.75. Input files are compact CSDM input-pixelate HDF5 products; C2 is the "
                "published Brienz detector stream. This table audits external collapse-window context "
                "and is not Hollin Hill validation."
            ),
            column_spec=r"@{}lcccccc@{}",
            fit_to_width=True,
        )

    if (section, heading) == ("Results", "Brienz-to-Hollin Representation Transfer"):
        add(
            "table:transfer-seed-summary",
            "Brienz-to-Hollin end-to-end temporal transfer seed summary.",
            ["Init.", "AP mean +/- SD", "Bal. acc. mean +/- SD", "F1 mean +/- SD", "Brier mean +/- SD"],
            transfer_seed_summary_rows(),
            note="Complete transfer tables, including frozen-transfer settings, are reported as Supplementary Tables S1-S34.",
            column_spec=r"@{}lcccc@{}",
        )

    if (section, heading) == ("Results", "Lead-Time Robustness"):
        add(
            "table:warning-robustness",
            "Compact lead-time robustness summary.",
            ["Analysis", "Method", "Estimate (h)", "q2.5-q97.5 (h)", "n"],
            compact_warning_robustness_rows(),
            note="Intervals are sensitivity intervals under approximate labels or threshold grids, not independent multi-event confidence intervals.",
            column_spec=r"@{}llccc@{}",
        )

    return "\n".join(blocks)


def convert_manuscript() -> str:
    lines = strip_reference_section(MANUSCRIPT.read_text(encoding="utf-8").splitlines())
    title = ""
    abstract_lines: list[str] = []
    keywords = ""
    body_lines: list[str] = []
    mode = "preamble"
    skip_next_date = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            skip_next_date = True
            continue
        if skip_next_date and stripped.startswith("Final submission package date:"):
            skip_next_date = False
            continue
        if stripped == "## Abstract":
            mode = "abstract"
            continue
        if stripped == "## Keywords":
            mode = "keywords"
            continue
        if stripped.startswith("## "):
            mode = "body"
        if mode == "abstract":
            if stripped:
                abstract_lines.append(stripped)
            continue
        if mode == "keywords":
            if stripped:
                keywords = (keywords + " " + stripped).strip()
            continue
        if mode == "body":
            body_lines.append(line)

    captions = read_figure_captions()
    figure_inserted: set[int] = set()
    table_inserted: set[str] = set()
    body_parts: list[str] = []
    paragraph: list[str] = []
    current_section = ""
    current_subsection = ""

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        text = " ".join(paragraph)
        body_parts.append(latex_escape(text) + "\n")
        for number in sorted(FIGURE_FILES):
            if f"Figure {number}" in text and number not in figure_inserted:
                body_parts.append(figure_block(number, captions))
                figure_inserted.add(number)
        if current_subsection:
            table_block = inline_table_for_heading(current_section, current_subsection, table_inserted)
            if table_block:
                body_parts.append(table_block)
        paragraph = []

    for line in body_lines:
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("## "):
            flush_paragraph()
            current_subsection = ""
            heading = re.sub(r"^\d+\.\s*", "", stripped[3:].strip())
            current_section = heading
            if heading in {"Data and Code Availability"}:
                body_parts.append(r"\section*{" + latex_escape(heading) + "}\n")
            else:
                body_parts.append(r"\section{" + latex_escape(heading) + "}\n")
        elif stripped.startswith("### "):
            flush_paragraph()
            heading = re.sub(r"^\d+\.\d+\s*", "", stripped[4:].strip())
            current_subsection = heading
            body_parts.append(r"\subsection{" + latex_escape(heading) + "}\n")
        elif stripped.startswith("- "):
            flush_paragraph()
            body_parts.append(r"\begin{itemize}" + "\n")
            body_parts.append(r"\item " + latex_escape(stripped[2:].strip()) + "\n")
            body_parts.append(r"\end{itemize}" + "\n")
        else:
            paragraph.append(stripped)
    flush_paragraph()

    preamble = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{adjustbox}}
\usepackage{{booktabs}}
\usepackage{{amsmath}}
\usepackage{{url}}
\usepackage{{float}}
\usepackage[section]{{placeins}}
\usepackage{{microtype}}
\usepackage[hidelinks]{{hyperref}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage{{authblk}}
\usepackage{{caption}}
\setlength{{\textfloatsep}}{{10pt plus 2pt minus 2pt}}
\setlength{{\floatsep}}{{8pt plus 2pt minus 2pt}}
\setlength{{\intextsep}}{{8pt plus 2pt minus 2pt}}

\title{{{latex_escape(title)}}}
\author[1]{{Authors omitted for peer review}}
\affil[1]{{Affiliations omitted for peer review}}
\date{{}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{latex_escape(" ".join(abstract_lines))}
\end{{abstract}}

\noindent\textbf{{Keywords:}} {latex_escape(keywords)}

"""
    ending = r"""
\bibliographystyle{unsrtnat}
\bibliography{references}

\end{document}
"""
    return preamble + "\n".join(body_parts) + ending


def simple_markdown_to_latex_document(path: Path, title: str) -> str:
    body_parts: list[str] = []
    paragraph: list[str] = []
    bullet_items: list[str] = []
    current_item: list[str] = []

    def flush() -> None:
        nonlocal paragraph
        if paragraph:
            body_parts.append(latex_escape(" ".join(paragraph)) + "\n")
            paragraph = []

    def flush_current_item() -> None:
        nonlocal current_item
        if current_item:
            bullet_items.append(" ".join(current_item))
            current_item = []

    def flush_list() -> None:
        nonlocal bullet_items
        flush_current_item()
        if bullet_items:
            body_parts.append(r"\begin{itemize}" + "\n")
            for item in bullet_items:
                body_parts.append(r"\item " + latex_escape(item) + "\n")
            body_parts.append(r"\end{itemize}" + "\n")
            bullet_items = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            flush_list()
            flush()
            continue
        if stripped.startswith("# "):
            flush_list()
            continue
        if stripped.startswith("## "):
            flush_list()
            flush()
            body_parts.append(r"\section*{" + latex_escape(stripped[3:]) + "}" + "\n")
        elif stripped.startswith("- "):
            flush()
            flush_current_item()
            current_item = [stripped[2:].strip()]
        elif line[:1].isspace() and current_item:
            current_item.append(stripped)
        else:
            flush_list()
            paragraph.append(stripped)
    flush_list()
    flush()
    return "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[margin=1in]{geometry}",
            r"\usepackage[hidelinks]{hyperref}",
            r"\begin{document}",
            r"\section*{" + latex_escape(title) + "}",
            "",
            "\n".join(body_parts),
            r"\end{document}",
            "",
        ]
    )


def table_title(path: Path) -> str:
    stem = re.sub(r"^table_\d+_", "", path.stem)
    return stem.replace("_", " ").title()


def table_column_spec(n_columns: int) -> str:
    return "@{}" + "l" * n_columns + "@{}"


def csv_table_to_latex(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return ""
    header, body = rows[0], rows[1:]
    column_spec = table_column_spec(len(header))
    lines = [
        r"\clearpage",
        r"\section*{" + latex_escape(table_title(path)) + "}",
        r"\scriptsize",
        r"\begin{longtable}{" + column_spec + "}",
        r"\toprule",
        " & ".join(latex_escape(cell) for cell in header) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(latex_escape(cell) for cell in header) + r" \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in body:
        padded = row + [""] * (len(header) - len(row))
        lines.append(" & ".join(latex_escape(cell) for cell in padded[: len(header)]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", ""])
    return "\n".join(lines)


def architecture_supplement_table_to_latex() -> str:
    headers = ["Model family", "Input", "Architecture", "Optimizer", "Training", "Seeds"]
    rows = architecture_rows()
    lines = [
        r"\clearpage",
        r"\section*{Neural Architecture And Hyperparameters}",
        r"\scriptsize",
        r"\begin{longtable}{@{}p{0.12\linewidth}p{0.15\linewidth}p{0.31\linewidth}p{0.15\linewidth}p{0.14\linewidth}p{0.09\linewidth}@{}}",
        r"\toprule",
        " & ".join(latex_escape(cell) for cell in headers) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        " & ".join(latex_escape(cell) for cell in headers) + r" \\",
        r"\midrule",
        r"\endhead",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(cell) for cell in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{longtable}", r"\normalsize", ""])
    return "\n".join(lines)


def supplementary_tables_document() -> str:
    tables = sorted(TABLES_DIR.glob("table_*.csv"))
    body = "\n".join([architecture_supplement_table_to_latex()] + [csv_table_to_latex(table) for table in tables])
    return "\n".join(
        [
            r"\documentclass[10pt]{article}",
            r"\usepackage[margin=0.55in,landscape]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{longtable}",
            r"\usepackage[hidelinks]{hyperref}",
            r"\begin{document}",
            r"\section*{Supplementary Tables}",
            r"These tables are generated from the reproducible CSV outputs in \texttt{reports/tables}.",
            "",
            body,
            r"\end{document}",
            "",
        ]
    )


def readme_text() -> str:
    return """# Overleaf Package

Upload `das_hollin_hill_overleaf_new_project.zip` to Overleaf as a new project
or use the refreshed `das_hollin_hill_overleaf.zip`.

Primary compile files:

- `main.tex`
- `supplementary_tables.tex`

Recommended compiler:

- pdfLaTeX

Included files:

- `main.tex`: manuscript in LaTeX format
- `references.bib`: bibliography database
- `figures/`: main vector PDF figures plus PNG fallbacks/supplementary figures
- `tables/`: reproducible CSV paper tables, including chronology controls
- `supplementary_tables.tex`: editable LaTeX rendering of the CSV tables
- `repository_release_manifest.md`: checklist for public code/DOI release
- `cover_letter.tex`: editable cover letter
- `highlights_and_plain_language_summary.tex`: editable highlights and plain-language summary
- `title_page_and_declarations.tex`: editable title page/declarations text
- `source_markdown/`: original finalized Markdown source files for traceability

Before journal upload, edit author names, affiliations, corresponding author,
funding, acknowledgements, and replace `TO_BE_INSERTED_BEFORE_SUBMISSION`
with the public repository URL and archive DOI.
"""


@app.command()
def main(output_dir: Path = typer.Option(DEFAULT_OUTPUT, "--output-dir")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)
    (output_dir / "tables").mkdir(exist_ok=True)
    (output_dir / "source_markdown").mkdir(exist_ok=True)

    (output_dir / "main.tex").write_text(convert_manuscript(), encoding="utf-8")
    (output_dir / "references.bib").write_text(BIBTEX, encoding="utf-8")
    (output_dir / "supplementary_tables.tex").write_text(supplementary_tables_document(), encoding="utf-8")
    (output_dir / "README_OVERLEAF.md").write_text(readme_text(), encoding="utf-8")

    support_docs = {
        "cover_letter.tex": (ROOT / "docs" / "cover_letter_top_journal_submission.md", "Cover Letter"),
        "highlights_and_plain_language_summary.tex": (
            ROOT / "docs" / "highlights_and_plain_language_summary.md",
            "Highlights and Plain-Language Summary",
        ),
        "title_page_and_declarations.tex": (
            ROOT / "docs" / "title_page_and_declarations.md",
            "Title Page and Declarations",
        ),
    }
    for output_name, (source, title) in support_docs.items():
        (output_dir / output_name).write_text(simple_markdown_to_latex_document(source, title), encoding="utf-8")
        shutil.copy2(source, output_dir / "source_markdown" / source.name)

    shutil.copy2(MANUSCRIPT, output_dir / "source_markdown" / MANUSCRIPT.name)
    shutil.copy2(CAPTIONS, output_dir / "source_markdown" / CAPTIONS.name)
    shutil.copy2(ROOT / "docs" / "repository_release_manifest.md", output_dir / "repository_release_manifest.md")

    for figure in sorted(set(FIGURE_FILES.values()).union(SUPPLEMENTARY_FIGURE_FILES)):
        shutil.copy2(FIGURES_DIR / figure, output_dir / "figures" / figure)
    for table in sorted(TABLES_DIR.glob("table_*.csv")):
        shutil.copy2(table, output_dir / "tables" / table.name)

    print(f"Wrote Overleaf package directory: {output_dir}")


if __name__ == "__main__":
    app()
