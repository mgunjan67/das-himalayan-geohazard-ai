from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import typer


app = typer.Typer(add_completion=False)
ROOT = Path(__file__).resolve().parents[1]


def _project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _copy(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text))


def _write_production_source(package: Path, destination: Path) -> None:
    figure_names = {
        "figure_1_hollin_site_and_waterfalls.png": "f01.png",
        "figure_2_leakage_ladder.png": "f02.png",
        "figure_3_hollin_causal_replay.png": "f03.png",
        "figure_4_hollin_alert_pareto.png": "f04.png",
        "figure_5_brienz_event_replication.png": "f05.png",
        "figure_s1_physical_ablation_seeds.png": "fs01.png",
        "figure_s2_physical_representation_comparison.png": "fs02.png",
    }
    main_text = (package / "main.tex").read_text(encoding="utf-8")
    supplement_text = (package / "supplement.tex").read_text(encoding="utf-8")
    for original, final in figure_names.items():
        main_text = main_text.replace(f"figures/{original}", f"figures/{final}")
        supplement_text = supplement_text.replace(
            f"figures/{original}", f"figures/{final}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as handle:
        handle.writestr("NHESS_production_source/main.tex", main_text)
        handle.writestr("NHESS_production_source/supplement.tex", supplement_text)
        for name in (
            "references.bib",
            "main.bbl",
            "copernicus.cls",
            "copernicus.cfg",
            "copernicus.bst",
            "pdfscreen.sty",
            "pdfscreencop.sty",
        ):
            handle.write(package / name, f"NHESS_production_source/{name}")
        for original, final in figure_names.items():
            handle.write(
                package / "figures" / original,
                f"NHESS_production_source/figures/{final}",
            )


@app.command()
def main(
    package: Path = typer.Option(
        Path("submission/nhess_final_package_2026-07-18"), "--package"
    ),
    review_asset: Path = typer.Option(
        Path("release_candidates/NHESS_DAS_Audit_REVIEW_ASSET_2026-07-18.zip"),
        "--review-asset",
    ),
    output: Path = typer.Option(
        Path("submission/NHESS_SUBMISSION_READY_2026-07-18"), "--output"
    ),
) -> None:
    package_path = _project_path(package).resolve()
    review_asset_path = _project_path(review_asset).resolve()
    output_path = _project_path(output).resolve()
    if ROOT.resolve() not in output_path.parents:
        raise ValueError("The upload bundle must remain inside the repository.")

    upload = output_path / "UPLOAD_NOW"
    production = output_path / "KEEP_FOR_PRODUCTION"
    upload.mkdir(parents=True, exist_ok=True)
    production.mkdir(parents=True, exist_ok=True)
    stale_review_name = upload / "03_REVIEW_ASSET_Source_Results.zip"
    if stale_review_name.exists():
        stale_review_name.unlink()

    files = {
        "01_MANUSCRIPT_Mishra_Ghimire_NHESS.pdf": package_path / "main.pdf",
        "02_SUPPLEMENT_Mishra_Ghimire_NHESS.pdf": package_path / "supplement.pdf",
        "NHESS_DAS_Audit_REVIEW_ASSET_2026-07-18.zip": review_asset_path,
        "04_COVER_LETTER.txt": package_path / "cover_letter.txt",
        "05_ABSTRACT_PASTE_INTO_FORM.txt": package_path / "abstract.txt",
        "06_SHORT_SUMMARY_PASTE_INTO_FORM.txt": package_path / "short_summary.txt",
        "07_KEYWORDS_PASTE_INTO_FORM.txt": package_path / "keywords.txt",
        "08_SUBMISSION_FORM_VALUES.json": package_path / "submission_form_values.json",
        "OPTIONAL_KEY_FIGURE.png": package_path / "graphical_abstract.png",
    }
    for name, source in files.items():
        _copy(source, upload / name)

    production_zip = production / "NHESS_Production_Source_Mishra_Ghimire.zip"
    _write_production_source(package_path, production_zip)
    _copy(package_path / "PACKAGE_SHA256SUMS.txt", production / "PACKAGE_SHA256SUMS.txt")
    _copy(package_path / "SOURCE_DATA_SHA256SUMS.txt", production / "SOURCE_DATA_SHA256SUMS.txt")

    main_pdf = upload / "01_MANUSCRIPT_Mishra_Ghimire_NHESS.pdf"
    supplement_pdf = upload / "02_SUPPLEMENT_Mishra_Ghimire_NHESS.pdf"
    review_zip = upload / "NHESS_DAS_Audit_REVIEW_ASSET_2026-07-18.zip"
    main_tex = (package_path / "main.tex").read_text(encoding="utf-8")
    supplement_tex = (package_path / "supplement.tex").read_text(encoding="utf-8")
    abstract = (package_path / "abstract.txt").read_text(encoding="utf-8").strip()
    short_summary = (
        package_path / "short_summary.txt"
    ).read_text(encoding="utf-8").strip()

    checks = {
        "manuscript_pdf_under_50_mb": main_pdf.stat().st_size < 50 * 1024 * 1024,
        "supplement_pdf_under_50_mb": supplement_pdf.stat().st_size < 50 * 1024 * 1024,
        "review_asset_under_50_mb": review_zip.stat().st_size < 50 * 1024 * 1024,
        "non_supplement_uploads_under_30_mb": (
            main_pdf.stat().st_size
            + review_zip.stat().st_size
            + (upload / "OPTIONAL_KEY_FIGURE.png").stat().st_size
            < 30 * 1024 * 1024
        ),
        "short_summary_at_most_500_characters": len(short_summary) <= 500,
        "abstract_between_100_and_200_words": 100 <= _word_count(abstract) <= 200,
        "no_extra_latex_packages": "\\usepackage" not in main_tex + supplement_tex,
        "no_hidden_link_urls": "\\href{" not in main_tex + supplement_tex,
        "supplement_has_no_author_title_page": (
            "\\Author" not in supplement_tex and "\\affil" not in supplement_tex
        ),
        "main_pdf_has_eof": main_pdf.read_bytes().rstrip().endswith(b"%%EOF"),
        "supplement_pdf_has_eof": supplement_pdf.read_bytes().rstrip().endswith(b"%%EOF"),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"NHESS upload checks failed: {failed}")

    readme = """# NHESS upload instructions

Journal: Natural Hazards and Earth System Sciences (NHESS)
Manuscript type: Research article

Upload now:
1. Upload 01_MANUSCRIPT_Mishra_Ghimire_NHESS.pdf as the complete manuscript.
2. Upload 02_SUPPLEMENT_Mishra_Ghimire_NHESS.pdf as the supplement.
3. Upload NHESS_DAS_Audit_REVIEW_ASSET_2026-07-18.zip as a code/model review asset.
4. Upload or paste 04_COVER_LETTER.txt where the system requests a cover letter.
5. Paste the contents of files 05, 06, and 07 into the abstract, short-summary,
   and keyword fields.
6. Use 08_SUBMISSION_FORM_VALUES.json while completing author and declaration fields.

Optional:
- OPTIONAL_KEY_FIGURE.png is a 300 dpi candidate key figure/graphical abstract.
- Do not upload KEEP_FOR_PRODUCTION unless Copernicus requests editable source files.

Registration declarations:
- Funding: no external funding.
- Competing interests: the authors declare that they have no conflict of interest.
- The exact frozen code/results snapshot is supplied as a review asset. A Zenodo DOI
  remains recommended and requires author authorization; no remote publication was made.
"""
    (upload / "00_READ_ME_FIRST.md").write_text(readme, encoding="utf-8")
    (output_path / "NHESS_REQUIREMENTS_AUDIT.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )

    checksum_files = sorted(
        path
        for path in output_path.rglob("*")
        if path.is_file() and path.name != "FINAL_SHA256SUMS.txt"
    )
    checksum_lines = [
        f"{_sha256(path)}  {path.relative_to(output_path).as_posix()}"
        for path in checksum_files
    ]
    (output_path / "FINAL_SHA256SUMS.txt").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output_path),
                "upload_files": len(files) + 1,
                "production_source": str(production_zip),
                "checks": checks,
                "remote_mutations_performed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
