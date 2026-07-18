from __future__ import annotations

import html
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import typer

app = typer.Typer(add_completion=False)

REFERENCES = [
    ("ouellet2024", "10.1038/s41467-024-50604-6"),
    ("kang2024", "10.1029/2024GL110672"),
    ("rossi2022", "10.1016/j.enggeo.2022.106729"),
    ("jousset2018", "10.1038/s41467-018-04860-y"),
    ("ajofranklin2019", "10.1038/s41598-018-36675-8"),
    ("lindsey2017", "10.1002/2017GL075722"),
    ("dou2017", "10.1038/s41598-017-11986-4"),
    ("lindsey2019science", "10.1126/science.aay5881"),
    ("williams2019", "10.1038/s41467-019-13262-7"),
    ("sladen2019", "10.1038/s41467-019-13793-z"),
    ("walter2020", "10.1038/s41467-020-15824-6"),
    ("daley2013", "10.1190/tle32060699.1"),
    ("mateeva2014", "10.1111/1365-2478.12116"),
    ("dean2017", "10.1111/1365-2478.12419"),
    ("fichtner2022", "10.1093/gji/ggac237"),
    ("wang2017", "10.3390/app7070699"),
    ("schenato2017", "10.3390/app7090896"),
    ("intrieri2012", "10.1016/j.enggeo.2012.07.017"),
    ("piciullo2018", "10.1016/j.earscirev.2018.02.013"),
    ("staehli2015", "10.5194/nhess-15-905-2015"),
    ("segoni2018", "10.1007/s10346-018-0966-4"),
    ("caine1980", "10.2307/520449"),
    ("guzzetti2008", "10.1007/s10346-007-0112-1"),
    ("baum2010", "10.1007/s10346-009-0177-0"),
    ("aleotti2004", "10.1016/j.enggeo.2004.01.007"),
    ("crosta2003", "10.5194/nhess-3-81-2003"),
    ("carla2017", "10.1007/s10346-016-0731-5"),
    ("rose2007", "10.1016/j.ijrmms.2006.07.014"),
    ("intrieri2019", "10.1016/j.earscirev.2019.03.019"),
    ("dick2015", "10.1139/cgj-2014-0028"),
    ("carla2019", "10.1038/s41598-019-50792-y"),
    ("calvello2016", "10.5194/nhess-16-103-2016"),
    ("piciullo2017", "10.1007/s10346-016-0750-2"),
    ("piciullo2020", "10.1007/s10346-020-01486-4"),
    ("hurlbert1984", "10.2307/1942661"),
    ("roberts2017", "10.1111/ecog.02881"),
    ("bergmeir2018", "10.1016/j.csda.2017.11.003"),
    ("varma2006", "10.1186/1471-2105-7-91"),
    ("kaufman2012", "10.1145/2382577.2382579"),
    ("kapoor2023", "10.1016/j.patter.2023.100804"),
    ("vabalas2019", "10.1371/journal.pone.0224365"),
    ("cerqueira2020", "10.1007/s10994-020-05910-7"),
    ("tashman2000", "10.1016/S0169-2070(00)00065-0"),
    ("lazic2010", "10.1186/1471-2202-11-5"),
    ("saito2015", "10.1371/journal.pone.0118432"),
    ("molchan1990", "10.1016/0031-9201(90)90097-H"),
    ("fawcett2006", "10.1016/j.patrec.2005.10.010"),
    ("davis2006", "10.1145/1143844.1143874"),
    ("gneiting2007", "10.1198/016214506000001437"),
    ("hand2001", "10.1023/A:1010920819831"),
    ("turnbull1976", "10.1111/j.2517-6161.1976.tb01597.x"),
    ("finkelstein1986", "10.2307/2530698"),
    ("field2007", "10.1111/j.1467-9868.2007.00593.x"),
    ("cameron2008", "10.1162/rest.90.3.414"),
    ("hernan2016", "10.1093/aje/kwv254"),
    ("bao2012", "10.3390/s120708601"),
    ("masoudi2016", "10.1063/1.4939482"),
    ("lindsey2021", "10.1146/annurev-earth-072420-065213"),
    ("zhan2020", "10.1785/0220190112"),
    ("harris2020", "10.1038/s41586-020-2649-2"),
    ("virtanen2020", "10.1038/s41592-019-0686-2"),
]

CUSTOM_ENTRIES = r"""
@misc{ouellet2024data,
  author = {Ouellet, Susanne M. and Dettmer, Jan and Lato, Matthew J. and Cole, Steve and Hutchinson, D. Jean and Karrenbach, Martin and Dashwood, Ben and Chambers, Jonathan E. and Crickmore, Roger},
  title = {Dataset for Previously hidden landslide processes revealed using distributed acoustic sensing with nanostrain-rate sensitivity},
  year = {2024},
  howpublished = {Zenodo dataset},
  doi = {10.5281/zenodo.8356348}
}

@misc{kang2024data,
  author = {Kang, Jiahui and Walter, Fabian and Paitz, Patrick and Aichele, Johannes and Edme, Pascal and Meier, Lorenz and Fichtner, Andreas},
  title = {Distributed Acoustic Sensing Brienz},
  year = {2024},
  howpublished = {EnviDat dataset},
  doi = {10.16904/envidat.541}
}

@article{brier1950,
  author = {Brier, Glenn W.},
  title = {Verification of forecasts expressed in terms of probability},
  journal = {Monthly Weather Review},
  year = {1950},
  volume = {78},
  pages = {1--3},
  doi = {10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2}
}

@inproceedings{tatbul2018,
  author = {Tatbul, Nesime and Lee, Tae Jun and Zdonik, Stan and Alam, Mejbah and Gottschlich, Justin},
  title = {Precision and Recall for Time Series},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2018},
  volume = {31},
  pages = {1920--1930}
}

@article{pedregosa2011,
  author = {Pedregosa, Fabian and Varoquaux, Gael and Gramfort, Alexandre and Michel, Vincent and Thirion, Bertrand and Grisel, Olivier and Blondel, Mathieu and Prettenhofer, Peter and Weiss, Ron and Dubourg, Vincent and Vanderplas, Jake and Passos, Alexandre and Cournapeau, David and Brucher, Matthieu and Perrot, Matthieu and Duchesnay, Edouard},
  title = {Scikit-learn: Machine Learning in Python},
  journal = {Journal of Machine Learning Research},
  year = {2011},
  volume = {12},
  pages = {2825--2830}
}

@inproceedings{paszke2019,
  author = {Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam and Bradbury, James and Chanan, Gregory and Killeen, Trevor and Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and Desmaison, Alban and Kopf, Andreas and Yang, Edward and DeVito, Zachary and Raison, Martin and Tejani, Alykhan and Chilamkurthy, Sasank and Steiner, Benoit and Fang, Lu and Bai, Junjie and Chintala, Soumith},
  title = {PyTorch: An Imperative Style, High-Performance Deep Learning Library},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2019},
  volume = {32},
  pages = {8024--8035}
}

@article{hoyer2017,
  author = {Hoyer, Stephan and Hamman, Joe},
  title = {xarray: N-D labeled arrays and datasets in Python},
  journal = {Journal of Open Research Software},
  year = {2017},
  volume = {5},
  pages = {10},
  doi = {10.5334/jors.148}
}
"""


def _ascii(value: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", value))
    for character in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(character, "-")
    text = text.replace("\u00a0", " ")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def _fetch(item: tuple[str, str]) -> tuple[str, str, dict[str, object]]:
    key, doi = item
    url = f"https://api.crossref.org/works/{quote(doi, safe='')}"
    request = Request(url, headers={"User-Agent": "das-chronology-audit/1.0"})
    for attempt in range(6):
        try:
            with urlopen(request, timeout=45) as response:
                message = json.load(response)["message"]
            break
        except HTTPError as exc:
            if exc.code != 429 or attempt == 5:
                raise
            time.sleep(2 ** attempt)
    title = _ascii((message.get("title") or [""])[0])
    journal = _ascii((message.get("container-title") or [""])[0])
    author_parts = []
    for author in message.get("author", []):
        family = _ascii(author.get("family", ""))
        given = _ascii(author.get("given", ""))
        if family:
            author_parts.append(f"{family}, {given}" if given else family)
    date_parts = message.get("published", {}).get("date-parts") or [[None]]
    fields = {
        "author": " and ".join(author_parts),
        "title": title,
        "journal": journal,
        "year": date_parts[0][0],
        "volume": message.get("volume", ""),
        "number": message.get("issue", ""),
        "pages": message.get("page", message.get("article-number", "")),
        "doi": doi,
    }
    lines = [f"@article{{{key},"]
    for name, value in fields.items():
        if value not in (None, ""):
            lines.append(f"  {name} = {{{value}}},")
    lines[-1] = lines[-1].rstrip(",")
    lines.append("}")
    provenance = {"key": key, "doi": doi, "crossref_title": title, "year": fields["year"]}
    return key, "\n".join(lines), provenance


@app.command()
def main(
    output: Path = typer.Option(Path("docs/engineering_geology_references.bib"), "--output"),
    provenance_output: Path = typer.Option(
        Path("docs/engineering_geology_reference_provenance.json"), "--provenance-output"
    ),
) -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        fetched = list(executor.map(_fetch, REFERENCES))
    by_key = {key: (entry, provenance) for key, entry, provenance in fetched}
    entries = [by_key[key][0] for key, _ in REFERENCES]
    entries.append(CUSTOM_ENTRIES.strip())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    provenance = {
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "source": "Crossref works API plus seven manually verified software/data entries",
        "doi_entries": [by_key[key][1] for key, _ in REFERENCES],
        "custom_entry_count": 7,
        "total_entries": len(REFERENCES) + 7,
    }
    provenance_output.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "entries": provenance["total_entries"]}, indent=2))


if __name__ == "__main__":
    app()
