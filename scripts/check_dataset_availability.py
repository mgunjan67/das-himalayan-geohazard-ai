from __future__ import annotations

from pathlib import Path

from das_geohazard.config import load_yaml, project_root


def main() -> None:
    cfg = load_yaml("configs/datasets.yaml")["datasets"]
    for name, info in cfg.items():
        folder = project_root() / info["local_raw_path"]
        files = [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []
        status = "available" if files else ("manual required" if info["manual_access_required"] else "not downloaded")
        print(f"{name:32s} {status:16s} files={len(files)} path={folder}")


if __name__ == "__main__":
    main()
