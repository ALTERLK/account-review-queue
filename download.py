"""Download only the synthetic Base variant from its public Kaggle page."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from core import SOURCE_SHA, sha

URL = "https://api.kaggle.com/v1/datasets/download/sgpjesus/bank-account-fraud-dataset-neurips-2022/Base.csv"


def download(dest):
    if dest.exists():
        if sha(dest) != SOURCE_SHA:
            raise ValueError("Refusing to overwrite a different file")
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as d:
        archive = Path(d) / "data.zip"
        with urlopen(URL, timeout=120) as src, archive.open("wb") as out:
            shutil.copyfileobj(src, out)
        csv = Path(d) / "Base.csv"
        with ZipFile(archive) as f:
            if f.getinfo("Base.csv").file_size != 213427735:
                raise ValueError(
                    "Unexpected file size. Check version before using a replacement dataset."
                )
            with f.open("Base.csv") as src, csv.open("wb") as out:
                shutil.copyfileobj(src, out)
        if sha(csv) != SOURCE_SHA:
            raise ValueError("Base.csv digest mismatch")
        csv.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path, nargs="?", default=Path("data/Base.csv"))
    path = p.parse_args().dest
    download(path)
    print("Verified", path)
