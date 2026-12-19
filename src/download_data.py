"""Fetch public source archives, retain provenance; no raw data redistribution."""

import argparse, hashlib, urllib.request, zipfile
from .common import ROOT, save

SOURCES = {
    "ISOT": (
        "https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/03/News-_dataset.zip",
        "News_dataset.zip",
    ),
    "WELFake": (
        "https://zenodo.org/records/4561253/files/WELFake_Dataset.csv?download=1",
        "WELFake_Dataset.csv",
    ),
    "LIAR": (
        "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip",
        "liar_dataset.zip",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--embeddings", action="store_true")
    p.add_argument("--wordnet", action="store_true")
    p.add_argument("--dataset", choices=list(SOURCES) + ["all"], default="all")
    a = p.parse_args()
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {}
    sources = dict(SOURCES)
    if a.embeddings:
        sources["GloVe"] = (
            "https://zenodo.org/records/3237458/files/glove.twitter.27B.25d.txt.gz?download=1",
            "glove.twitter.27B.25d.txt.gz",
        )
    if a.wordnet:
        sources["WordNet"] = (
            "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip",
            "nltk_data/corpora/wordnet.zip",
        )
    for name, (url, file) in sources.items():
        if name in SOURCES and a.dataset not in ("all", name):
            continue
        dest = raw / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            try:
                urllib.request.urlretrieve(url, dest)
            except Exception as e:
                dest.unlink(missing_ok=True)
                raise SystemExit(
                    f"Download failed: {e}. Download {url} manually to {dest}."
                )
        manifest[name] = {
            "url": url,
            "file": file,
            "bytes": dest.stat().st_size,
            "sha256": hashlib.file_digest(dest.open("rb"), "sha256").hexdigest(),
        }
        if dest.suffix == ".zip" and name != "WordNet":
            with zipfile.ZipFile(dest) as z:
                for item in z.infolist():
                    target = (raw / item.filename).resolve()
                    if not target.is_relative_to(raw.resolve()):
                        raise ValueError("Unsafe archive path")
                z.extractall(raw)
    save(ROOT / "results/logs/download_manifest.json", manifest)
    print(manifest)


if __name__ == "__main__":
    main()
