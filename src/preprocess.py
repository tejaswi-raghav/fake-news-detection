"""Deterministic cleaning, duplicate grouping and train-only feature preparation."""

import argparse, re, unicodedata
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from .common import ROOT, SEED, CONFIG, save, digest, require

LIAR_MAP = {"pants-fire": 1, "false": 1, "true": 0, "mostly-true": 0}


def canonical(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(re.findall(r"\w+", text))


def group_keys(title, body):
    t = canonical(title).split()
    b = canonical(body).split()
    return [digest(" ".join(b)), digest(" ".join(b[:40]))] + (
        [digest("title " + " ".join(t))] if len(t) >= 5 else []
    )


def prepare_frame(df, name):
    n = len(df)
    df = df.copy()
    missing = int(df.body.isna().sum())
    df["body"] = df.body.fillna("").astype(str)
    df["title"] = df.title.fillna("").astype(str)
    df = df[df.label.isin([0, 1])]
    df = df[df.body.map(lambda x: len(canonical(x).split()) >= 5)].copy()
    valid = len(df)
    df["exact"] = df.body.map(lambda x: digest(canonical(x)))
    conflict = df.groupby("exact").label.nunique()
    bad = set(conflict[conflict > 1].index)
    df = df[~df.exact.isin(bad)].copy()
    df = df.drop_duplicates("exact")
    after_exact = len(df)
    # Conservative title/prefix clusters: retain only one record from each connected component.
    parent = list(range(len(df)))
    seen = {}
    keys = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(df.itertuples()):
        kk = group_keys(row.title, row.body)
        keys.append(kk)
        for key in kk:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = [find(i) for i in range(len(df))]
    df["group"] = groups
    conflicting = df.groupby("group").label.nunique()
    bad_groups = set(conflicting[conflicting > 1].index)
    df = df[~df.group.isin(bad_groups)].drop_duplicates("group").copy()
    df["id"] = [name + ":" + str(v) for v in df.source_id]
    df["dataset"] = name
    df["label"] = df.label.astype(int)
    return df, {
        "raw_rows": n,
        "missing_body": missing,
        "valid_min5words_rows": valid,
        "conflicting_exact_groups": len(bad),
        "after_exact": after_exact,
        "after_group_dedup": len(df),
        "near_duplicate_rule": "canonical title >=5 words or first 40 body words; conservative exact-key connected components. Residual paraphrase overlap possible.",
    }


def load_raw():
    raw = ROOT / "data/raw"
    frames = {}
    for name, label in [("Fake", 1), ("True", 0)]:
        files = list(raw.rglob(name + ".csv"))
        if not files:
            raise SystemExit(
                f"Missing {name}.csv under data/raw. Run python -m src.download_data."
            )
        d = pd.read_csv(files[0])
        d = d.rename(columns={"text": "body"})
        d["label"] = label
        d["source_id"] = [name + ":" + str(i) for i in range(len(d))]
        d["official"] = ""
        frames[name] = d
    isot = pd.concat([frames["Fake"], frames["True"]], ignore_index=True)
    require(raw / "WELFake_Dataset.csv")
    wel = pd.read_csv(raw / "WELFake_Dataset.csv").rename(columns={"text": "body"})
    wel["source_id"] = wel.iloc[:, 0].astype(str)
    wel["official"] = ""
    # Zenodo prose reverses actual CSV polarity: 38,030 matching ISOT bodies show raw 1=fake,0=real with 100% agreement; see welfake_label_audit.json.
    wel["raw_label"] = wel["label"]
    wel["label"] = wel["label"]
    liar = []
    for split, file in [
        ("train", "train.tsv"),
        ("val", "valid.tsv"),
        ("test", "test.tsv"),
    ]:
        require(raw / file)
        d = pd.read_csv(raw / file, sep="\t", header=None)
        out = pd.DataFrame(
            {
                "source_id": d[0],
                "raw_label": d[1],
                "body": d[2],
                "title": "",
                "official": split,
            }
        )
        out["label"] = out.raw_label.map(LIAR_MAP)
        liar.append(out)
    return {"ISOT": isot, "WELFake": wel, "LIAR": pd.concat(liar, ignore_index=True)}


def audit_welfake_labels(frames):
    a = frames["ISOT"].copy()
    b = frames["WELFake"].copy()
    for d in (a, b):
        d["audit_body"] = d.body.fillna("").map(canonical)
        d["audit_words"] = d.audit_body.str.count(" ") + 1
        d["audit_key"] = d.audit_body.map(digest)
    a = a[a.audit_words >= 20].drop_duplicates("audit_key")
    b = b[b.audit_words >= 20].drop_duplicates("audit_key")
    z = a[["audit_key", "label"]].merge(b[["audit_key", "raw_label"]], on="audit_key")
    agreement = float((z.label == z.raw_label).mean())
    audit = {
        "matched_bodies": len(z),
        "actual_csv_mapping_agreement": agreement,
        "documented_mapping_agreement": 1 - agreement,
        "raw_label_crosstab_isot_positive_fake": pd.crosstab(
            z.label, z.raw_label
        ).to_dict(),
        "documented_zenodo_mapping": "0=fake,1=real",
        "decision": "Actual CSV 1=fake,0=real, opposite to Zenodo prose. Matched ISOT source labels establish polarity.",
    }
    save(ROOT / "results/logs/welfake_label_audit.json", audit)
    if len(z) < 100 or agreement < 0.99:
        raise SystemExit(
            "WELFake polarity corroboration failed. Inspect actual file labels and source provenance before proceeding."
        )
    return audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["quick", "full"], default="quick")
    p.add_argument(
        "--cap", type=int, default=CONFIG["quick_article_records_per_dataset"]
    )
    a = p.parse_args()
    frames = load_raw()
    audit_welfake_labels(frames)
    audit = {}
    allout = []
    for name, raw in frames.items():
        clean, report = prepare_frame(raw, name)
        if a.mode == "quick" and name != "LIAR":
            k = min(a.cap // 2, int(clean.label.value_counts().min()))
            clean = clean.groupby("label", group_keys=False).sample(
                n=k, random_state=SEED
            )
        if name == "LIAR":
            clean["split"] = clean.official
        else:
            train_fraction, val_fraction, test_fraction = CONFIG["article_split"]
            tr, tmp = train_test_split(
                clean,
                test_size=val_fraction + test_fraction,
                stratify=clean.label,
                random_state=SEED,
            )
            va, te = train_test_split(
                tmp,
                test_size=test_fraction / (val_fraction + test_fraction),
                stratify=tmp.label,
                random_state=SEED,
            )
            clean["split"] = ""
            clean.loc[tr.index, "split"] = "train"
            clean.loc[va.index, "split"] = "val"
            clean.loc[te.index, "split"] = "test"
        report["selected_rows"] = len(clean)
        report["splits"] = (
            clean.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
        )
        audit[name] = report
        allout.append(clean)
    out = pd.concat(allout, ignore_index=True)
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    out.to_pickle(ROOT / "data/processed/records.pkl")
    out[["id", "dataset", "split", "label", "exact", "group"]].to_csv(
        ROOT / "results/tables/split_manifest.csv", index=False
    )
    audit["scope"] = {
        "mode": a.mode,
        "cap": a.cap,
        "seed": SEED,
        "positive_class": "1=fake pattern",
        "liar_mapping": LIAR_MAP,
        "liar_excluded": ["barely-true", "half-true"],
        "WELFake_mapping": "Actual raw CSV 1=fake,0=real. Zenodo prose is inverted; 38,030 exact matched ISOT bodies corroborate CSV polarity, 100% agreement.",
    }
    save(ROOT / "results/logs/preprocessing.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
