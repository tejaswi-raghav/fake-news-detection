import argparse, json
import pandas as pd, joblib
from .common import ROOT, require


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ISOT", choices=["ISOT", "WELFake", "LIAR"])
    p.add_argument("--text", required=True)
    p.add_argument("--title", default="")
    a = p.parse_args()
    path = ROOT / "models" / f"{a.dataset}_selected.joblib"
    require(path)
    if len(a.text.split()) < 5:
        raise SystemExit(
            "Provide at least five words; very short input falls outside training cleaning rules."
        )
    model = joblib.load(path)
    X = pd.DataFrame({"title": [a.title], "body": [a.text]})
    pred = int(model.predict(X)[0])
    print(
        json.dumps(
            {
                "predicted_pattern_label": pred,
                "label_name": (
                    "fake-associated pattern" if pred else "real-associated pattern"
                ),
                "disclaimer": "This is a text-pattern classifier, not a verified fact-checking system. Predictions require independent evidence and human review.",
            }
        )
    )


if __name__ == "__main__":
    main()
