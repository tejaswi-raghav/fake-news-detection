# Data acquisition and provenance

Use `python -m src.download_data --embeddings --wordnet` from the repository root.
The default downloads all three actual source datasets. Each saved archive/file
receives SHA256 and size evidence. No synthetic fallback exists.

If a direct URL fails, download manually from the source landing page and retain
its original content (do not rename a different dataset to match):

| Source | Source URL | Required local path |
|---|---|---|
| ISOT | https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/ | `data/raw/Fake.csv`, `data/raw/True.csv` from News-_dataset.zip |
| WELFake | https://zenodo.org/records/4561253 | `data/raw/WELFake_Dataset.csv` |
| LIAR | https://www.cs.ucsb.edu/~william/data/liar_dataset.zip | `data/raw/train.tsv`, `valid.tsv`, `test.tsv` |
| GloVe Twitter 25d | https://zenodo.org/records/3237458 | `data/raw/glove.twitter.27B.25d.txt.gz` |
| WordNet | https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip | `data/raw/nltk_data/corpora/wordnet.zip` |

ISOT: title,text,subject,date fields; the source file determines the binary label.
WELFake: CSV row identifier,title,text,label. The **actual downloaded CSV polarity**
is 0=real,1=fake, corroborated against ISOT. This contradicts the Zenodo prose.
LIAR: 14 tab-separated fields; only ID, truth rating and statement enter preparation.
The other fields are excluded, especially speaker history truth counts.

Run `python -m src.preprocess --mode quick`. Output `data/processed/records.pkl`
contains genuine selected records and their partitions. It is excluded from the
ZIP. `results/tables/split_manifest.csv` retains identifiers/hashes without bodies.
Quick article sampling happens after full-source cleaning/deduplication. LIAR
excludes half-true and barely-true, retaining its official assignments.

Original text retains its own rights. Public download availability does not imply
unrestricted redistribution. The code package therefore includes neither raw news
nor GloVe archive. Stanford publishes GloVe under PDDL; the compact repack is
explicitly identified, not misrepresented as an original Stanford download.
