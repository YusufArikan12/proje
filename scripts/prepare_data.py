"""Prepare balanced Turkish news datasets from batubayk/TR-News.

Splits:
- train: 500 articles (100/class) from HF train split -> TF-IDF + LR baseline
- dev: 15 articles (3/class) from HF validation split -> prompt tuning & few-shot examples
- test: 120 articles (24/class) from HF test split -> main evaluation set
"""

from pathlib import Path
import re
import pandas as pd
from datasets import load_dataset

TOPIC_MAP = {
    "Ekonomi": "ekonomi",
    "ekonomi": "ekonomi",
    "Spor": "spor",
    "spor": "spor",
    "Sağlık": "saglik",
    "Teknoloji": "teknoloji",
    "bilim_ve_teknoloji": "teknoloji",
    "Sanat": "kultur_sanat",
    "Kültür-Sanat": "kultur_sanat",
}

CATEGORIES = ["ekonomi", "spor", "saglik", "teknoloji", "kultur_sanat"]


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def build_article_text(row: dict) -> str:
    title = clean_whitespace(row.get("title", ""))
    abstract = clean_whitespace(row.get("abstract", ""))
    content = clean_whitespace(row.get("content", ""))
    if abstract and len(abstract) >= 60:
        combined = f"{title}. {abstract}" if title else abstract
    else:
        combined = f"{title}. {content[:350]}" if title else content[:350]
    return clean_whitespace(combined)


def filter_and_sample(ds, per_class: int, seed: int, min_len: int = 120, max_len: int = 550) -> pd.DataFrame:
    rows = []
    for item in ds:
        cat = TOPIC_MAP.get(item.get("topic"))
        if not cat:
            continue
        txt = build_article_text(item)
        if min_len <= len(txt) <= max_len:
            rows.append({
                "text": txt,
                "category": cat,
                "source": item.get("source") or "",
                "date": item.get("date") or "",
            })
    df = pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
    sampled = []
    for cat in CATEGORIES:
        sub = df[df["category"] == cat]
        sampled.append(sub.sample(n=per_class, random_state=seed))
    out = pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.insert(0, "id", range(1, len(out) + 1))
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ds_train = load_dataset("batubayk/TR-News", split="train")
    ds_val = load_dataset("batubayk/TR-News", split="validation")
    ds_test = load_dataset("batubayk/TR-News", split="test")

    train_df = filter_and_sample(ds_train, per_class=100, seed=42)
    dev_df = filter_and_sample(ds_val, per_class=3, seed=42)
    test_df = filter_and_sample(ds_test, per_class=24, seed=42)

    train_df.to_csv(data_dir / "tr_news_train_500.csv", index=False, encoding="utf-8-sig")
    dev_df.to_csv(data_dir / "tr_news_dev_15.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(data_dir / "tr_news_test_120.csv", index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"  train: {len(train_df)} rows -> {train_df['category'].value_counts().to_dict()}")
    print(f"  dev:   {len(dev_df)} rows -> {dev_df['category'].value_counts().to_dict()}")
    print(f"  test:  {len(test_df)} rows -> {test_df['category'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
