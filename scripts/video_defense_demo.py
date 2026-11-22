"""Fast, self-contained live experiment proofs for Part 3 (Defense Questions) of the video.

Demonstrates live on screen (~5 seconds total):
1. A1: Line-removal ablation on clean_output() + Turkish 'İ'/'I' lowercasing bug
2. E2: HuggingFace Qwen2.5-7B-Instruct tokenizer split of 'kitaplarımızdan'
3. G2: Classical TF-IDF (10 labeled examples) vs 0-shot Qwen2.5-7B accuracy
"""

from pathlib import Path
import json
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import CATEGORIES, SEED, safe_json_load, turkish_lower


def demo_a1_line_removal() -> None:
    print("=" * 75)
    print("DEFENSE DEMO A1: Removing Markdown-Fence Line & Turkish Lowercasing")
    print("=" * 75)
    preds = pd.read_csv(ROOT / "results" / "main_predictions.csv")
    po0 = preds[(preds["setting"] == "prompt-only") & (preds["temperature"] == 0.0)]

    with_line = po0["clean_json_ok"].mean() * 100
    without_line_ok = [
        safe_json_load(re.sub(r",\s*([}\]])", r"\1", str(r).strip()))[0] is not None
        for r in po0["raw_output"]
    ]
    without_line = (sum(without_line_ok) / len(without_line_ok)) * 100

    print(f"Prompt-Only (T=0.0, n={len(po0)}) parse rate WITH fence-strip line   : {with_line:.1f}%")
    print(f"Prompt-Only (T=0.0, n={len(po0)}) parse rate WITHOUT fence-strip line: {without_line:.1f}%")
    print("Sample raw output:", repr(po0.iloc[0]["raw_output"][:70]))
    print()
    print("Turkish lowercasing check:")
    print(f"  Python 'İSTANBUL'.lower() == 'istanbul' -> {'İSTANBUL'.lower() == 'istanbul'} ({'İSTANBUL'.lower()!r})")
    print(f"  turkish_lower('İSTANBUL') == 'istanbul' -> {turkish_lower('İSTANBUL') == 'istanbul'} ({turkish_lower('İSTANBUL')!r})")
    print(f"  Python 'IŞIK'.lower() -> {'IŞIK'.lower()!r} vs turkish_lower('IŞIK') -> {turkish_lower('IŞIK')!r}")


def demo_e2_tokenizer() -> None:
    print("\n" + "=" * 75)
    print("DEFENSE DEMO E2: HuggingFace Qwen2.5-7B-Instruct Tokenizer")
    print("=" * 75)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    word = "kitaplarımızdan"
    ids = tok.encode(word, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    print(f"Word       : {word}")
    print(f"Token count: {len(ids)}")
    print(f"Token IDs  : {ids}")
    print(f"Subwords   : {pieces}")


def demo_g2_low_data_classical_vs_llm() -> None:
    print("\n" + "=" * 75)
    print("DEFENSE DEMO G2: 10 Labeled Examples (TF-IDF+LR) vs 0-Shot Qwen2.5-7B")
    print("=" * 75)
    train_df = pd.read_csv(ROOT / "data" / "tr_news_train_500.csv")
    test_df = pd.read_csv(ROOT / "data" / "tr_news_test_120_gold.csv")
    summary = pd.read_csv(ROOT / "results" / "summary_metrics.csv")

    small_train = pd.concat([train_df[train_df["category"] == c].head(2) for c in CATEGORIES])
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_tr = vec.fit_transform(small_train["text"].apply(turkish_lower))
    X_te = vec.transform(test_df["text"].apply(turkish_lower))
    clf = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr, small_train["category"])
    acc_10 = accuracy_score(test_df["category"], clf.predict(X_te)) * 100

    sc0 = summary[(summary["setting"] == "schema-constrained") & (summary["temperature"] == 0.0)].iloc[0]
    print(f"TF-IDF + LogisticRegression (10 labels: 2/class) Accuracy: {acc_10:.1f}% (no entity extraction)")
    print(f"Qwen2.5-7B Schema-Constrained (0 train labels)   Accuracy: {sc0['cls_accuracy']*100:.1f}% (+ {sc0['entity_partial_f1']*100:.1f}% Entity Partial F1)")


if __name__ == "__main__":
    demo_a1_line_removal()
    demo_e2_tokenizer()
    demo_g2_low_data_classical_vs_llm()
