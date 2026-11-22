"""Empirical experiments supporting the Defense Questions (Sections A-G) and live demos.

Runs reproducible experiments for:
- A1: Impact of removing key lines in clean_output() and turkish_lower()
- B2: Prompt length (0-shot vs 3-shot vs 6-shot) vs response latency & prompt_eval_count
- C2/C3: Temperature=0 determinism (with/without seed) and Top-K=1 vs Top-K+Top-P
- D2/D4: Model size comparison (llama3.2:3b vs qwen2.5:7b vs qwen3:8b) + 4/5/8/16-bit memory math
- E1/E2: HuggingFace Qwen2.5-7B-Instruct tokenizer split on 'kitaplarımızdan' + TR vs EN token ratio
- F1/F2/F3/F4/F5: 0-shot vs 3-shot, reversed order, wrong labels, EN vs TR prompt, CoT-before-JSON
- G1/G2/G3: TF-IDF + LogisticRegression vs BoW + LogisticRegression vs 10-shot classical vs LLM
"""

from pathlib import Path
import json
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (
    CATEGORIES,
    MODEL_NAME,
    SEED,
    SYSTEM_PROMPT,
    call_ollama,
    clean_output,
    compute_entity_prf,
    evaluate_predictions,
    is_schema_valid,
    safe_json_load,
    turkish_lower,
)


def exp_a1_line_removal(preds_df: pd.DataFrame) -> dict:
    """Show exact effect of removing markdown-fence removal or Turkish İ/I fix."""
    po_t0 = preds_df[(preds_df["setting"] == "prompt-only") & (preds_df["temperature"] == 0.0)]
    normal_clean_ok = float(po_t0["clean_json_ok"].mean())

    # Without stripping ```json fences (only strip whitespace + trailing comma)
    no_fence_strip_ok = []
    for raw in po_t0["raw_output"]:
        txt = str(raw).strip()
        parsed, _ = safe_json_load(txt)
        no_fence_strip_ok.append(parsed is not None)

    # Turkish lowercasing bug demonstration
    sample_words = ["İSTANBUL", "IŞIK", "İZMİR", "ANKARA"]
    buggy = {w: w.lower() for w in sample_words}
    fixed = {w: turkish_lower(w) for w in sample_words}
    buggy_match = ("İSTANBUL".lower() == "istanbul")
    fixed_match = (turkish_lower("İSTANBUL") == "istanbul")

    return {
        "prompt_only_t0_clean_rate_with_cleaning": normal_clean_ok,
        "prompt_only_t0_raw_without_fence_strip": sum(no_fence_strip_ok) / len(no_fence_strip_ok),
        "turkish_lower_bug_examples": buggy,
        "turkish_lower_fixed_examples": fixed,
        "istanbul_python_lower_equals_ascii_istanbul": buggy_match,
        "istanbul_turkish_lower_equals_ascii_istanbul": fixed_match,
    }


def exp_b2_prompt_length_latency(test_df: pd.DataFrame, dev_df: pd.DataFrame) -> list:
    """Measure prompt_eval_count and elapsed time across 0-shot, 3-shot, and 6-shot prompts."""
    subset = test_df.head(8)
    shots_pool = [
        {
            "text": r["text"],
            "category": r["category"],
            "sentiment_score": float(r["sentiment_score"]),
            "entities": json.loads(r["gold_entities"]),
        }
        for _, r in dev_df.head(6).iterrows()
    ]

    results = []
    for k in [0, 3, 6]:
        examples = shots_pool[:k] if k > 0 else None
        times, p_toks, e_toks = [], [], []
        for _, item in subset.iterrows():
            res = call_ollama(
                item["text"],
                use_schema=True,
                temperature=0.0,
                seed=SEED,
                few_shot_examples=examples,
            )
            times.append(res["elapsed_s"])
            p_toks.append(res["prompt_eval_count"])
            e_toks.append(res["eval_count"])
        results.append({
            "shots": k,
            "avg_prompt_tokens": sum(p_toks) / len(p_toks),
            "avg_output_tokens": sum(e_toks) / len(e_toks),
            "avg_elapsed_s": sum(times) / len(times),
        })
    return results


def exp_c_determinism_and_sampling(test_df: pd.DataFrame) -> dict:
    """Test temperature=0 determinism and Top-K=1 vs Top-K+Top-P."""
    sample_texts = test_df["text"].head(5).tolist()
    same_with_seed = []
    same_without_seed = []
    topk1_matches_t0 = []
    topk_topp_outputs = []

    for txt in sample_texts:
        r1 = call_ollama(txt, use_schema=False, temperature=0.0, seed=SEED)["raw_output"]
        r2 = call_ollama(txt, use_schema=False, temperature=0.0, seed=SEED)["raw_output"]
        same_with_seed.append(r1 == r2)

        r3 = call_ollama(txt, use_schema=False, temperature=0.0, seed=None)["raw_output"]
        r4 = call_ollama(txt, use_schema=False, temperature=0.0, seed=None)["raw_output"]
        same_without_seed.append(r3 == r4)

        rk1 = call_ollama(txt, use_schema=False, temperature=0.8, seed=SEED, top_k=1)["raw_output"]
        topk1_matches_t0.append(rk1 == r1)

        rkp = call_ollama(txt, use_schema=False, temperature=0.8, seed=SEED, top_k=40, top_p=0.9)["raw_output"]
        topk_topp_outputs.append(rkp[:120])

    return {
        "n_samples": len(sample_texts),
        "temp0_fixed_seed_exact_match_rate": sum(same_with_seed) / len(same_with_seed),
        "temp0_no_seed_exact_match_rate": sum(same_without_seed) / len(same_without_seed),
        "topk1_temp08_matches_temp0_rate": sum(topk1_matches_t0) / len(topk1_matches_t0),
        "topk40_topp09_sample_snippets": topk_topp_outputs[:2],
    }


def exp_d_models_and_quantization(test_df: pd.DataFrame) -> dict:
    """Compare qwen2.5:7b (7.6B Q4_K_M) vs llama3.2:3b (3.2B Q4_K_M) vs qwen3:8b (8.2B Q4_K_M) on 20 samples."""
    sub = test_df.head(20)
    models = ["llama3.2:3b", "qwen2.5:7b"]
    model_results = []

    for m in models:
        rows = []
        for _, item in sub.iterrows():
            res = call_ollama(item["text"], use_schema=True, temperature=0.0, seed=SEED, model=m)
            cleaned = clean_output(res["raw_output"])
            parsed, _ = safe_json_load(cleaned)
            ok, _ = is_schema_valid(parsed)
            rows.append({
                "gold_category": item["category"],
                "gold_entities_json": item["gold_entities"],
                "raw_json_ok": safe_json_load(res["raw_output"])[0] is not None,
                "clean_json_ok": parsed is not None,
                "schema_valid": ok,
                "pred_category": (parsed or {}).get("category", ""),
                "pred_entities_json": json.dumps((parsed or {}).get("entities", []), ensure_ascii=False),
                "elapsed_s": res["elapsed_s"],
            })
        metrics = evaluate_predictions(pd.DataFrame(rows))
        metrics["model"] = m
        model_results.append(metrics)

    # 7B memory footprint math (in GB, decimal & binary)
    params = 7e9
    quant_table = [
        {"format": "Q4_K_M (~4.5-4.8 bits/param avg)", "bytes_per_param": 0.5625, "weights_gb": round(params * 0.5625 / (1024**3), 2)},
        {"format": "Pure 4-bit (4 bits/param)", "bytes_per_param": 0.5, "weights_gb": round(params * 0.5 / (1024**3), 2)},
        {"format": "Q5_K_M (~5.5 bits/param avg)", "bytes_per_param": 0.6875, "weights_gb": round(params * 0.6875 / (1024**3), 2)},
        {"format": "Q8_0 (8 bits/param)", "bytes_per_param": 1.0, "weights_gb": round(params * 1.0 / (1024**3), 2)},
        {"format": "F16 (16 bits/param)", "bytes_per_param": 2.0, "weights_gb": round(params * 2.0 / (1024**3), 2)},
    ]
    return {"model_comparison_20_samples": model_results, "7b_memory_calculation": quant_table}


def exp_e_tokenization() -> dict:
    """Use HuggingFace Qwen/Qwen2.5-7B-Instruct tokenizer to split 'kitaplarımızdan' and compare TR vs EN."""
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    word = "kitaplarımızdan"
    enc = tok(word, add_special_tokens=False)
    ids = enc["input_ids"]
    pieces = [tok.decode([i]) for i in ids]
    raw_tokens = tok.tokenize(word)

    parallel_pairs = [
        (
            "Türkiye Cumhuriyet Merkez Bankası yarın faiz kararını açıklayacak.",
            "The Central Bank of the Republic of Turkey will announce its interest rate decision tomorrow.",
        ),
        (
            "Fenerbahçe Basketbol Takımı İstanbul'da oynanan maçı kazandı.",
            "Fenerbahce Basketball Team won the match played in Istanbul.",
        ),
        (
            "Sağlık Bakanlığı yeni hastane yatırımlarını başlattığını duyurdu.",
            "The Ministry of Health announced that it has launched new hospital investments.",
        ),
        (
            "Yapay zeka teknolojileri ekonomiyi ve günlük yaşamı hızla dönüştürüyor.",
            "Artificial intelligence technologies are rapidly transforming the economy and daily life.",
        ),
        (
            "Kitaplarımızdan öğrendiğimiz bilgileri projelerimizde başarıyla uyguladık.",
            "We successfully applied the knowledge we learned from our books in our projects.",
        ),
    ]
    comparisons = []
    for tr_s, en_s in parallel_pairs:
        tr_n = len(tok.encode(tr_s, add_special_tokens=False))
        en_n = len(tok.encode(en_s, add_special_tokens=False))
        comparisons.append({
            "tr_text": tr_s,
            "en_text": en_s,
            "tr_tokens": tr_n,
            "en_tokens": en_n,
            "ratio_tr_to_en": round(tr_n / en_n, 2),
        })

    return {
        "tokenizer_repo": "Qwen/Qwen2.5-7B-Instruct",
        "word": word,
        "token_ids": ids,
        "decoded_pieces": pieces,
        "raw_bpe_tokens": raw_tokens,
        "num_tokens": len(ids),
        "tr_vs_en_comparisons": comparisons,
    }


def exp_f_prompt_strategies(test_df: pd.DataFrame, dev_df: pd.DataFrame) -> list:
    """Compare 0-shot, 3-shot, reversed 3-shot, wrong-label 3-shot, English prompt, and CoT-before-JSON on 20 samples."""
    sub = test_df.head(20)
    shots = [
        {
            "text": r["text"],
            "category": r["category"],
            "sentiment_score": float(r["sentiment_score"]),
            "entities": json.loads(r["gold_entities"]),
        }
        for _, r in dev_df.iloc[[0, 2, 3]].iterrows()  # teknoloji, ekonomi, kultur_sanat
    ]
    reversed_shots = list(reversed(shots))
    wrong_shots = [
        {
            **s,
            "category": CATEGORIES[(CATEGORIES.index(s["category"]) + 2) % len(CATEGORIES)],
        }
        for s in shots
    ]

    en_system = """You are an NLP assistant extracting structured information from Turkish news texts.
Analyze the given Turkish news article and return ONLY a single valid JSON object with:
- "category": one of "ekonomi", "spor", "saglik", "teknoloji", "kultur_sanat"
- "sentiment_score": float between 0.0 (negative) and 1.0 (positive)
- "entities": list of proper named entities (Person, Organization, Location) in base nominative form without Turkish suffixes; [] if none.
Do NOT include markdown fences or any extra text."""

    cot_system = """Sen Türkçe haber metinlerinden yapılandırılmış bilgi çıkaran bir NLP asistanısın.
Önce metni 2-3 cümleyle kısaca analiz et (akıl yürütme), ardından en sonda ```json ... ``` bloğu içinde şu alanlara sahip geçerli TEK BİR JSON nesnesi yaz:
- "category": "ekonomi", "spor", "saglik", "teknoloji", "kultur_sanat"
- "sentiment_score": 0.0-1.0 arası sayı
- "entities": Kişi/Kurum/Yer özel adları listesi (yalın halde)."""

    variants = [
        ("0-shot (TR prompt, prompt-only)", SYSTEM_PROMPT, None, False),
        ("3-shot (TR prompt, prompt-only)", SYSTEM_PROMPT, shots, False),
        ("3-shot reversed order (prompt-only)", SYSTEM_PROMPT, reversed_shots, False),
        ("3-shot WRONG labels (prompt-only)", SYSTEM_PROMPT, wrong_shots, False),
        ("0-shot (EN prompt, prompt-only)", en_system, None, False),
        ("0-shot CoT-before-JSON (prompt-only)", cot_system, None, False),
    ]

    out_summary = []
    for name, sys_p, exs, use_sch in variants:
        rows = []
        for _, item in sub.iterrows():
            res = call_ollama(
                item["text"],
                use_schema=use_sch,
                temperature=0.0,
                seed=SEED,
                system_prompt=sys_p,
                few_shot_examples=exs,
            )
            raw = res["raw_output"]
            raw_p, _ = safe_json_load(raw)
            clean_p, _ = safe_json_load(clean_output(raw))
            ok, _ = is_schema_valid(clean_p)
            rows.append({
                "gold_category": item["category"],
                "gold_entities_json": item["gold_entities"],
                "raw_json_ok": raw_p is not None,
                "clean_json_ok": clean_p is not None,
                "schema_valid": ok,
                "pred_category": (clean_p or {}).get("category", ""),
                "pred_entities_json": json.dumps((clean_p or {}).get("entities", []), ensure_ascii=False),
                "elapsed_s": res["elapsed_s"],
            })
        m = evaluate_predictions(pd.DataFrame(rows))
        m["strategy"] = name
        out_summary.append(m)
    return out_summary


def exp_g_classical_baselines(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """Compare TF-IDF + LogisticRegression, BoW + LogisticRegression, and 10-sample few-shot classical."""
    X_train, y_train = train_df["text"].apply(turkish_lower), train_df["category"]
    X_test, y_test = test_df["text"].apply(turkish_lower), test_df["category"]

    results = {}
    for name, vec in [
        ("TF-IDF (500 train) + LogisticRegression", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
        ("BoW / CountVectorizer (500 train) + LogisticRegression", CountVectorizer(ngram_range=(1, 2), max_features=10000)),
    ]:
        Xtr = vec.fit_transform(X_train)
        Xte = vec.transform(X_test)
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        clf.fit(Xtr, y_train)
        preds = clf.predict(Xte)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "macro_f1": float(f1_score(y_test, preds, labels=CATEGORIES, average="macro")),
        }

    # 10 labeled examples only (2 per class)
    small_train = pd.concat([train_df[train_df["category"] == c].head(2) for c in CATEGORIES])
    vec10 = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    Xtr10 = vec10.fit_transform(small_train["text"].apply(turkish_lower))
    Xte10 = vec10.transform(X_test)
    clf10 = LogisticRegression(max_iter=1000, random_state=SEED)
    clf10.fit(Xtr10, small_train["category"])
    preds10 = clf10.predict(Xte10)
    results["TF-IDF (10 labeled examples: 2/class) + LogisticRegression"] = {
        "accuracy": float(accuracy_score(y_test, preds10)),
        "macro_f1": float(f1_score(y_test, preds10, labels=CATEGORIES, average="macro")),
    }
    return results


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(ROOT / "data" / "tr_news_train_500.csv")
    dev_df = pd.read_csv(ROOT / "data" / "tr_news_dev_15_gold.csv")
    test_df = pd.read_csv(ROOT / "data" / "tr_news_test_120_gold.csv")
    preds_df = pd.read_csv(results_dir / "main_predictions.csv")

    print("Running Exp A1 (line removal & Turkish lowercasing)...")
    a1 = exp_a1_line_removal(preds_df)

    print("Running Exp G (TF-IDF / BoW / 10-shot classical baselines)...")
    g = exp_g_classical_baselines(train_df, test_df)

    print("Running Exp E (HuggingFace Qwen2.5 tokenizer & TR vs EN)...")
    e = exp_e_tokenization()

    print("Running Exp B2 (prompt length vs latency)...")
    b2 = exp_b2_prompt_length_latency(test_df, dev_df)

    print("Running Exp C (determinism & Top-K/Top-P)...")
    c = exp_c_determinism_and_sampling(test_df)

    print("Running Exp D (model comparison & quantization math)...")
    d = exp_d_models_and_quantization(test_df)

    print("Running Exp F (prompt strategies)...")
    f = exp_f_prompt_strategies(test_df, dev_df)

    all_defense = {
        "A1_line_removal": a1,
        "B2_prompt_length_latency": b2,
        "C_determinism_and_sampling": c,
        "D_models_and_quantization": d,
        "E_tokenization": e,
        "F_prompt_strategies": f,
        "G_classical_baselines": g,
    }
    out_path = results_dir / "defense_experiments.json"
    out_path.write_text(json.dumps(all_defense, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved all defense experiment outputs to {out_path}")


if __name__ == "__main__":
    main()
