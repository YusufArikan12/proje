"""Run the 120-sample evaluation comparing prompt-only vs schema-constrained decoding
across temperatures 0.0 and 1.0 using local Ollama (qwen2.5:7b, Q4_K_M).
"""

from pathlib import Path
import json
import platform
import subprocess
import sys
import pandas as pd
import ollama
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (
    MODEL_NAME,
    MODEL_PARAMETERS,
    MODEL_QUANTIZATION,
    NUM_CTX,
    RESPONSE_SCHEMA,
    SEED,
    call_ollama,
    clean_output,
    evaluate_predictions,
    is_schema_valid,
    safe_json_load,
)


def collect_reproducibility_info() -> dict:
    ollama_ver = subprocess.check_output(["ollama", "--version"], text=True).strip()
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        gpu_info = "N/A"
    model_info = ollama.show(MODEL_NAME)
    details = model_info.get("details", {}) if isinstance(model_info, dict) else getattr(model_info, "details", {})
    return {
        "model_name": MODEL_NAME,
        "parameter_size": MODEL_PARAMETERS,
        "quantization_level": MODEL_QUANTIZATION,
        "ollama_version": ollama_ver,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "gpu": gpu_info,
        "seed": SEED,
        "num_ctx": NUM_CTX,
        "temperatures": [0.0, 1.0],
        "model_details": str(details),
    }


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    repro = collect_reproducibility_info()
    (results_dir / "reproducibility.json").write_text(
        json.dumps(repro, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Reproducibility metadata saved:", repro["model_name"], repro["quantization_level"], repro["ollama_version"])

    test_df = pd.read_csv(ROOT / "data" / "tr_news_test_120_gold.csv")
    pred_path = results_dir / "main_predictions.csv"

    existing_keys = set()
    rows = []
    if pred_path.exists():
        prev = pd.read_csv(pred_path)
        rows = prev.to_dict("records")
        existing_keys = {(int(r["id"]), r["setting"], float(r["temperature"])) for r in rows}
        print(f"Resuming from {len(rows)} cached predictions.")

    configs = [
        ("prompt-only", False, 0.0),
        ("schema-constrained", True, 0.0),
        ("prompt-only", False, 1.0),
        ("schema-constrained", True, 1.0),
    ]

    for setting, use_schema, temp in configs:
        for _, item in tqdm(test_df.iterrows(), total=len(test_df), desc=f"{setting} (T={temp})"):
            rid = int(item["id"])
            if (rid, setting, temp) in existing_keys:
                continue

            res = call_ollama(
                text=item["text"],
                use_schema=use_schema,
                temperature=temp,
                seed=SEED,
            )
            raw_out = res["raw_output"]

            # 1) Raw JSON parse BEFORE any cleaning
            raw_parsed, raw_err = safe_json_load(raw_out)
            # 2) Clean output and parse with try-except
            cleaned = clean_output(raw_out)
            clean_parsed, clean_err = safe_json_load(cleaned)
            # 3) Schema validation
            schema_ok, schema_err = is_schema_valid(clean_parsed)

            pred_cat = clean_parsed.get("category") if isinstance(clean_parsed, dict) else None
            pred_sent = clean_parsed.get("sentiment_score") if isinstance(clean_parsed, dict) else None
            pred_ents = clean_parsed.get("entities", []) if isinstance(clean_parsed, dict) else []
            if not isinstance(pred_ents, list):
                pred_ents = []

            rows.append({
                "id": rid,
                "setting": setting,
                "temperature": temp,
                "gold_category": item["category"],
                "gold_entities_json": item["gold_entities"],
                "raw_output": raw_out,
                "cleaned_output": cleaned,
                "raw_json_ok": raw_parsed is not None,
                "clean_json_ok": clean_parsed is not None,
                "schema_valid": schema_ok,
                "parse_error": clean_err or schema_err or "",
                "pred_category": pred_cat or "",
                "pred_sentiment_score": pred_sent,
                "pred_entities_json": json.dumps(pred_ents, ensure_ascii=False),
                "elapsed_s": res["elapsed_s"],
                "prompt_eval_count": res["prompt_eval_count"],
                "eval_count": res["eval_count"],
            })

            if len(rows) % 20 == 0:
                pd.DataFrame(rows).to_csv(pred_path, index=False, encoding="utf-8-sig")

    full_df = pd.DataFrame(rows)
    full_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    for (setting, temp), grp in full_df.groupby(["setting", "temperature"]):
        metrics = evaluate_predictions(grp)
        metrics["setting"] = setting
        metrics["temperature"] = temp
        summary_rows.append(metrics)

    summary_df = pd.DataFrame(summary_rows)[
        [
            "setting",
            "temperature",
            "n_samples",
            "raw_json_rate",
            "clean_json_rate",
            "schema_valid_rate",
            "cls_accuracy",
            "cls_macro_f1",
            "entity_exact_p",
            "entity_exact_r",
            "entity_exact_f1",
            "entity_partial_p",
            "entity_partial_r",
            "entity_partial_f1",
            "avg_elapsed_s",
        ]
    ]
    summary_df.to_csv(results_dir / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n=== SUMMARY METRICS ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
