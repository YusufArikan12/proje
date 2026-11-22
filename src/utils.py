"""Core utilities for Structured LLM Extraction on Turkish News.

Includes:
- Reproducibility constants (model tag, seed, context length, schema)
- Prompt templates (zero-shot and 3-shot)
- Ollama invocation helpers (prompt-only vs schema-constrained)
- Output cleaning and exception-safe JSON parsing
- Turkish-aware text normalization (fixing I/İ lowercasing) and entity matching
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import jsonschema
import ollama

# ---------------------------------------------------------------------------
# Reproducibility configuration
MODEL_NAME = "qwen2.5:7b"
MODEL_QUANTIZATION = "Q4_K_M"
MODEL_PARAMETERS = "7.6B"
SEED = 42
NUM_CTX = 2048

CATEGORIES = ["ekonomi", "spor", "saglik", "teknoloji", "kultur_sanat"]

# JSON Schema used both for Ollama `format` parameter and post-hoc validation
RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {
            "type": "string",
            "enum": CATEGORIES,
        },
        "sentiment_score": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
        },
        "entities": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["category", "sentiment_score", "entities"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Sen Türkçe haber metinlerinden yapılandırılmış bilgi çıkaran bir NLP asistanısın.
Verilen haber metnini analiz et ve YALNIZCA aşağıdaki alanlara sahip geçerli TEK BİR JSON nesnesi döndür:
- "category": Şu 5 kategoriden biri -> "ekonomi", "spor", "saglik", "teknoloji", "kultur_sanat"
- "sentiment_score": Haberin tonunu gösteren 0.0 (çok olumsuz) ile 1.0 (çok olumlu) arasında ondalıklı bir sayı (nötr haberler için ~0.5)
- "entities": Metinde geçen özel adlar (yalnızca Kişi/PER, Kurum/ORG ve Yer/LOC varlıklarını yalın halde, eklerden arındırılmış liste olarak yaz; ürün/yazılım adları, hastalıklar ve tarihleri ekleme; hiç yoksa [] döndür)

Kesinlikle markdown kod bloğu (```json), ön söz veya ek açıklama yazma. Yalnızca ham JSON döndür."""


# ---------------------------------------------------------------------------
# Turkish-aware normalization
def turkish_lower(text: str) -> str:
    """Lowercase Turkish text properly before matching.

    Python's str.lower() converts 'İ' -> 'i\\u0307' (with combining dot above)
    and 'I' -> 'i' instead of dotless 'ı'. Replacing 'İ'->'i' and 'I'->'ı'
    first prevents silent entity matching failures on Turkish strings.
    """
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize_entity(entity: str) -> str:
    """Normalize an entity string for Turkish comparison."""
    cleaned = turkish_lower(str(entity).strip())
    # Strip Turkish apostrophe-separated inflectional suffixes (e.g., "fenerbahçe'nin" -> "fenerbahçe")
    cleaned = re.sub(r"['’][a-zçğıöşü0-9]+$", "", cleaned)
    # Collapse punctuation and extra whitespace
    cleaned = re.sub(r"[^\wçğıöşü\s-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Prompt builders
def build_prompt(text: str, few_shot_examples: Optional[List[Dict[str, Any]]] = None) -> str:
    """Build user prompt, optionally prepending few-shot demonstrations."""
    if not few_shot_examples:
        return f"Haber metni:\n{text}"

    parts = ["Örnekler:"]
    for i, ex in enumerate(few_shot_examples, start=1):
        ex_json = json.dumps(
            {
                "category": ex["category"],
                "sentiment_score": ex.get("sentiment_score", 0.5),
                "entities": ex["entities"],
            },
            ensure_ascii=False,
        )
        parts.append(f"Örnek {i} Metin: {ex['text']}\nÖrnek {i} JSON: {ex_json}")
    parts.append(f"Şimdi aşağıdaki haberi analiz et:\nHaber metni:\n{text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Ollama invocation
def call_ollama(
    text: str,
    use_schema: bool = False,
    temperature: float = 0.0,
    seed: Optional[int] = SEED,
    model: str = MODEL_NAME,
    num_ctx: int = NUM_CTX,
    system_prompt: str = SYSTEM_PROMPT,
    few_shot_examples: Optional[List[Dict[str, Any]]] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> Dict[str, Any]:
    """Call local Ollama chat API in either prompt-only or schema-constrained mode."""
    options: Dict[str, Any] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }
    if seed is not None:
        options["seed"] = seed
    if top_k is not None:
        options["top_k"] = top_k
    if top_p is not None:
        options["top_p"] = top_p

    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": build_prompt(text, few_shot_examples)},
        ],
        "options": options,
    }
    if use_schema:
        # Schema-constrained decoding via Ollama's structured outputs `format` parameter
        kwargs["format"] = RESPONSE_SCHEMA

    t0 = time.perf_counter()
    resp = ollama.chat(**kwargs)
    elapsed_s = time.perf_counter() - t0

    raw_output = resp.message.content if hasattr(resp, "message") else resp["message"]["content"]
    prompt_eval_count = getattr(resp, "prompt_eval_count", None) or resp.get("prompt_eval_count", 0)
    eval_count = getattr(resp, "eval_count", None) or resp.get("eval_count", 0)
    total_duration_ns = getattr(resp, "total_duration", None) or resp.get("total_duration", 0)

    return {
        "raw_output": raw_output,
        "elapsed_s": elapsed_s,
        "prompt_eval_count": prompt_eval_count or 0,
        "eval_count": eval_count or 0,
        "total_duration_s": (total_duration_ns or 0) / 1e9,
    }


# ---------------------------------------------------------------------------
# Output cleaning & JSON parsing (Exception Handling)
def clean_output(raw_text: str) -> str:
    """Clean prompt-only LLM text so json.loads can parse it cleanly.

    Handles:
    1. Leading/trailing whitespace and markdown code fences (```json ... ```)
    2. Conversational preambles/epilogues outside the outermost {...} object
    3. Common trailing commas before '}' or ']'
    """
    if not raw_text:
        return ""
    txt = raw_text.strip()
    # Strip markdown code block fences (case-insensitive ```json or ```)
    txt = re.sub(r"```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = txt.replace("```", "").strip()

    # Extract the outermost JSON object span
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        txt = txt[start : end + 1]

    # Remove trailing commas before closing braces/brackets
    txt = re.sub(r",\s*([}\]])", r"\1", txt)
    return txt.strip()


def safe_json_load(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse JSON safely using try-except; returns (parsed_dict, error_message)."""
    try:
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            return None, f"Expected JSON object, got {type(parsed).__name__}"
        return parsed, None
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc.msg} (pos {exc.pos})"
    except TypeError as exc:
        return None, f"TypeError: {exc}"


# ---------------------------------------------------------------------------
# Schema validation
_VALIDATOR = jsonschema.Draft7Validator(RESPONSE_SCHEMA)


def is_schema_valid(data: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """Check whether parsed JSON satisfies RESPONSE_SCHEMA."""
    if data is None or not isinstance(data, dict):
        return False, "Not a JSON object"
    errors = sorted(_VALIDATOR.iter_errors(data), key=lambda e: e.path)
    if errors:
        return False, errors[0].message
    return True, None


# ---------------------------------------------------------------------------
# Entity matching & F1 computation
def _partial_match(norm_pred: str, norm_gold: str) -> bool:
    """Partial match: exact equality, substring containment (>=3 chars), or >=50% token overlap."""
    if not norm_pred or not norm_gold:
        return False
    if norm_pred == norm_gold:
        return True
    if len(norm_pred) >= 3 and len(norm_gold) >= 3:
        if norm_pred in norm_gold or norm_gold in norm_pred:
            return True
    p_toks = set(norm_pred.split())
    g_toks = set(norm_gold.split())
    if p_toks and g_toks:
        overlap = len(p_toks & g_toks) / max(len(p_toks), len(g_toks))
        if overlap >= 0.5:
            return True
    return False


def compute_entity_prf(
    pred_entities: List[str],
    gold_entities: List[str],
    mode: str = "exact",
) -> Tuple[int, int, int]:
    """Compute (tp, fp, fn) for one sample using exact or partial Turkish matching."""
    norm_preds = list(dict.fromkeys(normalize_entity(e) for e in pred_entities if normalize_entity(e)))
    norm_golds = list(dict.fromkeys(normalize_entity(e) for e in gold_entities if normalize_entity(e)))

    if mode == "exact":
        pred_set = set(norm_preds)
        gold_set = set(norm_golds)
        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        return tp, fp, fn

    # Greedy one-to-one bipartite matching for partial mode
    matched_gold = set()
    tp = 0
    for p in norm_preds:
        for gi, g in enumerate(norm_golds):
            if gi not in matched_gold and _partial_match(p, g):
                matched_gold.add(gi)
                tp += 1
                break
    fp = len(norm_preds) - tp
    fn = len(norm_golds) - tp
    return tp, fp, fn


def evaluate_predictions(df_results) -> Dict[str, Any]:
    """Compute format validity, classification accuracy/F1, and entity F1 from a results DataFrame."""
    from sklearn.metrics import accuracy_score, f1_score

    n = len(df_results)
    raw_rate = float(df_results["raw_json_ok"].mean()) if n else 0.0
    clean_rate = float(df_results["clean_json_ok"].mean()) if n else 0.0
    schema_rate = float(df_results["schema_valid"].mean()) if n else 0.0

    # Classification evaluation across ALL samples (unparseable/invalid -> "__INVALID__")
    y_true = df_results["gold_category"].tolist()
    y_pred = [
        p if (ok and p in CATEGORIES) else "__INVALID__"
        for p, ok in zip(df_results["pred_category"], df_results["schema_valid"])
    ]
    cls_acc = float(accuracy_score(y_true, y_pred))
    cls_macro_f1 = float(
        f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)
    )

    # Micro-averaged Entity F1 (exact and partial) across all samples
    exact_tp = exact_fp = exact_fn = 0
    part_tp = part_fp = part_fn = 0
    for pred_json, gold_json, ok in zip(
        df_results["pred_entities_json"],
        df_results["gold_entities_json"],
        df_results["schema_valid"],
    ):
        preds = json.loads(pred_json) if (ok and pred_json) else []
        golds = json.loads(gold_json) if gold_json else []
        tp, fp, fn = compute_entity_prf(preds, golds, mode="exact")
        exact_tp += tp
        exact_fp += fp
        exact_fn += fn
        ptp, pfp, pfn = compute_entity_prf(preds, golds, mode="partial")
        part_tp += ptp
        part_fp += pfp
        part_fn += pfn

    def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        return p, r, f1

    ep, er, ef1 = _prf(exact_tp, exact_fp, exact_fn)
    pp, pr, pf1 = _prf(part_tp, part_fp, part_fn)

    return {
        "n_samples": n,
        "raw_json_rate": raw_rate,
        "clean_json_rate": clean_rate,
        "schema_valid_rate": schema_rate,
        "cls_accuracy": cls_acc,
        "cls_macro_f1": cls_macro_f1,
        "entity_exact_p": ep,
        "entity_exact_r": er,
        "entity_exact_f1": ef1,
        "entity_partial_p": pp,
        "entity_partial_r": pr,
        "entity_partial_f1": pf1,
        "avg_elapsed_s": float(df_results["elapsed_s"].mean()) if n else 0.0,
    }

