"""Live demonstration script for the Video Presentation ("Live tests" section).

Covers all three mandatory live tests without cuts:
1. Same dataset samples in both settings: prompt-only vs schema-constrained (`format`).
2. Same dataset samples at two temperatures: 0.0 vs 1.0.
3. 5 brand-new unseen Turkish news samples (not in dataset), including 1 tricky/expected-error sample.
"""

from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import (
    SEED,
    call_ollama,
    clean_output,
    is_schema_valid,
    safe_json_load,
)

UNSEEN_SAMPLES = [
    {
        "id": "UNSEEN-1 (Ekonomi + İ/I)",
        "expected_category": "ekonomi",
        "text": "İSTANBUL Sanayi Odası Başkanı Erdal Bahçıvan, IŞIK Holding'in yeni ihracat yatırımının Türkiye ekonomisine 250 milyon dolarlık katkı sağlayacağını açıkladı.",
        "note": "Tests Turkish uppercase İSTANBUL and IŞIK entity extraction.",
    },
    {
        "id": "UNSEEN-2 (Spor)",
        "expected_category": "spor",
        "text": "Teknik direktör Okan Buruk yönetimindeki Galatasaray, RAMS Park'ta oynanan derbide Trabzonspor'u 2-1 mağlup ederek liderliğini sürdürdü.",
        "note": "Clear sports news with PER, ORG, and LOC entities.",
    },
    {
        "id": "UNSEEN-3 (Sağlık)",
        "expected_category": "saglik",
        "text": "Hacettepe Üniversitesi Tıp Fakültesi'nden Prof. Dr. Selim Aksoy, kış aylarında D vitamini eksikliğinin bağışıklık sistemini zayıflattığını belirterek düzenli kan testi önerdi.",
        "note": "Clear health news with ORG and PER entities.",
    },
    {
        "id": "UNSEEN-4 (Teknoloji)",
        "expected_category": "teknoloji",
        "text": "TÜBİTAK BİLGEM tarafından geliştirilen yerli yapay zeka çipi, Ankara'daki tanıtım toplantısında açık kaynaklı Linux sunucuları üzerinde başarıyla test edildi.",
        "note": "Tech news with ORG, LOC, and OS product ('Linux' should ideally be excluded).",
    },
    {
        "id": "UNSEEN-5 (TRICKY / EXPECTED-FAILURE: Sports-Medical & Zero-Entity Trap)",
        "expected_category": "saglik",
        "text": "Milli futbolcunun sahada geçirdiği ağır menisküs ameliyatı sonrası doktorlar rehabilitasyon sürecinin 6 ay süreceğini açıkladı.",
        "note": "No proper names (gold entities=[]), negative injury news (sentiment < 0.4), medical treatment focus (saglik). Expect model confusion: classifying as spor, extracting common noun 'Milli futbolcu' as entity, and misjudging sentiment.",
    },
]


def run_live_tests() -> None:
    test_df = pd.read_csv(ROOT / "data" / "tr_news_test_120_gold.csv")
    sample_rows = test_df.iloc[[0, 2, 15]]  # spor, ekonomi, teknoloji

    print("=" * 80)
    print("LIVE TEST 1: Prompt-Only vs Schema-Constrained (T=0.0)")
    print("=" * 80)
    for _, row in sample_rows.iterrows():
        print(f"\n[Sample ID={row['id']} | Gold Category={row['category']}]")
        print("Text:", row["text"])
        for use_schema in [False, True]:
            label = "SCHEMA-CONSTRAINED" if use_schema else "PROMPT-ONLY"
            res = call_ollama(row["text"], use_schema=use_schema, temperature=0.0, seed=SEED)
            raw_ok = safe_json_load(res["raw_output"])[0] is not None
            parsed, err = safe_json_load(clean_output(res["raw_output"]))
            valid, verr = is_schema_valid(parsed)
            print(f"  -> {label} | raw_json_ok={raw_ok} | schema_valid={valid} | {res['elapsed_s']:.2f}s")
            print(f"     Raw Output: {res['raw_output']!r}")

    print("\n" + "=" * 80)
    print("LIVE TEST 2: Temperature 0.0 vs Temperature 1.0 (Prompt-Only)")
    print("=" * 80)
    for _, row in sample_rows.iloc[:2].iterrows():
        print(f"\n[Sample ID={row['id']} | Gold Category={row['category']}]")
        for temp in [0.0, 1.0]:
            res = call_ollama(row["text"], use_schema=False, temperature=temp, seed=SEED)
            parsed, _ = safe_json_load(clean_output(res["raw_output"]))
            print(f"  -> T={temp} ({res['elapsed_s']:.2f}s): {json.dumps(parsed, ensure_ascii=False)}")

    print("\n" + "=" * 80)
    print("LIVE TEST 3: 5 Brand-New Unseen Samples (Including 1 Tricky Expected Failure)")
    print("=" * 80)
    for item in UNSEEN_SAMPLES:
        print(f"\n[{item['id']}] (Expected: {item['expected_category']})")
        print("Note:", item["note"])
        print("Text:", item["text"])
        res_po = call_ollama(item["text"], use_schema=False, temperature=0.0, seed=SEED)
        res_sc = call_ollama(item["text"], use_schema=True, temperature=0.0, seed=SEED)
        p_po, _ = safe_json_load(clean_output(res_po["raw_output"]))
        p_sc, _ = safe_json_load(clean_output(res_sc["raw_output"]))
        print("  Prompt-Only       :", json.dumps(p_po, ensure_ascii=False))
        print("  Schema-Constrained:", json.dumps(p_sc, ensure_ascii=False))


if __name__ == "__main__":
    run_live_tests()
