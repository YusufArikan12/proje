"""Generate the technical report (report.pdf, max 4 pages) from real experimental outputs."""

from pathlib import Path
import json
import pandas as pd
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent


class TechReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("ArialUni", "I", 8)
            self.set_text_color(110, 110, 110)
            self.cell(0, 6, "Structured Information Extraction from Turkish News Using Local LLMs (Ollama)", align="L")
            self.ln(6)

    def footer(self):
        self.set_y(-12)
        self.set_font("ArialUni", "I", 8)
        self.set_text_color(110, 110, 110)
        self.cell(0, 8, f"Page {self.page_no()} / {{nb}}", align="C")

    def section_title(self, text: str):
        self.ln(2)
        self.set_font("ArialUni", "B", 11)
        self.set_text_color(20, 55, 100)
        self.cell(0, 6.5, text, ln=True)
        self.set_draw_color(20, 55, 100)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)
        self.set_text_color(25, 25, 25)

    def body_text(self, text: str):
        self.set_font("ArialUni", "", 9.2)
        self.multi_cell(0, 4.6, text)
        self.ln(1)

    def bullet(self, lead: str, text: str):
        self.set_font("ArialUni", "B", 9.0)
        self.write(4.5, f"- {lead}: ")
        self.set_font("ArialUni", "", 9.0)
        self.multi_cell(0, 4.5, text)


def draw_table(pdf: FPDF, headers: list, rows: list, col_widths: list):
    pdf.set_font("ArialUni", "B", 8.2)
    pdf.set_fill_color(230, 238, 248)
    pdf.set_text_color(15, 35, 70)
    for h, w in zip(headers, col_widths):
        pdf.cell(w, 6.5, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("ArialUni", "", 8.0)
    pdf.set_text_color(25, 25, 25)
    for idx, row in enumerate(rows):
        fill = (idx % 2 == 1)
        pdf.set_fill_color(248, 250, 252)
        for val, w in zip(row, col_widths):
            align = "L" if w >= 34 else "C"
            pdf.cell(w, 6.0, str(val), border=1, align=align, fill=fill)
        pdf.ln()
    pdf.ln(2)


def main() -> None:
    results_dir = ROOT / "results"
    repro = json.loads((results_dir / "reproducibility.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(results_dir / "summary_metrics.csv")
    defense = json.loads((results_dir / "defense_experiments.json").read_text(encoding="utf-8"))

    pdf = TechReportPDF(format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_font("ArialUni", "", r"C:\Windows\Fonts\arial.ttf")
    pdf.add_font("ArialUni", "B", r"C:\Windows\Fonts\arialbd.ttf")
    pdf.add_font("ArialUni", "I", r"C:\Windows\Fonts\ariali.ttf")
    pdf.add_font("MonoUni", "", r"C:\Windows\Fonts\consola.ttf")

    # ---------------- PAGE 1 ----------------
    pdf.add_page()
    pdf.set_font("ArialUni", "B", 14.5)
    pdf.set_text_color(15, 45, 90)
    pdf.multi_cell(0, 7, "Structured Information Extraction from Turkish News Using Local LLMs", align="C")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("ArialUni", "", 9.5)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 5.5, "Project I Technical Report | Local Ollama Ecosystem (Zero Cloud APIs)", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.section_title("1. Objective & Reproducibility Specifications")
    pdf.body_text(
        "This project moves beyond conversational free-text LLM usage by enforcing strict, machine-parseable JSON output "
        "for joint Turkish news classification and named entity extraction. We compare two decoding settings across 120 "
        "evaluation articles: (1) Prompt-Only, where JSON structure is requested solely via system instructions, and "
        "(2) Schema-Constrained, where Ollama's native `format` parameter enforces a JSON Schema grammar during decoding."
    )
    gpu_short = repro["gpu"].replace("NVIDIA GeForce ", "").replace(", ", " (") + ")"
    repro_rows = [
        ["Model & Tag", f"{repro['model_name']} ({repro['parameter_size']} params)", "Ollama Version", repro["ollama_version"]],
        ["Quantization", f"{repro['quantization_level']} (~4.7 GB)", "GPU Hardware", gpu_short],
        ["Generation Params", f"seed={repro['seed']}, num_ctx={repro['num_ctx']}", "Temperatures", "T = 0.0 and T = 1.0"],
    ]
    draw_table(pdf, ["Parameter", "Value", "Parameter", "Value"], repro_rows, [32, 62, 32, 64])

    pdf.section_title("2. Dataset, Gold Annotation Rules & Turkish Entity Matching")
    pdf.body_text(
        "We sampled Turkish news articles from HuggingFace `batubayk/TR-News` across 5 balanced categories: "
        "ekonomi, spor, saglik, teknoloji, and kultur_sanat. Specifically, 500 articles (100/class) from the train split "
        "train the classical ML baselines; 15 articles from validation serve as dev/few-shot examples; and 120 articles "
        "(24/class, 120-550 chars) from test form our held-out evaluation benchmark."
    )
    pdf.bullet(
        "Manual Gold Entity Annotation (280 entities)",
        "Because TR-News provides only topic labels, all 120 test articles were manually annotated for Person (PER), "
        "Organization (ORG), and Location (LOC) entities in base nominative form without Turkish inflectional suffixes "
        "(e.g., \"Fenerbahçe'nin\" -> \"Fenerbahçe\"). Products/apps (Chrome, iPhone, WhatsApp), diseases, tournaments, "
        "works/awards, currencies, dates, and bare demonyms are excluded."
    )
    pdf.bullet(
        "Turkish-Safe Lowercasing",
        "Python's built-in str.lower() converts 'İ' into 'i\\u0307' (combining dot) and 'I' into 'i' instead of dotless 'ı'. "
        "Our turkish_lower() helper replaces 'İ'->'i' and 'I'->'ı' before .lower() and strips apostrophe case suffixes. "
        "We report both Strict Exact Match F1 and Partial Match F1 (1-to-1 greedy matching via substring >=3 chars or >=50% token overlap)."
    )

    pdf.section_title("3. Output Cleaning, Exception Handling & Schema")
    pdf.body_text(
        "Target JSON Schema requires three fields with strict types: `category` (enum of 5 strings), `sentiment_score` "
        "(number in [0.0, 1.0]), and `entities` (array of strings), with `additionalProperties: false`. In Prompt-Only mode, "
        "local LLMs frequently wrap JSON in markdown fences (```json ... ```) or append prose. Our clean_output() pipeline "
        "strips markdown fences, isolates the outermost {...} object, and removes trailing commas; safe_json_load() uses "
        "try-except json.JSONDecodeError so malformed outputs are logged without crashing the pipeline."
    )

    # ---------------- PAGE 2 ----------------
    pdf.add_page()
    pdf.section_title("4. Main Evaluation Results (n = 120 Samples)")

    s_rows = []
    for _, r in summary.iterrows():
        s_rows.append([
            f"{r['setting']} (T={r['temperature']})",
            f"{r['raw_json_rate']*100:.1f}%",
            f"{r['clean_json_rate']*100:.1f}%",
            f"{r['schema_valid_rate']*100:.1f}%",
            f"{r['cls_accuracy']*100:.1f}%",
            f"{r['cls_macro_f1']*100:.1f}%",
            f"{r['entity_exact_f1']*100:.1f}%",
            f"{r['entity_partial_f1']*100:.1f}%",
        ])
    draw_table(
        pdf,
        ["Setting (Temp)", "Raw JSON", "Clean JSON", "Schema OK", "Cls Acc", "Cls F1", "Ent Exact F1", "Ent Part F1"],
        s_rows,
        [44, 19, 20, 20, 19, 19, 24, 25],
    )

    fig1 = results_dir / "figures" / "fig1_format_validity.png"
    fig2 = results_dir / "figures" / "fig2_task_performance.png"
    if fig1.exists():
        pdf.image(str(fig1), x=14, w=182)
        pdf.ln(2)
    if fig2.exists():
        pdf.image(str(fig2), x=14, w=182)

    # ---------------- PAGE 3 ----------------
    pdf.add_page()
    pdf.section_title("5. Discussion: Does Schema-Constrained Decoding Change Task Accuracy?")
    po0 = summary[(summary["setting"] == "prompt-only") & (summary["temperature"] == 0.0)].iloc[0]
    sc0 = summary[(summary["setting"] == "schema-constrained") & (summary["temperature"] == 0.0)].iloc[0]
    po1 = summary[(summary["setting"] == "prompt-only") & (summary["temperature"] == 1.0)].iloc[0]
    sc1 = summary[(summary["setting"] == "schema-constrained") & (summary["temperature"] == 1.0)].iloc[0]

    pdf.body_text(
        f"Yes—beyond format reliability, schema-constrained decoding measurably alters downstream task behavior. "
        f"In Prompt-Only mode, Raw JSON parsing failed heavily (T=0.0: {po0['raw_json_rate']*100:.1f}%, "
        f"T=1.0: {po1['raw_json_rate']*100:.1f}%) primarily because qwen2.5:7b wrapped outputs in ```json fences despite "
        f"explicit negative instructions. Regex cleaning recovered parsing to {po0['clean_json_rate']*100:.1f}% (T=0.0) "
        f"and {po1['clean_json_rate']*100:.1f}% (T=1.0), whereas Ollama's `format` schema constraint achieved "
        f"{sc0['raw_json_rate']*100:.1f}% raw JSON validity and {sc0['schema_valid_rate']*100:.1f}% schema validity immediately."
    )
    pdf.body_text(
        f"More importantly, task metrics differed between settings: at T=0.0, Classification Accuracy shifted from "
        f"{po0['cls_accuracy']*100:.1f}% (Prompt-Only) to {sc0['cls_accuracy']*100:.1f}% (Schema-Constrained), and Entity "
        f"Exact/Partial F1 shifted from {po0['entity_exact_f1']*100:.1f}%/{po0['entity_partial_f1']*100:.1f}% to "
        f"{sc0['entity_exact_f1']*100:.1f}%/{sc0['entity_partial_f1']*100:.1f}%. At T=1.0, the gap widened further "
        f"(Cls Acc: {po1['cls_accuracy']*100:.1f}% vs {sc1['cls_accuracy']*100:.1f}%; Ent Partial F1: "
        f"{po1['entity_partial_f1']*100:.1f}% vs {sc1['entity_partial_f1']*100:.1f}%)."
    )
    pdf.body_text(
        "Why does constrained decoding affect semantic accuracy? Two mechanisms explain this: "
        "(1) Token-masking alters autoregressive context—masking invalid tokens (like markdown backticks or out-of-enum labels) "
        "forces probability mass onto valid schema tokens, preventing invalid category strings and changing subsequent KV-cache "
        "states when generating `entities`. (2) Under high temperature (T=1.0), unconstrained sampling occasionally drifts "
        "into invalid JSON/schema or hallucinated field values, whereas grammar constraints eliminate structural errors and "
        "keep sampling confined to valid semantic choices. However, overly rigid schemas can sometimes force premature stopping "
        "or skip subtle contextual cues if the model relies on free-form phrasing before deciding."
    )

    pdf.section_title("6. Ablation, Prompting & Classical Baselines (Defense Experiments)")
    a1 = defense["A1_line_removal"]
    e_tok = defense["E_tokenization"]
    g_base = defense["G_classical_baselines"]

    pdf.bullet(
        "Line-Removal Ablation (A1)",
        f"Removing markdown-fence stripping from clean_output() drops Prompt-Only (T=0.0) parse success from "
        f"{a1['prompt_only_t0_clean_rate_with_cleaning']*100:.1f}% to {a1['prompt_only_t0_raw_without_fence_strip']*100:.1f}%. "
        f"Removing Turkish İ/I normalization causes 'İSTANBUL'.lower() == 'istanbul' to evaluate False ('i\\u0307stanbul')."
    )
    pdf.bullet(
        "Tokenization on Turkish (E1-E2)",
        f"Using Qwen/Qwen2.5-7B-Instruct tokenizer, the single agglutinative word 'kitaplarımızdan' splits into "
        f"{e_tok['num_tokens']} subword tokens: {e_tok['decoded_pieces']}. Across 5 parallel TR/EN news sentences, Turkish "
        f"required {sum(x['tr_tokens'] for x in e_tok['tr_vs_en_comparisons'])} tokens vs "
        f"{sum(x['en_tokens'] for x in e_tok['tr_vs_en_comparisons'])} for English due to agglutinative suffixes and BPE vocabulary bias."
    )

    fig3 = results_dir / "figures" / "fig3_defense_comparisons.png"
    if fig3.exists():
        pdf.image(str(fig3), x=14, w=182)

    # ---------------- PAGE 4 ----------------
    pdf.add_page()
    pdf.section_title("7. Empirical Summary of Additional Defense Experiments (B-G)")

    # B2 & D & F & G compact tables
    d_rows = []
    for m in defense["D_models_and_quantization"]["model_comparison_20_samples"]:
        d_rows.append([
            m["model"],
            f"{m['schema_valid_rate']*100:.0f}%",
            f"{m['cls_accuracy']*100:.1f}%",
            f"{m['entity_exact_f1']*100:.1f}%",
            f"{m['entity_partial_f1']*100:.1f}%",
            f"{m['avg_elapsed_s']:.2f}s",
        ])
    draw_table(
        pdf,
        ["Model (20-sample test)", "Schema OK", "Cls Acc", "Ent Exact F1", "Ent Part F1", "Avg Time"],
        d_rows,
        [46, 24, 24, 30, 30, 26],
    )

    f_rows = []
    for f_item in defense["F_prompt_strategies"]:
        f_rows.append([
            f_item["strategy"],
            f"{f_item['raw_json_rate']*100:.0f}%",
            f"{f_item['clean_json_rate']*100:.0f}%",
            f"{f_item['cls_accuracy']*100:.1f}%",
            f"{f_item['entity_partial_f1']*100:.1f}%",
        ])
    draw_table(
        pdf,
        ["Prompt Strategy (20 samples)", "Raw JSON", "Clean JSON", "Cls Acc", "Ent Part F1"],
        f_rows,
        [76, 24, 26, 28, 28],
    )

    g_rows = [
        ["TF-IDF + LogisticRegression (500 train)", f"{g_base['TF-IDF (500 train) + LogisticRegression']['accuracy']*100:.1f}%", f"{g_base['TF-IDF (500 train) + LogisticRegression']['macro_f1']*100:.1f}%"],
        ["BoW + LogisticRegression (500 train)", f"{g_base['BoW / CountVectorizer (500 train) + LogisticRegression']['accuracy']*100:.1f}%", f"{g_base['BoW / CountVectorizer (500 train) + LogisticRegression']['macro_f1']*100:.1f}%"],
        ["TF-IDF + LogisticRegression (10 labels)", f"{g_base['TF-IDF (10 labeled examples: 2/class) + LogisticRegression']['accuracy']*100:.1f}%", f"{g_base['TF-IDF (10 labeled examples: 2/class) + LogisticRegression']['macro_f1']*100:.1f}%"],
        ["Qwen2.5-7B (0-shot Schema, 0 train labels)", f"{sc0['cls_accuracy']*100:.1f}%", f"{sc0['cls_macro_f1']*100:.1f}%"],
    ]
    draw_table(pdf, ["Classifier on 120 Test Articles", "Accuracy", "Macro-F1"], g_rows, [110, 36, 36])

    c_res = defense["C_determinism_and_sampling"]
    pdf.section_title("8. Key Takeaways & Conclusion")
    pdf.bullet(
        "Determinism (C2-C3)",
        f"At T=0.0 with fixed seed=42, identical prompts produced {c_res['temp0_fixed_seed_exact_match_rate']*100:.0f}% "
        f"identical outputs; Top-K=1 even at T=0.8 matched T=0.0 {c_res['topk1_temp08_matches_temp0_rate']*100:.0f}% of the time."
    )
    pdf.bullet(
        "LLM vs Classical ML (G1-G3)",
        "With 500 labeled training articles, TF-IDF+LR is fast and competitive on topic classification, yet cannot extract "
        "structured named entities without separate NER pipelines. With only 10 labeled examples, 0-shot/few-shot LLMs "
        "vastly outperform supervised classical models."
    )
    pdf.bullet(
        "Engineering Recommendation",
        "Always combine schema-constrained decoding (`format=SCHEMA`) with defensive `try-except` JSON parsing and "
        "language-specific normalization (`turkish_lower`) in production pipelines."
    )

    out_pdf = ROOT / "report.pdf"
    pdf.output(str(out_pdf))
    print(f"Generated {out_pdf} ({pdf.page_no()} pages)")
    if pdf.page_no() > 4:
        raise RuntimeError(f"Report exceeded 4-page limit: {pdf.page_no()} pages")


if __name__ == "__main__":
    main()
