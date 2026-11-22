"""Build a clean, well-documented Jupyter Notebook (project.ipynb) for the project."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Structured Information Extraction from Turkish News Using Local LLMs (Ollama)\n\n"
        "This notebook implements the complete pipeline for **Project I**:\n"
        "1. **Reproducibility & Environment Setup** (`qwen2.5:7b`, `Q4_K_M`, `seed=42`, `num_ctx=2048`)\n"
        "2. **Dataset & Gold Entity Annotations** (`batubayk/TR-News`, 120 test articles across 5 balanced classes, 280 manual PER/ORG/LOC entities)\n"
        "3. **Prompt-Only vs Schema-Constrained (`format`) Decoding** (`T=0.0` and `T=1.0`)\n"
        "4. **Output Cleaning, `try-except` Parsing & Turkish-Safe Normalization** (`İ -> i`, `I -> ı` before `.lower()`)\n"
        "5. **Quantitative Evaluation & Discussion** (Raw JSON, Cleaned JSON, Schema Validity, Classification Accuracy/F1, Entity Exact & Partial F1)\n"
        "6. **Live Video Tests** (Same samples across settings & temperatures + 5 brand-new unseen articles)\n"
        "7. **Defense Question Experiments (Sections A–G)** (Line removal ablation, attention latency, determinism, model size, Qwen2.5 tokenizer on `kitaplarımızdan`, prompt strategies, TF-IDF/BoW baselines)"
    ))

    cells.append(nbf.v4.new_code_cell(
        "import json\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "from IPython.display import display, Image\n\n"
        "from src.utils import (\n"
        "    MODEL_NAME, MODEL_QUANTIZATION, SEED, NUM_CTX, CATEGORIES, RESPONSE_SCHEMA, SYSTEM_PROMPT,\n"
        "    turkish_lower, normalize_entity, build_prompt, call_ollama,\n"
        "    clean_output, safe_json_load, is_schema_valid, evaluate_predictions\n"
        ")\n\n"
        "repro = json.loads(Path('results/reproducibility.json').read_text(encoding='utf-8'))\n"
        "print('Reproducibility Metadata:')\n"
        "print(json.dumps(repro, indent=2, ensure_ascii=False))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 1. Dataset Overview & Turkish Entity Annotation Rules\n"
        "- **Test Set**: `data/tr_news_test_120_gold.csv` (120 articles: 24 per class across `ekonomi`, `spor`, `saglik`, `teknoloji`, `kultur_sanat`).\n"
        "- **Gold Entities**: Manually verified Person (PER), Organization (ORG), and Location (LOC) entities in base nominative form.\n"
        "- **Turkish Lowercasing**: Python's `str.lower()` converts `'İ'` to `'i\\u0307'` (combining dot) and `'I'` to `'i'`. `turkish_lower()` fixes this before any string matching."
    ))

    cells.append(nbf.v4.new_code_cell(
        "test_df = pd.read_csv('data/tr_news_test_120_gold.csv')\n"
        "print('Shape:', test_df.shape)\n"
        "print('Class balance:', test_df['category'].value_counts().to_dict())\n"
        "display(test_df[['id', 'category', 'text', 'gold_entities']].head(5))\n\n"
        "# Turkish lowercasing demonstration\n"
        "print(\"Python 'İSTANBUL'.lower() == 'istanbul':\", 'İSTANBUL'.lower() == 'istanbul', repr('İSTANBUL'.lower()))\n"
        "print(\"turkish_lower('İSTANBUL') == 'istanbul':\", turkish_lower('İSTANBUL') == 'istanbul', repr(turkish_lower('İSTANBUL')))\n"
        "print(\"Python 'IŞIK'.lower() vs turkish_lower('IŞIK'):\", repr('IŞIK'.lower()), 'vs', repr(turkish_lower('IŞIK')))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Prompt Template, JSON Schema & Cleaning Pipeline\n"
        "Below is the exact JSON schema enforced in `schema-constrained` mode via Ollama's `format` parameter, alongside our `clean_output()` + `safe_json_load()` exception-handling pipeline for `prompt-only` outputs."
    ))

    cells.append(nbf.v4.new_code_cell(
        "print('=== SYSTEM PROMPT ===')\n"
        "print(SYSTEM_PROMPT)\n"
        "print('\\n=== RESPONSE SCHEMA ===')\n"
        "print(json.dumps(RESPONSE_SCHEMA, indent=2, ensure_ascii=False))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Main Evaluation Results (120 Samples × 2 Settings × 2 Temperatures)\n"
        "Set `RUN_FULL_BENCHMARK = True` to re-run all 480 Ollama inference calls from scratch; otherwise pre-computed results from `scripts/run_experiments.py` are loaded and re-evaluated."
    ))

    cells.append(nbf.v4.new_code_cell(
        "RUN_FULL_BENCHMARK = False\n"
        "if RUN_FULL_BENCHMARK:\n"
        "    import scripts.run_experiments as exp_runner\n"
        "    exp_runner.main()\n\n"
        "preds_df = pd.read_csv('results/main_predictions.csv')\n"
        "summary_df = pd.read_csv('results/summary_metrics.csv')\n"
        "display(summary_df.style.format({\n"
        "    'raw_json_rate': '{:.1%}', 'clean_json_rate': '{:.1%}', 'schema_valid_rate': '{:.1%}',\n"
        "    'cls_accuracy': '{:.1%}', 'cls_macro_f1': '{:.1%}',\n"
        "    'entity_exact_f1': '{:.1%}', 'entity_partial_f1': '{:.1%}', 'avg_elapsed_s': '{:.2f}s'\n"
        "}))"
    ))

    cells.append(nbf.v4.new_code_cell(
        "display(Image('results/figures/fig1_format_validity.png'))\n"
        "display(Image('results/figures/fig2_task_performance.png'))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "### Discussion: Does Schema-Constrained Decoding Change Task Accuracy?\n"
        "Below we inspect concrete test articles at `T=0.0` where `prompt-only` and `schema-constrained` produced different categories or entity lists, illustrating how grammar masking alters autoregressive token trajectories."
    ))

    cells.append(nbf.v4.new_code_cell(
        "po0 = preds_df[(preds_df['setting']=='prompt-only') & (preds_df['temperature']==0.0)].set_index('id')\n"
        "sc0 = preds_df[(preds_df['setting']=='schema-constrained') & (preds_df['temperature']==0.0)].set_index('id')\n"
        "diff_cat = po0[po0['pred_category'] != sc0['pred_category']][['gold_category', 'pred_category']].join(\n"
        "    sc0[['pred_category']], lsuffix='_prompt_only', rsuffix='_schema'\n"
        ")\n"
        "diff_ent = po0[po0['pred_entities_json'] != sc0['pred_entities_json']]\n"
        "print(f'Category disagreements (T=0.0): {len(diff_cat)} / {len(po0)}')\n"
        "print(f'Entity-list disagreements (T=0.0): {len(diff_ent)} / {len(po0)}')\n"
        "display(diff_cat)"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Live Video Tests (Runs Live Against Local Ollama)\n"
        "Demonstrates:\n"
        "1. Same dataset samples in **Prompt-Only** vs **Schema-Constrained (`format`)**\n"
        "2. Same dataset samples at **T = 0.0** vs **T = 1.0**\n"
        "3. **5 brand-new unseen articles** (not in dataset), including 1 tricky crossover sample expected to confuse the classifier."
    ))

    cells.append(nbf.v4.new_code_cell(
        "from scripts.live_tests_demo import run_live_tests\n"
        "run_live_tests()"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Defense Question Experiments (Sections A–G)\n"
        "Loads and displays the empirical results from `scripts/run_defense_experiments.py` (line-removal ablation, attention prompt-length latency, determinism at T=0, model comparison, Qwen2.5 tokenizer on `kitaplarımızdan`, prompt strategies, and TF-IDF/BoW baselines)."
    ))

    cells.append(nbf.v4.new_code_cell(
        "defense = json.loads(Path('results/defense_experiments.json').read_text(encoding='utf-8'))\n\n"
        "print('--- A1: Line Removal & Turkish Lowercasing ---')\n"
        "print(json.dumps(defense['A1_line_removal'], indent=2, ensure_ascii=False))\n\n"
        "print('\\n--- B2: Prompt Length vs Latency ---')\n"
        "display(pd.DataFrame(defense['B2_prompt_length_latency']))\n\n"
        "print('\\n--- C: Determinism & Sampling ---')\n"
        "print(json.dumps(defense['C_determinism_and_sampling'], indent=2, ensure_ascii=False))\n\n"
        "print('\\n--- E2: Qwen2.5-7B-Instruct Tokenizer on \"kitaplarımızdan\" ---')\n"
        "print('Tokens:', defense['E_tokenization']['decoded_pieces'])\n"
        "print('Token IDs:', defense['E_tokenization']['token_ids'])\n"
        "display(pd.DataFrame(defense['E_tokenization']['tr_vs_en_comparisons']))\n\n"
        "print('\\n--- D: Model Size Comparison (20 samples) & 7B Memory Math ---')\n"
        "display(pd.DataFrame(defense['D_models_and_quantization']['model_comparison_20_samples']))\n"
        "display(pd.DataFrame(defense['D_models_and_quantization']['7b_memory_calculation']))\n\n"
        "print('\\n--- F: Prompt Strategies (20 samples) ---')\n"
        "display(pd.DataFrame(defense['F_prompt_strategies']))\n\n"
        "print('\\n--- G: Classical ML Baselines (TF-IDF & BoW) ---')\n"
        "display(pd.DataFrame(defense['G_classical_baselines']).T)\n\n"
        "display(Image('results/figures/fig3_defense_comparisons.png'))"
    ))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }
    out_nb = ROOT / "project.ipynb"
    nbf.write(nb, str(out_nb))
    print(f"Wrote {out_nb}")


if __name__ == "__main__":
    main()
