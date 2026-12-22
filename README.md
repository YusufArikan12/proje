# Structured Information Extraction from Turkish News Using Local LLMs (Ollama)

A reproducible local-LLM engineering project comparing **Prompt-Only** vs **Schema-Constrained (`format`)** JSON generation for Turkish news classification and named entity extraction.

## Reproducibility Specifications
- **Primary Model**: `qwen2.5:7b` (`qwen2` architecture, `7.6B` parameters)
- **Quantization Level**: `Q4_K_M` (`4.7 GB` on disk / ~`4.36 GiB`)
- **Ollama Version**: `0.40.12`
- **Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB VRAM)
- **Generation Parameters**:
  - `temperature`: `0.0` and `1.0`
  - `seed`: `42`
  - `num_ctx`: `2048`
- **Cloud APIs**: None (100% local inference via Ollama).

## Repository Structure
```text
proje/
├── README.md
├── requirements.txt
├── project.ipynb                    # Main end-to-end executed Jupyter Notebook
├── report.pdf                       # Technical report (max 4 pages)
├── DEFENSE_QA_GUIDE.md              # Notes for video presentation & Week 15 oral exam
├── presentation.html                # Interactive presentation slides
├── output/
│   └── pdf/
│       ├── video_presentation_plan_en_tr.pdf # English script with Turkish recording cues
│       └── defense_all_questions_en_tr.pdf   # A–G defense Q&A with Turkish explanations
├── src/
│   └── utils.py                     # Prompting, Ollama calls, JSON cleaning, Turkish matching, evaluation
├── scripts/
│   ├── prepare_data.py              # Samples train (500), dev (15), test (120) from batubayk/TR-News
│   ├── annotate_gold.py             # Attaches & verifies manual gold entity labels (280 entities)
│   ├── run_experiments.py           # Runs 120-sample x 2 settings x 2 temperatures benchmark
│   ├── run_defense_experiments.py   # Runs empirical experiments for Defense Questions A-G
│   ├── live_tests_demo.py           # Live video demo (settings, temperatures, 5 unseen samples)
│   ├── video_defense_demo.py        # Fast empirical proofs for selected defense questions
│   ├── generate_charts.py           # Generates matplotlib/seaborn charts for notebook & report
│   └── generate_report.py           # Builds report.pdf (<= 4 pages) from real experimental results
├── data/
│   ├── README.md                    # Annotation rules & Turkish matching specification
│   ├── tr_news_train_500.csv
│   ├── tr_news_dev_15.csv
│   ├── tr_news_dev_15_gold.csv
│   ├── tr_news_test_120.csv
│   └── tr_news_test_120_gold.csv
└── results/
    ├── reproducibility.json
    ├── main_predictions.csv
    ├── summary_metrics.csv
    ├── defense_experiments.json
    └── figures/
```

## Quick Start
```powershell
# Terminal 1: start Ollama if it is not already running
ollama serve
```

In a second terminal, from the project folder:

```powershell
# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Pull the model (Ollama must be running)
ollama pull qwen2.5:7b

# 4. Run main 120-sample evaluation (prompt-only vs schema-constrained, T=0.0 & T=1.0)
python scripts/run_experiments.py

# 5. Run empirical defense experiments (A-G)
python scripts/run_defense_experiments.py

# 6. Run live demo (for video presentation)
python scripts/live_tests_demo.py
```

The `.venv` directory is intentionally not included in the repository; create it with the commands above. If Ollama is already running as a background service, skip the first-terminal command.
