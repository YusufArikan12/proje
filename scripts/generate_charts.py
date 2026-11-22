"""Generate publication-quality charts from experimental results for the notebook and PDF report."""

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    results_dir = ROOT / "results"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", palette="colorblind")
    summary = pd.read_csv(results_dir / "summary_metrics.csv")
    summary["label"] = summary["setting"] + "\n(T=" + summary["temperature"].astype(str) + ")"

    # Figure 1: Format Validity Rates (Raw JSON vs Cleaned JSON vs Schema Valid)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    melted = summary.melt(
        id_vars=["label"],
        value_vars=["raw_json_rate", "clean_json_rate", "schema_valid_rate"],
        var_name="Metric",
        value_name="Rate",
    )
    melted["Metric"] = melted["Metric"].map({
        "raw_json_rate": "Raw JSON Parse",
        "clean_json_rate": "After Cleaning Parse",
        "schema_valid_rate": "Schema Valid",
    })
    melted["RatePct"] = melted["Rate"] * 100.0
    sns.barplot(data=melted, x="label", y="RatePct", hue="Metric", ax=ax)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success Rate (%)")
    ax.set_xlabel("")
    ax.set_title("Format & Schema Compliance (n = 120 Turkish News Articles)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_format_validity.png", dpi=200)
    plt.close(fig)

    # Figure 2: Task Accuracy (Classification Acc, Macro-F1, Entity Exact F1, Entity Partial F1)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    melted2 = summary.melt(
        id_vars=["label"],
        value_vars=["cls_accuracy", "cls_macro_f1", "entity_exact_f1", "entity_partial_f1"],
        var_name="Metric",
        value_name="Score",
    )
    melted2["Metric"] = melted2["Metric"].map({
        "cls_accuracy": "Classification Acc",
        "cls_macro_f1": "Classification Macro-F1",
        "entity_exact_f1": "Entity Exact F1",
        "entity_partial_f1": "Entity Partial F1",
    })
    melted2["ScorePct"] = melted2["Score"] * 100.0
    sns.barplot(data=melted2, x="label", y="ScorePct", hue="Metric", ax=ax)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_xlabel("")
    ax.set_title("Downstream Task Performance: Prompt-Only vs Schema-Constrained")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_task_performance.png", dpi=200)
    plt.close(fig)

    # Figure 3: Prompt Length vs Latency & LLM vs Classical Baselines (if defense_experiments.json exists)
    def_path = results_dir / "defense_experiments.json"
    if def_path.exists():
        defense = json.loads(def_path.read_text(encoding="utf-8"))
        b2 = pd.DataFrame(defense["B2_prompt_length_latency"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))

        ax1.plot(b2["avg_prompt_tokens"], b2["avg_elapsed_s"], marker="o", linewidth=2, color="#1f77b4")
        for _, r in b2.iterrows():
            ax1.annotate(f"{int(r['shots'])}-shot\n({r['avg_elapsed_s']:.2f}s)",
                         (r["avg_prompt_tokens"], r["avg_elapsed_s"]),
                         textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax1.set_xlabel("Average Prompt Tokens (prompt_eval_count)")
        ax1.set_ylabel("Avg Response Time (s)")
        ax1.set_title("Prompt Length vs Latency (B2)")
        ax1.set_ylim(0, max(b2["avg_elapsed_s"]) * 1.35)

        g_data = defense["G_classical_baselines"]
        sc_t0 = summary[(summary["setting"] == "schema-constrained") & (summary["temperature"] == 0.0)].iloc[0]
        comp_rows = [
            {"Method": "TF-IDF\n(10 labels)", "Acc": g_data["TF-IDF (10 labeled examples: 2/class) + LogisticRegression"]["accuracy"] * 100},
            {"Method": "BoW\n(500 train)", "Acc": g_data["BoW / CountVectorizer (500 train) + LogisticRegression"]["accuracy"] * 100},
            {"Method": "TF-IDF\n(500 train)", "Acc": g_data["TF-IDF (500 train) + LogisticRegression"]["accuracy"] * 100},
            {"Method": "Qwen2.5-7B\n(0-shot)", "Acc": sc_t0["cls_accuracy"] * 100},
        ]
        comp_df = pd.DataFrame(comp_rows)
        sns.barplot(data=comp_df, x="Method", y="Acc", ax=ax2, color="#2ca02c")
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("Test Accuracy (%)")
        ax2.set_xlabel("")
        ax2.set_title("LLM vs Classical Baselines (G1-G3)")
        for container in ax2.containers:
            ax2.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)

        plt.tight_layout()
        plt.savefig(fig_dir / "fig3_defense_comparisons.png", dpi=200)
        plt.close(fig)

    print("Charts generated in", fig_dir)


if __name__ == "__main__":
    main()
