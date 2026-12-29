"""results/answers.jsonl -> summary tables (CSV) and charts (PNG). Makes no API calls.
Run: python analyze.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src import config as C

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
TYPES = ["simple", "multi_step", "calculation", "unanswerable"]


def load() -> pd.DataFrame:
    return pd.read_json(C.RESULTS / "answers.jsonl", lines=True, encoding="utf-8")


def summary(df):
    """One row per architecture: the main comparison table."""
    df = df.assign(tokens=df.in_tokens + df.out_tokens)
    g = df.groupby("arch")
    return pd.DataFrame({
        "correct_%": (g.correct.mean() * 100).round(1),
        "grounded_%": (g.grounded.apply(lambda s: s.dropna().astype(float).mean()) * 100).round(1),
        "latency_mean_s": g.latency_s.mean().round(2),
        "latency_median_s": g.latency_s.median().round(2),
        "tokens_per_q": g.tokens.mean().round(0).astype(int),
        "llm_calls_per_q": g.llm_calls.mean().round(2),
        "failures": g.failure.apply(lambda s: int((s.fillna("") != "").sum()))})


def by_type(df):
    t = df.pivot_table(index="arch", columns="type", values="correct", aggfunc="mean") * 100
    return t.reindex(columns=[c for c in TYPES if c in t]).round(1)


def failures(df):
    bad = df[df.failure.fillna("") != ""]
    return bad.pivot_table(index="arch", columns="failure", values="qid", aggfunc="count", fill_value=0)


def charts(df, s, t):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    names = [a[0] + "\n" + a[2:].replace(" + ", " +\n") for a in s.index]
    for a, col, title in zip(ax, ["correct_%", "tokens_per_q", "latency_mean_s"],
                             ["Correctness (%)", "Tokens per question", "Mean LLM latency (s)"]):
        bars = a.bar(names, s[col], color=COLORS)
        a.bar_label(bars, fmt="{:,.4g}" if col != "tokens_per_q" else "{:,.0f}", fontsize=8)
        a.set_title(title, fontsize=10)
        a.tick_params(labelsize=7)
        a.margins(y=0.15)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(C.RESULTS / "chart_overview.png", dpi=200); plt.close(fig)

    ax = t.T.plot.bar(figsize=(8, 3.2), color=COLORS, width=0.8, rot=0)
    ax.set_ylabel("Correct (%)"); ax.set_xlabel(""); ax.set_ylim(0, 105)
    ax.legend(title="", fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout(); ax.figure.savefig(C.RESULTS / "chart_by_type.png", dpi=200); plt.close(ax.figure)


def main():
    df = load()
    s, t, f = summary(df), by_type(df), failures(df)
    s.to_csv(C.RESULTS / "summary.csv"); t.to_csv(C.RESULTS / "by_type.csv"); f.to_csv(C.RESULTS / "failures.csv")
    df[["qid", "type", "arch", "question", "reference", "answer", "correct", "grounded", "failure", "reason"]
       ].to_csv(C.RESULTS / "review.csv", index=False, encoding="utf-8-sig")
    charts(df, s, t)
    print("\n=== Summary ===\n", s.to_string(), "\n\n=== Correct % by question type ===\n", t.to_string(),
          "\n\n=== Failure types ===\n", f.to_string() if len(f) else "none")


if __name__ == "__main__":
    main()
