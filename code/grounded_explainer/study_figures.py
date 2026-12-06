"""Static thesis figure exports from the exact recorded metric rows."""
from __future__ import annotations
from html import escape


def render_figures(metrics, directory):
    # SVG is native vector output for later LaTeX conversion; no browser or remote renderer.
    # All absolute rates use a common zero-to-one scale. No invented uncertainty bars.
    labels = {"deterministic_template": "Deterministic", "sol_raw": "Sol: raw inputs", "sol_verified_gate": "Sol: grounded + gate",
              "dialogue_no_rag": "Luna: no RAG", "dialogue_verified_rag": "Luna: verified RAG", "dialogue_rag_analysis": "Luna: RAG + analysis"}
    rows = [r for r in metrics["summaries"] if r["subgroup"] == "all"]
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" viewBox="0 0 1000 490" role="img" aria-labelledby="title desc">',
            '<title id="title">Primary typed-fact accuracy by condition</title>',
            '<desc id="desc">Repetition zero only; 160 questions per condition when complete. Synthetic models, researcher label review pending. Not unrestricted prose correctness.</desc>',
            '<rect width="1000" height="490" fill="white"/>', '<g font-family="Arial,sans-serif" fill="#132b45">',
            '<text x="32" y="35" font-size="23">Primary typed-fact accuracy</text>',
            '<text x="32" y="61" font-size="14">One pass · 20 synthetic LP/MILP models · preliminary automatic reference labels</text>']
    for tick in range(6):
        x = 290 + tick * 110
        body += [f'<line x1="{x}" y1="95" x2="{x}" y2="390" stroke="#dddddd"/>', f'<text x="{x}" y="416" text-anchor="middle" font-size="14">{tick * 20}%</text>']
    for i, row in enumerate(rows):
        y = 110 + i * 46; value = row["accuracy"]
        body += [f'<text x="273" y="{y+18}" text-anchor="end" font-size="16">{escape(labels[row["condition"]])}</text>',
                 f'<rect x="290" y="{y}" width="{550*value:.3f}" height="27" fill="#285c7e"/>',
                 f'<text x="{300+550*value:.3f}" y="{y+19}" font-size="15">{value:.1%} (n={row["n_question_executions"]})</text>']
    body += ['<text x="32" y="455" font-size="13">Source: metrics.json / summaries, subgroup=all. Model-level paired intervals are reported separately.</text>', '</g></svg>']
    (directory / "primary_accuracy.svg").write_text("\n".join(body), encoding="utf-8")
    paired = metrics["paired_comparisons"]
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="350" viewBox="0 0 1100 350" role="img">',
            '<title>Paired model-level accuracy differences and 95 percent bootstrap intervals</title>', '<rect width="1100" height="350" fill="white"/>',
            '<g font-family="Arial,sans-serif" fill="#132b45">', '<text x="25" y="35" font-size="22">Paired accuracy differences</text>',
            '<text x="25" y="59" font-size="14">Stratified model bootstrap · 2,000 resamples · exploratory contrasts · not prose-faithfulness intervals</text>']
    # Common -100 to +100 percentage-point axis; zero is always visible.
    for tick in [-1, -.5, 0, .5, 1]:
        x = 730 + tick * 280
        body += [f'<line x1="{x}" y1="85" x2="{x}" y2="265" stroke="{"#132b45" if tick == 0 else "#dddddd"}"/>',
                 f'<text x="{x}" y="290" text-anchor="middle" font-size="14">{tick*100:+.0f} pp</text>']
    for i, row in enumerate(paired):
        y = 115 + i * 60; lo, hi = row["bootstrap_95_percent_ci"]; point = row["mean_accuracy_difference"]
        label = labels[row["treatment"]] + " − " + labels[row["control"]]
        body += [f'<text x="430" y="{y+5}" text-anchor="end" font-size="14">{escape(label)}</text>',
                 f'<line x1="{730+280*lo}" x2="{730+280*hi}" y1="{y}" y2="{y}" stroke="#285c7e" stroke-width="3"/>',
                 f'<circle cx="{730+280*point}" cy="{y}" r="5" fill="#285c7e"/>']
    body += ['<text x="25" y="330" font-size="12">Source: metrics.json / paired_comparisons. Unit: model, not question or repetition. Synthetic-case generalization is limited.</text>', '</g></svg>']
    (directory / "paired_differences.svg").write_text("\n".join(body), encoding="utf-8")
