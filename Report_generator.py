import pandas as pd
import numpy as np
from datetime import datetime
import plotly.io as pio
from typing import List


class ReportGenerator:
    def generate_html(self, df, ai_summary, figs, processor, mode="simple") -> str:  # Fix 1: typo 'generrate_html' → 'generate_html'
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        col_info = processor.get_column_info(df).to_html(index=False, classes="table", border=0)
        stats = df.describe(include="all").round(3).to_html(classes="table", border=0)

        chart_divs = ""
        for i, fig in enumerate(figs[:6]):
            try:
                div = pio.to_html(fig, full_html=False, include_plotlyjs=(i == 0))
                chart_divs += f'<div class="chart-wrap">{div}</div>'  # Fix 2: 'charts_divs' → 'chart_divs'
            except Exception:
                pass

        ai_html = (ai_summary
                   .replace("\n", "<br>")
                   .replace("**", "<strong>", 1)
                   .replace("**", "</strong>", 1))

        mode_label = "Non-Tech/Business Mode" if mode == "simple" else "Technical/Data Analyst Mode"
        mode_color = "#10b981" if mode == "simple" else "#7c3aed"

        tech_section = ""
        if mode == "tech":
            num_cols = df.select_dtypes(include=np.number).columns.tolist()  # Fix 3: '.coluns' → '.columns'
            if num_cols:
                sk_rows = "".join(
                    f"<tr><td>{c}</td><td>{df[c].skew():.3f}</td>"
                    f"<td>{df[c].kurtosis():.3f}</td>"
                    f"<td>{'Normal' if abs(df[c].skew()) < 0.5 else 'Non-normal'}</td></tr>"
                    for c in num_cols
                )
                tech_section = f"""
                <div class="section">
                  <div class="section-title">Skewness & Kurtosis</div>
                  <div class="table-wrap">
                    <table class="table">
                      <tr><th>Column</th><th>Skewness</th><th>Kurtosis</th><th>Distribution</th></tr>
                      {sk_rows}
                    </table>
                  </div>
                </div>"""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>DataMind Report-{now}</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{{--bg:#0a0a0f;--surface:#12121a;--surface2:#1a1a26;--accent:#7c3aed;--accent2:#06b6d4;--text:#e2e8f0;--muted:#64748b;--border:#1e1e2e;}}
  *{{box-sizing:border-box;margin:0;padding:0;}}
  body{{background:var(--bg);color:var(--text);font-family:'DM Sans',sans-serif;}}
  .header{{background:linear-gradient(135deg,#0f0823,#031220);border-bottom:1px solid var(--border);padding:2.5rem 3rem;}}
  .header h1{{font-family:'Space Mono',monospace;font-size:2rem;background:linear-gradient(135deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;}}
  .mode-badge{{display:inline-block;background:rgba(0,0,0,.3);border:1px solid {mode_color};border-radius:20px;padding:.3rem .8rem;font-size:.75rem;color:{mode_color};margin-top:.5rem;}}
  .container{{max-width:1200px;margin:0 auto;padding:2rem 3rem;}}
  .section{{margin:2.5rem 0;}}
  .section-title{{font-family:'Space Mono',monospace;font-size:.75rem;text-transform:uppercase;letter-spacing:.2em;color:var(--accent2);margin-bottom:1rem;padding-bottom:.5rem;border-bottom:1px solid var(--border);}}
  .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:1rem;}}
  .metric-card{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.2rem;position:relative;overflow:hidden;}}
  .metric-card::before{{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent),var(--accent2));}}
  .metric-label{{font-size:.7rem;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);}}
  .metric-value{{font-family:'Space Mono',monospace;font-size:1.8rem;font-weight:700;margin-top:.3rem;}}
  .ai-box{{background:var(--surface);border:1px solid var(--border);border-left:3px solid var(--accent);border-radius:0 12px 12px 0;padding:1.5rem;line-height:1.9;}}
  .chart-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:1.5rem;}}
  .chart-wrap{{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;}}
  .table-wrap{{overflow-x:auto;}}
  table.table{{width:100%;border-collapse:collapse;font-size:.85rem;}}
  table.table th{{background:var(--surface2);color:var(--muted);padding:.6rem 1rem;text-align:left;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;}}
  table.table td{{padding:.6rem 1rem;border-bottom:1px solid var(--border);}}
  table.table tr:last-child td{{border-bottom:none;}}
  .footer{{text-align:center;padding:2rem;color:var(--muted);font-size:.8rem;border-top:1px solid var(--border);margin-top:3rem;}}
</style>
</head>
<body>
<div class="header">
  <h1>🧠 DataMind AI Report</h1>
  <div style="color:var(--muted);font-size:.85rem;margin-top:.5rem;">Generated {now} · Ollama + Mistral · 100% Local</div>
  <div class="mode-badge">{mode_label}</div>
</div>
<div class="container">
  <div class="section">
    <div class="section-title">Dataset Overview</div>
    <div class="metrics">
      <div class="metric-card"><div class="metric-label">Total Rows</div><div class="metric-value">{len(df):,}</div></div>
      <div class="metric-card"><div class="metric-label">Columns</div><div class="metric-value">{len(df.columns)}</div></div>
      <div class="metric-card"><div class="metric-label">Numeric</div><div class="metric-value">{len(df.select_dtypes(include=np.number).columns)}</div></div>
      <div class="metric-card"><div class="metric-label">Missing %</div><div class="metric-value">{df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100:.1f}%</div></div>
      <div class="metric-card"><div class="metric-label">Duplicates</div><div class="metric-value">{df.duplicated().sum()}</div></div>
    </div>
  </div>
  <div class="section">
    <div class="section-title">{'🤖 AI Summary' if mode == 'simple' else '🔬 Technical AI Analysis'}</div>
    <div class="ai-box">{ai_html}</div>
  </div>
  <div class="section">
    <div class="section-title">Column Information</div>
    <div class="table-wrap">{col_info}</div>
  </div>
  {tech_section}
  <div class="section">
    <div class="section-title">{'📊 Key Charts' if mode == 'simple' else 'Statistical Visualizations'}</div>
    <div class="chart-grid">{chart_divs}</div>
  </div>
  <div class="section">
    <div class="section-title">{'Numbers Summary' if mode == 'simple' else 'Descriptive Statistics'}</div>
    <div class="table-wrap">{stats}</div>
  </div>
</div>
<div class="footer">DataMind AI Analyst · {mode_label} · No data sent to any external server</div>
</body></html>"""

    def generate_markdown(self, df, ai_summary, processor, mode="simple") -> str:
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        miss_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        col_info = processor.get_column_info(df).to_markdown(index=False)
        stats_md = df.describe().round(3).to_markdown()
        label = "Non Tech Mode" if mode == "simple" else "Technical Mode"

        skew_section = ""
        if mode == "tech" and num_cols:
            rows = "\n".join(
                f"| {c} | {df[c].skew():.3f} | {df[c].kurtosis():.3f} |"
                for c in num_cols
            )
            skew_section = f"""
## Skewness & Kurtosis

| Column | Skewness | Kurtosis |
|--------|----------|----------|
{rows}
"""

        # Fix 4: 'return' moved outside the if-block so it always executes
        return f"""# 🧠 DataMind AI Report
*{now} · Ollama + Mistral · {label}*

---

## Dataset Overview

| Metric | Value |
|--------|-------|
| Rows | {len(df):,} |
| Columns | {len(df.columns)} |
| Numeric Columns | {len(num_cols)} |
| Categorical Columns | {len(cat_cols)} |
| Missing Data | {miss_pct:.1f}% |
| Duplicate Rows | {df.duplicated().sum()} |

---

## {'💬 AI Summary' if mode == 'simple' else '🔬 Technical Analysis'}

{ai_summary}

---

## Column Information

{col_info}

---
{skew_section}
## {'Numbers Overview' if mode == 'simple' else 'Descriptive Statistics'}

{stats_md}

---
*DataMind AI Analyst · {label} · Local Ollama + Mistral*
"""