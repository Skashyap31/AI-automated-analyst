import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import List, Optional
import json, re

PBI_BLUE   = "#118DFF"
PBI_YELLOW = "#F2C811"
PBI_GREEN  = "#12B886"
PBI_RED    = "#E8473F"
PBI_PURPLE = "#7B5EA7"
PBI_ORANGE = "#F7941D"
PBI_TEAL   = "#01B8AA"

PBI_COLORS = [PBI_BLUE, PBI_TEAL, PBI_GREEN, PBI_YELLOW,
              PBI_ORANGE, PBI_RED, PBI_PURPLE,
              "#5F6B6D", "#8AD4EB", "#FE9666"]

BG          = "rgba(18,18,26,0)"
PAPER       = "rgba(18,18,26,0)"
GRID_COLOR  = "rgba(255,255,255,0.055)"
FONT_FAMILY = "Segoe UI, DM Sans, sans-serif"

BASE = dict(
    plot_bgcolor  = BG,
    paper_bgcolor = PAPER,
    font          = dict(family=FONT_FAMILY, color="#c9d1d9", size=12),
    margin        = dict(l=52, r=24, t=54, b=46),
    legend        = dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    hoverlabel    = dict(bgcolor="#1e1e2e", font_size=12,
                         font_family=FONT_FAMILY, bordercolor="#333"),
    xaxis = dict(gridcolor=GRID_COLOR, linecolor="#2a2a3a",
                 tickfont=dict(size=11), zeroline=False),
    yaxis = dict(gridcolor=GRID_COLOR, linecolor="#2a2a3a",
                 tickfont=dict(size=11), zeroline=False),
    colorway = PBI_COLORS,
)


def _style(fig, title="", height=340):
    layout = {**BASE, "height": height}
    if title:
        layout["title"] = dict(
            text=title, font=dict(size=13, color="#e2e8f0", family=FONT_FAMILY),
            x=0.01, xanchor="left", pad=dict(l=4, t=4))
    fig.update_layout(**layout)
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    return fig


class ChartGenerator:

    # ── KPI cards ─────────────────────────────────────────────────────────────
    def kpi_cards(self, df: pd.DataFrame) -> List[dict]:
        num  = df.select_dtypes(include=np.number).columns.tolist()
        cat  = df.select_dtypes(include=["object", "category"]).columns.tolist()
        date = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        miss_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        cards = [
            {"icon": "📄", "label": "Total Records", "value": f"{len(df):,}", "sub": f"{len(df.columns)} columns"},
            {"icon": "🔢", "label": "Numeric Fields", "value": str(len(num)), "sub": "measurable values"},
            {"icon": "🔤", "label": "Category Fields", "value": str(len(cat)), "sub": "text / labels"},
            {"icon": "📅", "label": "Date Fields", "value": str(len(date)), "sub": "time series"},
            {"icon": "⚠️", "label": "Missing %", "value": f"{miss_pct:.1f}%", "sub": "across all cells"},
        ]
        if num:
            c = num[0]
            cards.append({"icon": "📊", "label": f"Avg {c}",
                          "value": f"{df[c].mean():.3g}",
                          "sub": f"σ = {df[c].std():.3g}"})
        if num:
            c = num[0]
            cards.append({"icon": "📈", "label": f"Max {c}",
                          "value": f"{df[c].max():.3g}", "sub": f"min {df[c].min():.3g}"})
        return cards[:6]

    def histogram(self, df, col, color=None, log_x=False, log_y=False):
        fig = px.histogram(df, x=col, color=color, nbins=40,
                           color_discrete_sequence=PBI_COLORS,
                           marginal="box", log_x=log_x, log_y=log_y,
                           opacity=0.88)
        fig.update_traces(marker_color=PBI_BLUE, selector=dict(type="histogram"))
        fig.update_layout(bargap=0.04)
        return _style(fig, f"Distribution  ·  {col}")

    def box(self, df, x, y=None, color=None):
        if y and y in df.columns:
            fig = px.box(df, x=x, y=y, color=color,
                         color_discrete_sequence=PBI_COLORS,
                         notched=True, points="outliers")
        else:
            num = df.select_dtypes(include=np.number).columns[:8]
            fig = px.box(df[num], color_discrete_sequence=PBI_COLORS,
                         notched=True, points="outliers")
        return _style(fig, f"Box Plot  ·  {y or 'Numeric Columns'}")

    def scatter(self, df, x, y, color=None, size=None, log_x=False, log_y=False):
        sample = df.sample(min(3000, len(df)), random_state=42)
        fig = px.scatter(sample, x=x, y=y, color=color, size=size,
                         color_discrete_sequence=PBI_COLORS,
                         trendline="ols", opacity=0.70,
                         log_x=log_x, log_y=log_y,
                         hover_data=list(df.columns[:6]))
        fig.update_traces(marker=dict(size=6, line=dict(width=0)))
        return _style(fig, f"Scatter  ·  {y} vs {x}")

    def violin(self, df, x, y=None, color=None):
        if y and y in df.columns:
            fig = px.violin(df, x=x, y=y, color=color, box=True,
                            color_discrete_sequence=PBI_COLORS, points="outliers")
        else:
            num = df.select_dtypes(include=np.number).columns[:6]
            fig = px.violin(df[num], box=True, color_discrete_sequence=PBI_COLORS)
        return _style(fig, f"Violin  ·  {y or 'Numeric Columns'}")

    def heatmap(self, df):
        num = df.select_dtypes(include=np.number)
        if len(num.columns) < 2:
            return None
        corr = num.corr().round(2)
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,  # Fix 1: 'corr.columns' → 'corr.index' for y-axis
            colorscale=[[0, "#E8473F"], [0.5, "#1e1e2e"], [1, "#118DFF"]],
            zmin=-1, zmax=1,
            text=corr.values, texttemplate="%{text:.2f}",
            hoverongaps=False,
        ))
        fig.update_layout(height=420, **{**BASE,
            "title": dict(text="Correlation Matrix", font=dict(size=13, color="#e2e8f0"),
                          x=0.01, xanchor="left")})
        return fig

    def pair_plot(self, df):
        num = df.select_dtypes(include=np.number).columns[:5]
        if len(num) < 2:
            return None
        sample = df[num].sample(min(500, len(df)), random_state=42)
        fig = px.scatter_matrix(sample, dimensions=num, color_discrete_sequence=PBI_COLORS)
        fig.update_traces(diagonal_visible=False, marker=dict(size=3, opacity=0.6))
        return _style(fig, "Scatter Matrix", height=500)

    def bar(self, df, x, y=None, orientation="v", top_n=20):
        if y and y in df.columns:
            grp = (df.groupby(x)[y].mean().reset_index()
                   .sort_values(y, ascending=(orientation == "h")).tail(top_n))
            if orientation == "h":
                fig = px.bar(grp, y=x, x=y, orientation="h",
                             color_discrete_sequence=PBI_COLORS)
                fig.update_traces(text=grp[y].round(2), textposition="outside",
                                  marker_color=PBI_BLUE)
            else:
                fig = px.bar(grp, x=x, y=y, color_discrete_sequence=PBI_COLORS, text_auto=".3s")
        else:
            vc = df[x].value_counts().head(top_n)
            if orientation == "h":
                fig = go.Figure(go.Bar(
                    y=vc.index.astype(str).tolist(),
                    x=vc.values.tolist(),
                    orientation="h",
                    marker_color=PBI_COLORS[:len(vc)],
                    text=vc.values, textposition="outside",
                ))
            else:
                fig = go.Figure(go.Bar(
                    x=vc.index.astype(str).tolist(),
                    y=vc.values.tolist(),
                    marker_color=PBI_COLORS[:len(vc)],
                    text=vc.values, textposition="outside",
                ))
        fig.update_layout(bargap=0.22)
        return _style(fig, f"Bar  ·  {y or 'Count'} by {x}")

    def pie(self, df, col, top_n=10):
        vc = df[col].value_counts().head(top_n)
        fig = px.pie(values=vc.values, names=vc.index.astype(str),
                     color_discrete_sequence=PBI_COLORS, hole=0.44)
        fig.update_traces(textposition="outside", textinfo="percent+label",
                          pull=[0.03] * len(vc))
        return _style(fig, f"Donut  ·  {col}", height=360)

    def treemap(self, df, path_col, value_col=None):
        if value_col and value_col in df.columns:
            grp = df.groupby(path_col)[value_col].sum().reset_index()
        else:
            grp = df[path_col].value_counts().reset_index()
            grp.columns = [path_col, "Count"]
            value_col = "Count"
        grp = grp.head(25)
        fig = px.treemap(grp, path=[path_col], values=value_col,
                         color=value_col,
                         color_continuous_scale=[[0, "#1e1e2e"], [0.5, PBI_TEAL], [1, PBI_BLUE]])
        fig.update_traces(textinfo="label+value+percent root")
        return _style(fig, f"Treemap  ·  {path_col}", height=360)

    def lollipop(self, df, cat_col, num_col, top_n=15):
        if num_col and num_col in df.columns:
            grp = df.groupby(cat_col)[num_col].mean().reset_index()
        else:
            grp = df[cat_col].value_counts().reset_index()
            grp.columns = [cat_col, "Count"]
            num_col = "Count"
        grp = grp.sort_values(num_col, ascending=True).tail(top_n)
        labels = grp[cat_col].astype(str).tolist()
        values = grp[num_col].tolist()

        fig = go.Figure()
        for i, (lbl, val) in enumerate(zip(labels, values)):
            fig.add_shape(type="line", x0=0, x1=val, y0=i, y1=i,
                          line=dict(color="#333", width=2))
        fig.add_trace(go.Scatter(
            x=values, y=list(range(len(labels))),
            mode="markers",
            marker=dict(
                # Fix 2: cycle PBI_COLORS to always match number of data points
                color=[PBI_COLORS[i % len(PBI_COLORS)] for i in range(len(values))],
                size=12,
                line=dict(width=1.5, color="white")
            ),
            text=[f"{v:.3g}" for v in values],
            textposition="middle right",
            hovertext=labels,
        ))
        fig.update_layout(
            yaxis=dict(tickvals=list(range(len(labels))), ticktext=labels,
                       gridcolor=GRID_COLOR),
        )
        return _style(fig, f"Ranking  ·  {num_col} by {cat_col}",
                      height=max(300, top_n * 28))

    def stacked_bar(self, df, x_col, stack_col, num_col=None):
        if num_col and num_col in df.columns:
            grp = df.groupby([x_col, stack_col])[num_col].sum().reset_index()
            fig = px.bar(grp, x=x_col, y=num_col, color=stack_col,
                         barmode="stack", color_discrete_sequence=PBI_COLORS)
        else:
            ct = df.groupby([x_col, stack_col]).size().reset_index(name="Count")
            fig = px.bar(ct, x=x_col, y="Count", color=stack_col,
                         barmode="stack", color_discrete_sequence=PBI_COLORS)
        fig.update_layout(bargap=0.2)
        return _style(fig, f"Stacked Bar  ·  {x_col} × {stack_col}")

    def grouped_bar(self, df, x_col, group_col, num_col=None):
        if num_col and num_col in df.columns:
            grp = df.groupby([x_col, group_col])[num_col].mean().reset_index()
            fig = px.bar(grp, x=x_col, y=num_col, color=group_col,
                         barmode="group", color_discrete_sequence=PBI_COLORS)
        else:
            ct = df.groupby([x_col, group_col]).size().reset_index(name="Count")
            fig = px.bar(ct, x=x_col, y="Count", color=group_col,
                         barmode="group", color_discrete_sequence=PBI_COLORS)
        fig.update_layout(bargap=0.2, bargroupgap=0.08)
        return _style(fig, f"Grouped Bar  ·  {x_col} × {group_col}")

    def waterfall(self, df, cat_col, num_col):
        grp = df.groupby(cat_col)[num_col].sum().reset_index().head(12)
        vals = grp[num_col].tolist()
        fig = go.Figure(go.Waterfall(
            x=grp[cat_col].astype(str).tolist(), y=vals,
            measure=["relative"] * len(vals),
            connector={"line": {"color": "#444"}},
            decreasing={"marker": {"color": PBI_RED}},
            increasing={"marker": {"color": PBI_GREEN}},
            totals={"marker": {"color": PBI_BLUE}},
        ))
        return _style(fig, f"Waterfall  ·  {num_col} by {cat_col}")

    def funnel(self, df, cat_col, num_col):
        grp = df.groupby(cat_col)[num_col].sum().reset_index()
        grp = grp.sort_values(num_col, ascending=False).head(8)
        fig = px.funnel(grp, y=cat_col, x=num_col, color_discrete_sequence=PBI_COLORS)
        return _style(fig, f"Funnel  ·  {num_col} by {cat_col}", height=360)

    def time_series(self, df, date_col, num_col, freq="auto"):
        dfc = df[[date_col, num_col]].dropna().copy()
        dfc[date_col] = pd.to_datetime(dfc[date_col])
        dfc = dfc.sort_values(date_col)
        if freq == "auto":
            span = (dfc[date_col].max() - dfc[date_col].min()).days
            freq = "D" if span <= 90 else "W" if span <= 730 else "ME"
        try:
            dfc = dfc.resample(freq, on=date_col)[num_col].mean().reset_index()
        except Exception:
            pass

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dfc[date_col], y=dfc[num_col],
            mode="lines", name=num_col,
            line=dict(color=PBI_BLUE, width=2.5),
            fill="tozeroy", fillcolor="rgba(17,141,255,0.09)",
        ))
        if len(dfc) >= 7:
            dfc["ma"] = dfc[num_col].rolling(7, min_periods=1).mean()
            fig.add_trace(go.Scatter(
                x=dfc[date_col], y=dfc["ma"],
                mode="lines", name="7-period MA",
                line=dict(color=PBI_YELLOW, width=1.5, dash="dot"),
            ))
        layout_extra = {
            **BASE, "height": 360,
            "title": dict(text=f"Time Series  ·  {num_col}", font=dict(size=13, color="#e2e8f0"), x=0.01),
            "xaxis": {**BASE["xaxis"],
                      "rangeselector": dict(
                          bgcolor="#1e1e2e", activecolor=PBI_BLUE,
                          font=dict(color="#e2e8f0", size=10),
                          buttons=[
                              dict(count=7,  label="7D",  step="day",   stepmode="backward"),
                              dict(count=1,  label="1M",  step="month", stepmode="backward"),
                              dict(count=3,  label="3M",  step="month", stepmode="backward"),
                              dict(count=1,  label="1Y",  step="year",  stepmode="backward"),
                              dict(step="all", label="All"),
                          ]),
                      "rangeslider": dict(visible=True, bgcolor="#12121a", thickness=0.05),
                      "type": "date"},
        }
        fig.update_layout(**layout_extra)
        return fig

    def line(self, df, x, y, color=None):
        sorted_df = df.sort_values(x)
        fig = px.line(sorted_df, x=x, y=y, color=color,
                      color_discrete_sequence=PBI_COLORS,
                      markers=len(df) <= 100)
        fig.update_traces(line=dict(width=2.5))
        return _style(fig, f"Line  ·  {y} over {x}")

    def yoy_bar(self, df, date_col, num_col):
        dfc = df[[date_col, num_col]].dropna().copy()
        dfc[date_col] = pd.to_datetime(dfc[date_col])
        dfc["year"]    = dfc[date_col].dt.year
        dfc["month"]   = dfc[date_col].dt.strftime("%b")
        dfc["month_n"] = dfc[date_col].dt.month
        grp = dfc.groupby(["year", "month", "month_n"])[num_col].sum().reset_index().sort_values("month_n")
        fig = px.bar(grp, x="month", y=num_col, color="year",
                     barmode="group", color_discrete_sequence=PBI_COLORS,
                     category_orders={"month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]})
        fig.update_layout(bargap=0.18, bargroupgap=0.05)
        return _style(fig, f"Year-over-Year  ·  {num_col}")

    def calendar_heatmap(self, df, date_col, num_col):
        dfc = df[[date_col, num_col]].dropna().copy()
        dfc[date_col] = pd.to_datetime(dfc[date_col])
        dfc["dow"]  = dfc[date_col].dt.day_name()
        col_dim     = dfc[date_col].dt.hour if dfc[date_col].dt.hour.nunique() > 2 else dfc[date_col].dt.month
        dfc["dim"]  = col_dim
        piv = dfc.pivot_table(index="dow", columns="dim", values=num_col, aggfunc="mean")
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        piv = piv.reindex([d for d in days if d in piv.index])
        fig = go.Figure(go.Heatmap(
            z=piv.values, x=[str(c) for c in piv.columns], y=piv.index.tolist(),
            colorscale=[[0, "#1e1e2e"], [0.5, PBI_TEAL], [1, PBI_YELLOW]],
            hoverongaps=False,
        ))
        return _style(fig, f"Calendar Heatmap  ·  {num_col}", height=280)

    def overview_charts(self, df) -> List[go.Figure]:
        num   = df.select_dtypes(include=np.number).columns.tolist()
        cat   = [c for c in df.select_dtypes(include=["object", "category"]).columns
                 if df[c].nunique() <= 40]
        dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        figs  = []

        for dc in dates[:1]:
            if num:
                figs.append(self.time_series(df, dc, num[0]))
            if num and df[dc].dt.year.nunique() > 1:
                figs.append(self.yoy_bar(df, dc, num[0]))

        for c in num[:2]:
            figs.append(self.histogram(df, c))
        if len(num) >= 2:
            figs.append(self.scatter(df, num[0], num[1], color=cat[0] if cat else None))
        if len(num) >= 2:
            figs.append(self.heatmap(df))

        for c in cat[:1]:
            figs.append(self.bar(df, c, num[0] if num else None, orientation="h"))
        for c in cat[1:2]:
            figs.append(self.pie(df, c))

        if cat and num:
            figs.append(self.box(df, cat[0], num[0]))
        if len(cat) >= 2 and num:
            figs.append(self.stacked_bar(df, cat[0], cat[1], num[0]))
        if cat and num:
            figs.append(self.lollipop(df, cat[0], num[0]))

        return [f for f in figs if f is not None][:10]

    def auto_chart(self, df, ollama_client) -> Optional[go.Figure]:
        num   = df.select_dtypes(include=np.number).columns.tolist()
        cat   = [c for c in df.select_dtypes(include=["object", "category"]).columns
                 if df[c].nunique() <= 40]
        dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

        prompt = f"""Dataset:
- Numeric columns: {num[:8]}
- Categorical columns: {cat[:8]}
- Date columns: {dates[:3]}
- Rows: {len(df)}

Reply ONLY with valid JSON (no other text):
{{"chart":"scatter","x":"col_a","y":"col_b","color":null}}

chart must be one of: histogram, scatter, bar, line, heatmap, violin, pie, treemap, waterfall, lollipop, time_series
Pick the most insightful chart for this data."""

        resp = ollama_client.chat(prompt)
        try:
            m = re.search(r"\{.*?\}", resp, re.DOTALL)
            if m:
                spec  = json.loads(m.group())
                ct    = spec.get("chart", "histogram")
                x     = spec.get("x") or (num[0] if num else (cat[0] if cat else None))
                y     = spec.get("y") or (num[1] if len(num) > 1 else None)
                color = spec.get("color") if spec.get("color") in df.columns else None
                if ct == "histogram"   and x:          return self.histogram(df, x, color)
                if ct == "scatter"     and x and y:    return self.scatter(df, x, y, color)
                if ct == "bar"         and x:          return self.bar(df, x, y)
                if ct == "lollipop"    and x:          return self.lollipop(df, x, y)
                if ct == "line"        and x and y:    return self.line(df, x, y)
                if ct == "time_series" and x and y:    return self.time_series(df, x, y)
                if ct == "heatmap":                    return self.heatmap(df)
                if ct == "violin"      and x:          return self.violin(df, x, y)
                if ct == "pie"         and x:          return self.pie(df, x)
                if ct == "treemap"     and x:          return self.treemap(df, x, y)
                if ct == "waterfall"   and x and y:    return self.waterfall(df, x, y)
        except Exception:
            pass

        if dates and num: return self.time_series(df, dates[0], num[0])
        if num:           return self.histogram(df, num[0])
        if cat:           return self.bar(df, cat[0])
        return None