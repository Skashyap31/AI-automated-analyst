import pandas as pd
import numpy as np
import io
from typing import Tuple, List, Optional


class DataProcessor:

    # ── Loading ───────────────────────────────────────────────────────────────
    def load_file(self, uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        name = uploaded_file.name.lower()
        try:
            if name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            elif name.endswith((".xlsx", ".xls")):
                df = pd.read_excel(uploaded_file)
            elif name.endswith(".json"):
                content = uploaded_file.read()
                df = pd.read_json(io.BytesIO(content))
            else:
                return None, "Unsupported file type."

            for col in df.columns:
                if df[col].dtype == object:
                    try:
                        parsed = pd.to_datetime(df[col], infer_datetime_format=True)
                        if parsed.notna().sum() / len(df) > 0.8:
                            df[col] = parsed
                    except Exception:
                        pass
            return df, None
        except Exception as e:
            return None, f"Failed to load file: {str(e)}"

    # ── Column info (simple) ──────────────────────────────────────────────────
    def get_column_info(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col in df.columns:
            dtype  = str(df[col].dtype)
            miss   = df[col].isnull().sum()
            pct    = miss / len(df) * 100
            unique = df[col].nunique()
            if df[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                sample = f"min={df[col].min():.2g}, max={df[col].max():.2g}, mean={df[col].mean():.2g}"
            else:
                top = df[col].value_counts().index[:3].tolist()
                sample = ", ".join(str(x) for x in top)
            rows.append({"Column": col, "Type": dtype, "Missing": miss,
                         "Missing %": f"{pct:.1f}%", "Unique": unique, "Sample / Range": sample})
        return pd.DataFrame(rows)

    # ── Column info (tech — extended diagnostics) ─────────────────────────────
    def get_column_info_tech(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col in df.columns:
            s     = df[col]
            dtype = str(s.dtype)
            miss  = s.isnull().sum()
            pct   = miss / len(df) * 100
            uniq  = s.nunique()
            card  = f"{uniq} ({uniq/len(df)*100:.1f}%)"

            issues = []
            if pct > 0:   issues.append(f"{pct:.1f}% NaN")
            if pct > 50:  issues.append("HIGH MISSING")
            if dtype == "object":
                try:
                    # Fix 1: added errors="coerce" so the check works reliably
                    # across all sampled values instead of raising on first non-numeric
                    converted = pd.to_numeric(s.dropna().head(100), errors="coerce")
                    if converted.notna().sum() / 100 > 0.85:
                        issues.append("numeric-as-str")
                except Exception:
                    pass
            if uniq == 1: issues.append("zero variance")
            if uniq == len(df) and dtype == "object":
                issues.append("possible ID column")

            if s.dtype in [np.float64, np.int64, np.float32, np.int32]:
                extra = f"skew={s.skew():.2f}, kurt={s.kurtosis():.2f}"
            else:
                extra = f"top={s.value_counts().index[0] if len(s.dropna()) > 0 else 'N/A'}"

            rows.append({
                "Column": col, "dtype": dtype, "Missing": f"{miss} ({pct:.1f}%)",
                "Cardinality": card, "Extra": extra,
                "⚠️ Issues": "; ".join(issues) if issues else "✅"
            })
        return pd.DataFrame(rows)

    # ── Quality report ────────────────────────────────────────────────────────
    def quality_report(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        dups = df.duplicated().sum()
        for col in df.columns:
            miss     = df[col].isnull().sum()
            miss_pct = miss / len(df) * 100
            dtype    = str(df[col].dtype)
            issues   = []
            if miss_pct > 0:   issues.append(f"{miss_pct:.1f}% missing")
            if dtype == "object":
                try:
                    pd.to_numeric(df[col].dropna().head(100))
                    issues.append("looks numeric but stored as text")
                except Exception:
                    pass
            if col == df.columns[0] and dups:
                issues.append(f"{dups} duplicate rows in dataset")
            rows.append({
                "Column": col, "Type": dtype,
                "Missing": f"{miss} ({miss_pct:.1f}%)",
                "Unique Values": df[col].nunique(),
                "Issues Found": "; ".join(issues) if issues else "✅ Clean",
            })
        return pd.DataFrame(rows)

    # ── Cleaning ──────────────────────────────────────────────────────────────
    def clean_data(self, df, drop_dup, fix_types, handle_missing,
                   strip_spaces, normalize_cols, drop_thresh):
        df = df.copy()
        report = []

        if normalize_cols:
            df.columns = (df.columns.str.strip().str.lower()
                          .str.replace(r"[\s\-\.]+", "_", regex=True)
                          .str.replace(r"[^\w]", "", regex=True))
            report.append("Normalized column names")

        if drop_dup:
            before = len(df)
            df = df.drop_duplicates()
            removed = before - len(df)
            if removed: report.append(f"Removed {removed} duplicate rows")

        miss_pct = df.isnull().mean() * 100
        high_miss = miss_pct[miss_pct > drop_thresh].index.tolist()
        if high_miss:
            df = df.drop(columns=high_miss)
            report.append(f"Dropped high-missing columns: {', '.join(high_miss)}")

        if strip_spaces:
            obj = df.select_dtypes(include="object").columns
            stripped = []
            for c in obj:
                # Only strip columns whose non-null values are actually strings
                if df[c].dropna().map(type).eq(str).all():
                    df[c] = df[c].str.strip()
                    stripped.append(c)
            report.append(f"Stripped whitespace from {len(stripped)} text columns")

        if fix_types:
            for col in df.select_dtypes(include="object").columns:
                conv = pd.to_numeric(df[col], errors="coerce")
                if conv.notna().sum() / max(len(df), 1) > 0.85:
                    df[col] = conv
                    report.append(f"Converted '{col}' to numeric")
                    continue
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                    if parsed.notna().sum() / max(len(df), 1) > 0.8:
                        df[col] = parsed
                        report.append(f"Converted '{col}' to datetime")
                except Exception:
                    pass

        if handle_missing != "Keep as-is":
            num = df.select_dtypes(include=np.number).columns
            cat = df.select_dtypes(include=["object", "category"]).columns
            if handle_missing == "Drop rows with any NaN":
                before = len(df); df = df.dropna()
                report.append(f"Dropped {before - len(df)} rows with NaN")
            elif handle_missing == "Fill numeric with median":
                for c in num: df[c] = df[c].fillna(df[c].median())
                report.append("Filled numeric NaN with median")
            elif handle_missing == "Fill numeric with mean":
                for c in num: df[c] = df[c].fillna(df[c].mean())
                report.append("Filled numeric NaN with mean")
            elif handle_missing == "Fill categorical with mode":
                for c in cat:
                    mode = df[c].mode()
                    if len(mode): df[c] = df[c].fillna(mode[0])
                report.append("Filled categorical NaN with mode")
            elif handle_missing == "Fill all with 'Unknown'/0":
                df[num] = df[num].fillna(0)
                df[cat] = df[cat].fillna("Unknown")
                report.append("Filled all NaN with 'Unknown'/0")

        if not report:
            report.append("No changes needed — data looks clean!")
        return df, report

    # ── Prompt builders ───────────────────────────────────────────────────────
    def build_summary_prompt(self, df: pd.DataFrame, mode: str) -> str:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        miss_pct = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
        dups     = df.duplicated().sum()

        # Cap columns sent to model to avoid overflowing context window
        num_cols_prompt = num_cols[:8]
        cat_cols_prompt = cat_cols[:6]

        stats_block = ""
        if num_cols_prompt:
            stats_block = f"\nNumeric stats (first 8 cols):\n{df[num_cols_prompt].describe().round(2).to_string()}\n"

        top_cats = ""
        for c in cat_cols_prompt[:3]:
            top_cats += f"\n  {c}: {df[c].value_counts().head(3).to_dict()}"

        corr_note = ""
        if len(num_cols_prompt) >= 2:
            corr = df[num_cols_prompt].corr()
            pairs = []
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    v = corr.iloc[i, j]
                    if abs(v) > 0.5:
                        pairs.append(f"{corr.index[i]} & {corr.columns[j]}: {v:.2f}")
            if pairs: corr_note = "\nNotable correlations: " + ", ".join(pairs[:3])

        skew_note = ""
        if num_cols and mode == "tech":
            sk = [(c, round(df[c].skew(), 2)) for c in num_cols if abs(df[c].skew()) > 1]
            if sk: skew_note = "\nHighly skewed: " + ", ".join(f"{c}({s})" for c, s in sk[:5])

        if mode == "simple":
            style = """You are explaining this dataset to a complete non-technical person.
Use VERY simple language. No statistics jargon whatsoever.
Imagine you are a friendly teacher explaining to a curious 12-year-old.
Use everyday analogies. Focus on what the data MEANS in real life.
Use short sentences. Use emojis occasionally to make it friendly.
Structure as:
- 🗂️ What is this data about? (1-2 sentences)
- 👀 The most interesting things you noticed (3-4 bullet points)
- ⚠️ Any problems with the data? (plain English)
- 💡 What could someone DO with this data? (practical suggestions)"""
        else:
            style = """You are a senior data scientist writing for a technical audience.
Be precise and statistical. Include:
- Dataset nature and likely domain
- Distribution characteristics (normality, skewness, kurtosis implications)
- Correlation structure and multicollinearity concerns
- Data quality issues (missing patterns, type inconsistencies, outlier severity)
- Recommended preprocessing steps
- Potential ML/statistical modelling approaches
- Feature engineering opportunities
Use technical terminology freely. Be concise but thorough."""

        return f"""Analyse this dataset and provide insights.

Dataset: {df.shape[0]} rows × {df.shape[1]} columns
Numeric columns: {num_cols_prompt}
Categorical columns: {cat_cols_prompt}
Missing data: {miss_pct:.1f}%
Duplicates: {dups}
{stats_block}{corr_note}{skew_note}
Top categories:{top_cats}

{style}"""

    def build_context(self, df: pd.DataFrame, mode: str) -> str:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # Hard-cap columns and rows to keep prompt small enough for the model
        display_cols = list(df.columns[:15])          # max 15 columns in sample
        sample       = df[display_cols].head(3).to_string()  # only 3 rows

        # Stats: max 10 numeric cols, rounded to save tokens
        num_for_stats = num_cols[:10]
        stats = df[num_for_stats].describe().round(2).to_string() if num_for_stats else "No numeric columns."

        # Hard character cap — truncate if still too long
        MAX_CHARS = 1800
        if len(sample) > MAX_CHARS:
            sample = sample[:MAX_CHARS] + "\n...(truncated)"
        if len(stats) > MAX_CHARS:
            stats = stats[:MAX_CHARS] + "\n...(truncated)"

        if mode == "simple":
            level = """plain, simple English that anyone can understand.
NEVER use technical jargon. If you must mention a number, explain what it means.
Always end with a simple 'What this means for you:' takeaway."""
        else:
            level = """precise technical language with statistical reasoning.
Include relevant statistical values, mention edge cases, suggest follow-up analyses.
You can suggest Python/pandas code snippets when relevant."""

        return f"""You are DataMind, an expert AI data analyst. Answer in {level}

Dataset: {df.shape[0]} rows × {df.shape[1]} columns
Columns (first 15): {display_cols}
Numeric: {num_cols[:8]}
Categorical: {cat_cols[:6]}

Sample data (3 rows):
{sample}

Statistics (numeric cols):
{stats}

Be specific — use actual numbers from the data. Keep your answer concise."""

    # ── Suggestions (different per mode) ─────────────────────────────────────
    def get_suggestions(self, df: pd.DataFrame, mode: str = "simple") -> List[str]:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        if mode == "simple":
            suggestions = ["What story does this data tell?", "Are there any surprises in this data?"]
            if num_cols:
                suggestions.append(f"Explain {num_cols[0]} in simple terms")
            if cat_cols:
                suggestions.append(f"What are the most common {cat_cols[0]} values?")
        else:
            suggestions = ["Identify statistical anomalies and outliers"]
            if len(num_cols) >= 2:
                suggestions.append(f"Correlation analysis between {num_cols[0]} and {num_cols[1]}")
            if num_cols:
                suggestions.append(f"Distribution and normality of {num_cols[0]}")
            suggestions.append("Suggest ML features and preprocessing steps")

        return suggestions[:4]