# 🧠 DataMind AI Analyst

A fully local, AI-powered data analysis web app built with **Streamlit**, **Ollama**, and **Mistral**. Upload a dataset and get instant insights, visualizations, outlier detection, data cleaning, and AI-powered chat — all without sending your data to the cloud.

> **No API key. No cloud. Your data stays private.**

---

## ✨ Features

| Tab | Description |
|-----|-------------|
| 📊 **Overview** | Column profiling, data types, missing value summary, and AI-generated dataset explanation |
| 📈 **Visualize** | Auto dashboard + custom chart builder with 18 chart types, auto-routed by data type |
| 🔍 **Outliers & Stats** | IQR and Z-score outlier detection, skewness/kurtosis, correlation matrix |
| 🧹 **Clean Data** | Fix types, handle nulls, remove duplicates, normalize columns — download the result |
| 🤖 **AI Chat** | Ask questions in plain English; Mistral answers using full dataset context |
| 📌 **My Dashboard** | Pin charts, reorder, add notes, persist to disk, and export as standalone HTML |
| 📋 **Report** | Generate and download a full analysis report in HTML or Markdown format |

### 🎯 Two User Modes

- **🟢 Non-Tech Mode** — Plain English summaries, simple chart labels, story-style AI insights, no jargon
- **🔬 Tech Mode** — Full descriptive statistics, skewness & kurtosis, correlation heatmap with p-values, outlier diagnostics, normality checks

---

## 🛠 Tech Stack

- **[Streamlit](https://streamlit.io/)** — UI framework
- **[Ollama](https://ollama.com/)** — Local LLM runtime
- **[Mistral](https://mistral.ai/)** — AI model for chat and analysis
- **[Plotly](https://plotly.com/python/)** — Interactive charts
- **[Pandas](https://pandas.pydata.org/)** & **[NumPy](https://numpy.org/)** — Data processing

---

## 📦 Project Structure

```
automated_analyst_fixed/
├── app.py                # Main Streamlit application — UI, tabs, session state
├── ollamaclient.py       # Wrapper around Ollama's local REST API for Mistral
├── Data_processor.py     # File loading, column profiling, cleaning pipeline, context builder
├── chart_generator.py    # 18+ Plotly chart types with Power BI-inspired dark theme
└── Report_generator.py   # HTML and Markdown report generation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com/download) installed and running

### 1. Clone the repository

```bash
git clone https://github.com/your-username/datamind-analyst.git
cd datamind-analyst
```

### 2. Install Python dependencies

```bash
pip install streamlit pandas numpy plotly openpyxl
```

### 3. Start Ollama and pull the Mistral model

```bash
# In one terminal — start Ollama
ollama serve

# In another terminal — pull the model (one-time, ~4 GB)
ollama pull mistral
```

### 4. Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📂 Supported File Formats

| Format | Extension |
|--------|-----------|
| CSV | `.csv` |
| Excel | `.xlsx`, `.xls` |
| JSON | `.json` |

---

## 📊 Chart Types

The custom chart builder supports 18 chart types:

**Distributions** — Histogram, Box Plot, Violin  
**Comparisons** — Bar, Grouped Bar, Stacked Bar, Lollipop  
**Relationships** — Scatter (with trendline), Scatter Matrix, Correlation Heatmap  
**Composition** — Donut/Pie, Treemap, Waterfall, Funnel  
**Time Series** — Line, Time Series with Moving Average, Year-over-Year Bar  
**Auto** — AI selects the best chart type for your columns

---

## 💾 Dashboard Persistence

Pinned charts are saved locally to `datamind_dashboard.json`. The dashboard reloads automatically on app restart. You can also export your full dashboard as a **standalone HTML file** that works offline in any browser.

---

## ⚙️ Configuration

To switch to a lighter/faster model, edit `ollamaclient.py`:

```python
MODEL = "mistral"       # default
# MODEL = "phi"         # lighter, faster
# MODEL = "tinyllama"   # minimal RAM usage
```

---

## 🔒 Privacy

DataMind runs entirely on your local machine. No data is sent to any external server or API. All AI inference is handled by Ollama running locally.

---

