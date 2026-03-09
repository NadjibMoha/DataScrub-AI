# ⚡ DataScrub AI

AI-powered data cleaning agent — upload a CSV, get an automated audit, review the proposed fixes, and download the cleaned result. Supports both **Google Gemini** and **OpenAI** as LLM backends.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

- **AI-Powered Audit** — Automatically detects type errors, format inconsistencies, outliers, duplicates, sentinel values, and boolean chaos
- **Human-in-the-Loop** — Review and uncheck any suggested fix before applying
- **Code Transparency** — View the generated Python/Pandas cleaning script
- **Before/After Comparison** — Side-by-side view of original vs cleaned data
- **Manual Adjustment** — Free-text prompt to ask the AI for additional changes
- **Dual LLM Support** — Switch between Gemini and OpenAI from the UI
- **Data Preservation** — Rows are never deleted (except duplicates); invalid values are coerced to NaN

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/NadjibMoha/DataScrub-AI.git
cd DataScrub-AI
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv datascrub
source datascrub/bin/activate   # Linux/Mac
datascrub\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

You only need the key for the provider you plan to use.

- **Gemini**: Get a key at [aistudio.google.com](https://aistudio.google.com/)
- **OpenAI**: Get a key at [platform.openai.com](https://platform.openai.com/api-keys)

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## Usage Guide

### Step 1 — Upload & Preview

Select your **LLM Provider** (Gemini or OpenAI) from the top bar, then drag and drop a CSV file. The app shows row/column counts, missing values, and duplicate counts.

### Step 2 — AI Audit

Click **🔍 Run AI Analysis**. The AI scans your data for:

| Category | What it detects |
|---|---|
| Structural | Bad column names, empty columns/rows |
| Type & Format | Numbers as strings, mixed date formats, currency symbols |
| Semantic | Duplicate IDs, outliers, category typos |
| Sentinel Values | Strings acting as nulls (`"unknown"`, `"N/A"`, `"pending"`) |
| Boolean Chaos | Mixed `true/false/1/0/Y/N` representations |

Review the detected issues — **uncheck** any you want to skip.

### Step 3 — Auto Clean

Click **✨ Generate & Execute Cleaning Code**. The AI generates a Pandas script and runs it. You can expand "View generated Python code" to inspect exactly what was done.

### Step 4 — Manual Adjustment (optional)

Not happy with the result? Type a free-text instruction in the adjustment box:

> _"Rename column Price to Unit_Price"_  
> _"Fill missing emails with 'unknown@example.com'"_  
> _"Standardize city names to title case"_

Click **🔄 Apply Adjustment** and the AI generates targeted code.

### Step 5 — Download

Click **📥 Download Clean CSV** to export the result.

---

## Project Structure

```
├── app.py              # Streamlit UI
├── llm_utils.py        # LLM integration (Gemini + OpenAI)
├── .env                # API keys (not committed)
├── requirements.txt    # Python dependencies
```

---

## Models Used

| Provider | Analysis | Code Generation |
|---|---|---|
| **Gemini** | `gemini-2.5-flash` | `gemini-2.0-flash` |
| **OpenAI** | `gpt-4o-mini` | `gpt-4o-mini` |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `API key not found` | Check your `.env` file exists in the project root with the correct variable name |
| `No module named 'google'` | Run `pip install google-genai` |
| `Cleaning didn't change anything` | Check the generated code in the expander — the LLM may have wrapped it in a function (the app auto-fixes this) |
| `Error executing script` | Try re-running the analysis; LLM output varies between runs |
