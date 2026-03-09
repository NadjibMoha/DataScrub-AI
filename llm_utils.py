from google import genai
from openai import OpenAI
import pandas as pd
import json
import io
from pydantic import BaseModel, Field
from typing import List, Optional

# --- Pydantic Models for Structured Output ---

class CleaningStep(BaseModel):
    column: str = Field(..., description="The target column name")
    issue: str = Field(..., description="A brief description of the problem")
    action: str = Field(..., description="The specific transformation (e.g., 'to_datetime', 'strip_regex', 'map_categorical', 'drop_outliers')")
    details: str = Field(..., description="Contextual parameters as a JSON string (e.g., a mapping dict, regex pattern, or numeric thresholds)")

class CleaningPlan(BaseModel):
    cleaning_steps: List[CleaningStep]

class CodeOutput(BaseModel):
    python_script: str = Field(..., description="The complete, executable Python script to clean the data, without markdown blocks.")

# --- Core Functions ---

def _get_gemini_client(api_key: str) -> genai.Client:
    """Create and return a Gemini client."""
    return genai.Client(api_key=api_key)

def _get_openai_client(api_key: str) -> OpenAI:
    """Create and return an OpenAI client."""
    return OpenAI(api_key=api_key)

# --- Shared Prompt Fragments ---

ANALYSIS_PROMPT = """### ROLE
You are a Senior Data Architect and Pandas Expert.
Audit the provided dataset to produce a comprehensive, machine-readable cleaning plan.

### INPUT DATA
DATA HEAD:
{head_str}

DATA INFO:
{info_str}

### MISSION
Analyze the data for the following "Data Rot" symptoms:

1. **Structural Mess**:
   - Column names with trailing spaces, special characters, or inconsistent casing.
   - Entirely empty columns or rows.
2. **Type & Format Decay**:
   - Numeric data trapped in 'Object' types due to currency symbols, commas, or unit suffixes (e.g., "kg", "m").
   - Chronological data in mixed formats or non-standard strings.
3. **Semantic & Logic Errors**:
   - Duplicate primary keys or redundant rows.
   - Logical Outliers: Define "unrealistic" based on column context (e.g., negative prices, 200-year-old people, future-dated transactions).
   - Categorical Fragmentation: Inconsistent labels (e.g., "M", "Male", "male").
4. **Sentinel Values**:
   - Identify strings acting as nulls (e.g., "999", "N/A", "None", "pending").
5. **Boolean Chaos**:
   - Identify columns with >2 states representing True/False/Unknown.

### REQUIRED OUTPUT (JSON Format)
Return a JSON object with a 'cleaning_steps' array. Each step MUST include:
- 'column': The target column name.
- 'issue': A brief description of the problem.
- 'action': The specific transformation (e.g., 'to_datetime', 'strip_regex', 'map_categorical', 'drop_outliers').
- 'details': Contextual parameters as a string (e.g., a JSON-serialized dictionary for mapping, a regex pattern, or numeric thresholds).

IMPORTANT: Use your domain knowledge to infer logical bounds for outliers. If you see a 'Price' column, identify that values <= 0 are likely errors.
"""

CODE_GEN_PROMPT = """### ROLE
You are a Senior Python Developer specialized in high-performance ETL pipelines.

### TASK
Generate a production-ready Python script to clean a DataFrame 'df' based on the following audit:
{issues_json}

### COLUMN CONTEXT
{cols_context}

### STRICT EXECUTION RULES

**DATA PRESERVATION IS THE #1 PRIORITY — never delete a row unless there is a clear, specific reason from the audit.**

1. **Sentinel Replacement**: Replace sentinel strings with `np.nan` using EXACT match per column:
   `df['col'] = df['col'].replace(['unknown', 'n/a', 'none', 'null', 'N/A', 'None', 'NULL', '', 'inf', 'pending'], np.nan)`
   Do NOT use regex or broad case-insensitive replacement — it can destroy valid data.
2. **Numeric Extraction**: For numeric conversions, use regex preserving decimals and negatives:
   `df['col'] = df['col'].astype(str).replace(r'[^0-9\\.-]', '', regex=True).replace('', np.nan)`
   `df['col'] = pd.to_numeric(df['col'], errors='coerce')`
3. **Smart Date Conversion**: Use `pd.to_datetime(df['col'], errors='coerce', format='mixed')`.
4. **String Normalization**:
   - Apply `.str.strip()` to all object columns.
   - For category standardization, ALWAYS use `.replace(dict)`, NEVER `.map(dict)` — map turns unmatched values into NaN!
5. **NO ROW DELETION except duplicates**: NEVER use boolean indexing to drop rows (e.g., `df = df[df['age'] <= 120]`). Instead, replace outlier values with `np.nan`:
   `df.loc[df['age'] > 120, 'age'] = np.nan`
   The ONLY operation allowed to reduce row count is deduplication (rule 7).
6. **Boolean Mapping**: Use `.replace()`:
   `df['col'] = df['col'].astype(str).str.strip().str.lower().replace({{'1': True, '0': False, 'y': True, 'n': False, 'yes': True, 'no': False, 'true': True, 'false': False}})`
7. **Deduplication** (ONLY allowed row deletion): Only if explicitly mentioned. Use `df = df.drop_duplicates(subset=['id_col'], keep='first')`. This is the ONLY operation that may reduce the number of rows.
8. **Header Sanitization** (LAST STEP): `df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')`.
9. **No inplace**: NEVER use `inplace=True`. Always use assignment.
10. **No bare dropna**: NEVER call `df.dropna()` or `df = df.dropna()` without `subset=`. Dropping all rows with any NaN is almost always wrong.

### OUTPUT
- Return ONLY flat, top-level Python code. Do NOT wrap in a function definition (no `def`).
- The code must modify `df` directly (it already exists in scope).
- Do NOT include `return df`.
- Assume `import pandas as pd`, `import numpy as np`, and `import re` are already executed.
- No explanations, just the implementation.
"""

ADJUSTMENT_PROMPT = """### ROLE
You are a Senior Python Developer specialized in high-performance ETL pipelines.

### CONTEXT
A user has already cleaned a dataframe named 'df' with the following code:

```python
{previous_code}
```

Here is the CURRENT state of the dataframe after cleaning:

DATA HEAD:
{head_str}

DATA INFO:
{info_str}

COLUMN TYPES:
{cols_context}

### TASK
The user now requests the following adjustment:
"{user_instruction}"

Generate a Python script that applies ONLY the requested adjustment to the dataframe 'df'.

### STRICT EXECUTION RULES
1. The code must be flat, top-level statements — Do NOT wrap in a function definition (no `def`). Modify `df` directly.
2. For category standardization, ALWAYS use `.replace(dict)`, NEVER `.map(dict)`.
3. NEVER call `df.dropna()` without `subset=`.
4. NEVER use `inplace=True`.
5. For ANY numeric conversion, strip non-numeric chars first then use `pd.to_numeric(errors='coerce')`.
6. Return ONLY flat, top-level Python code, no markdown, no function definitions.
7. Do NOT include `return df`.
8. Assume `import pandas as pd`, `import numpy as np`, and `import re` are already executed.
"""

# --- Analysis ---

def _analyze_with_gemini(df: pd.DataFrame, api_key: str) -> List[dict]:
    """Analyze via Google Gemini."""
    client = _get_gemini_client(api_key)

    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    head_str = df.head(50).to_markdown()

    prompt = ANALYSIS_PROMPT.format(head_str=head_str, info_str=info_str)

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config={
            'response_mime_type': 'application/json',
            'response_schema': CleaningPlan,
        }
    )
    result = json.loads(response.text)
    return result.get('cleaning_steps', [])


def _analyze_with_openai(df: pd.DataFrame, api_key: str) -> List[dict]:
    """Analyze via OpenAI."""
    client = _get_openai_client(api_key)

    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    head_str = df.head(50).to_markdown()

    schema_hint = json.dumps({
        "cleaning_steps": [
            {
                "column": "column_name",
                "issue": "Brief description of the problem",
                "action": "Specific transformation",
                "details": "Contextual parameters as string"
            }
        ]
    }, indent=2)

    prompt = ANALYSIS_PROMPT.format(head_str=head_str, info_str=info_str)
    prompt += f"\n\nReturn the result strictly in the following JSON format:\n{schema_hint}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    result = json.loads(response.choices[0].message.content)
    return result.get('cleaning_steps', [])


def analyze_dataframe(df: pd.DataFrame, api_key: str, provider: str = "gemini") -> List[dict]:
    """
    Analyze the dataframe and return a list of structured cleaning steps.
    provider: 'gemini' or 'openai'
    """
    try:
        if provider == "openai":
            return _analyze_with_openai(df, api_key)
        else:
            return _analyze_with_gemini(df, api_key)
    except Exception as e:
        print(f"LLM Analysis Error ({provider}): {e}")
        return []

# --- Code Generation ---

def _generate_code_with_gemini(df_sample: pd.DataFrame, selected_issues: List[dict], api_key: str) -> str:
    """Generate cleaning code via Gemini."""
    client = _get_gemini_client(api_key)
    cols_context = {str(k): str(v) for k, v in df_sample.dtypes.to_dict().items()}

    prompt = CODE_GEN_PROMPT.format(
        issues_json=json.dumps(selected_issues, indent=2),
        cols_context=json.dumps(cols_context, indent=2)
    )

    response = client.models.generate_content(
        model='gemini-2.0-flash',
        contents=prompt,
        config={
            'response_mime_type': 'application/json',
            'response_schema': CodeOutput,
        }
    )
    return json.loads(response.text)['python_script']


def _generate_code_with_openai(df_sample: pd.DataFrame, selected_issues: List[dict], api_key: str) -> str:
    """Generate cleaning code via OpenAI."""
    client = _get_openai_client(api_key)
    cols_context = {str(k): str(v) for k, v in df_sample.dtypes.to_dict().items()}

    prompt = CODE_GEN_PROMPT.format(
        issues_json=json.dumps(selected_issues, indent=2),
        cols_context=json.dumps(cols_context, indent=2)
    )
    prompt += '\n\nReturn the result strictly in the following JSON format:\n{"python_script": "the python code here"}'

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    return json.loads(response.choices[0].message.content)['python_script']


def generate_cleaning_code(df_sample: pd.DataFrame, selected_issues: List[dict], api_key: str, provider: str = "gemini") -> str:
    """
    Generate Python code to apply the selected corrections.
    provider: 'gemini' or 'openai'
    """
    if not selected_issues:
        return "print('No action selected.')"

    try:
        if provider == "openai":
            return _generate_code_with_openai(df_sample, selected_issues, api_key)
        else:
            return _generate_code_with_gemini(df_sample, selected_issues, api_key)
    except Exception as e:
        return f"# Code Generation Error ({provider}): {e}"

# --- Manual Adjustment ---

def generate_adjustment_code(df: pd.DataFrame, user_instruction: str, previous_code: str, api_key: str, provider: str = "gemini") -> str:
    """
    Generate additional cleaning code based on the user's free-text instruction.
    provider: 'gemini' or 'openai'
    """
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    head_str = df.head(20).to_markdown()
    cols_context = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}

    prompt = ADJUSTMENT_PROMPT.format(
        previous_code=previous_code,
        head_str=head_str,
        info_str=info_str,
        cols_context=json.dumps(cols_context, indent=2),
        user_instruction=user_instruction
    )

    try:
        if provider == "openai":
            client = _get_openai_client(api_key)
            prompt += '\n\nReturn the result strictly in the following JSON format:\n{"python_script": "the python code here"}'
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            return json.loads(response.choices[0].message.content)['python_script']
        else:
            client = _get_gemini_client(api_key)
            response = client.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config={
                    'response_mime_type': 'application/json',
                    'response_schema': CodeOutput,
                }
            )
            return json.loads(response.text)['python_script']
    except Exception as e:
        return f"# Adjustment Code Error ({provider}): {e}"
