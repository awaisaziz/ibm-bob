import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

# Suppress the HuggingFace symlink warning on Windows before docling imports.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd
import plotly.graph_objects as go
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from model_gateway import invoke_llm

# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------
_pipeline_options = PdfPipelineOptions()
_pipeline_options.do_ocr = True
_pipeline_options.do_table_structure = True

_converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=_pipeline_options)}
)

_file_cache: dict = {}

# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def clear_cache():
    global _file_cache
    _file_cache = {}


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


# ---------------------------------------------------------------------------
# PDF parsing
# ---------------------------------------------------------------------------

def _pdf_to_markdown(pdf_bytes: bytes) -> str:
    suffix = ".pdf"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        result = _converter.convert(tmp_path)
        return result.document.export_to_markdown()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Document type detection
# ---------------------------------------------------------------------------

_DOC_TYPE_KEYWORDS = {
    "office_supplies": [
        "office", "supplies", "paper", "pens", "folders", "stationery",
        "toner", "ink", "printer", "desk", "chair", "filing",
    ],
    "equipment": [
        "equipment", "computer", "laptop", "monitor", "keyboard", "mouse",
        "hardware", "software", "technology", "device", "machinery",
    ],
    "services": [
        "services", "consulting", "maintenance", "repair", "cleaning",
        "security", "professional", "contractor", "vendor", "support",
    ],
    "utilities": [
        "utilities", "electricity", "water", "gas", "internet", "phone",
        "telecommunications", "energy", "power", "heating", "cooling",
    ],
}


def _detect_doc_type(filename: str, text: str) -> str:
    filename_lower = filename.lower()
    text_lower = text.lower()
    scores = {doc_type: 0 for doc_type in _DOC_TYPE_KEYWORDS}
    for doc_type, keywords in _DOC_TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in filename_lower:
                scores[doc_type] += 3
            if kw in text_lower:
                scores[doc_type] += 1
    best = max(scores, key=lambda t: scores[t])
    if scores[best] == 0:
        return "generic"
    return best


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _get_extraction_prompt(doc_type: str, text: str) -> str:
    step2_fields = (
        "STEP 2: Now convert the table above into a JSON array. "
        "Each row becomes a JSON object with these fields:\n"
        "- date (from Date column)\n"
        "- vendor (from Vendor column)\n"
        "- doc_type (leave as empty string)\n"
        "- category (from Category column)\n"
        "- description (from Description column)\n"
        "- currency (from Currency column)\n"
        "- amount (from Amount column)\n"
        "- confidence (set to 0.9)\n\n"
        "Return ONLY the JSON array with no markdown, no code fences, no explanation."
    )

    rules = (
        "Rules:\n"
        "- One line per charge\n"
        "- Date format: YYYY-MM-DD (or leave empty if not found)\n"
        "- Amount: numeric only (no currency symbols)\n"
        "- Include header row\n"
        "- Use | to separate columns\n"
    )

    if doc_type == "office_supplies":
        categories = (
            "Categories: Paper Products, Writing Instruments, Filing & Storage, "
            "Desk Accessories, Printer Supplies, Technology Accessories, Furniture, "
            "Taxes & Fees, Shipping, Miscellaneous"
        )
        intro = "Analyze this office supplies invoice and extract all charges. Ignore any [image] tags."
    elif doc_type == "equipment":
        categories = (
            "Categories: Computer Hardware, Software Licenses, Peripherals, "
            "Networking Equipment, Maintenance, Installation, Taxes & Fees, Miscellaneous"
        )
        intro = "Analyze this equipment invoice and extract all charges. Ignore any [image] tags."
    elif doc_type == "services":
        categories = (
            "Categories: Consulting, Maintenance, Repair, Cleaning, Security, "
            "Professional Services, Contractor Fees, Taxes & Fees, Miscellaneous"
        )
        intro = "Analyze this services invoice and extract all charges. Ignore any [image] tags."
    elif doc_type == "utilities":
        categories = (
            "Categories: Electricity, Water, Gas, Internet, Telephone, "
            "Telecommunications, Energy, Taxes & Fees, Service Charges, Miscellaneous"
        )
        intro = "Analyze this utilities invoice and extract all charges. Ignore any [image] tags."
    else:
        categories = (
            "Categories: Office Supplies, Equipment, Services, Utilities, Maintenance, "
            "Professional Services, Technology, Taxes & Fees, Miscellaneous"
        )
        intro = "Analyze this invoice and extract all charges. Ignore any [image] tags."

    prompt = (
        f"{intro}\n\n"
        "STEP 1: Create a table with these columns separated by | (pipe):\n"
        "Date | Vendor | Category | Description | Currency | Amount\n\n"
        f"{categories}\n\n"
        f"{rules}\n"
        f"Document:\n{text}\n\n"
        "Table:\n\n"
        f"{step2_fields}"
    )
    return prompt


# ---------------------------------------------------------------------------
# Vendor extraction
# ---------------------------------------------------------------------------

_HEADER_KEYWORDS = {
    "invoice", "folio", "date", "page", "guest", "number",
    "charges", "credits", "description",
}


def _extract_vendor_from_text(text: str) -> str:
    lines = text.splitlines()[:10]
    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()
        if any(kw in lower for kw in _HEADER_KEYWORDS):
            continue
        if len(stripped) >= 3 and re.search(r"[a-zA-Z]", stripped):
            return stripped
    # Fallback: first sequence of capitalized words
    for line in lines:
        match = re.search(r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", line)
        if match:
            return match.group(1)
    return "Unknown"


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_DOC_TYPE_DISPLAY = {
    "office_supplies": "Office Supplies",
    "equipment": "Equipment",
    "services": "Services",
    "utilities": "Utilities",
    "generic": "",
}


def _normalize_expenses(rows: list, filename: str, text: str) -> list:
    doc_type_key = _detect_doc_type(filename, text)
    doc_type_display = _DOC_TYPE_DISPLAY.get(doc_type_key, "")
    vendor_from_text = None

    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        vendor = str(row.get("vendor", "")).strip()
        if not vendor or vendor.lower() == "unknown":
            if vendor_from_text is None:
                vendor_from_text = _extract_vendor_from_text(text)
            vendor = vendor_from_text

        raw_amount = row.get("amount", 0.0)
        amount = _parse_amount(raw_amount) if not isinstance(raw_amount, (int, float)) else abs(float(raw_amount))

        confidence = row.get("confidence", 0.9)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.9

        normalized.append({
            "date": str(row.get("date", "")).strip(),
            "vendor": vendor,
            "doc_type": doc_type_display,
            "category": str(row.get("category", "")).strip(),
            "description": str(row.get("description", "")).strip(),
            "currency": str(row.get("currency", "")).strip(),
            "amount": amount,
            "confidence": confidence,
        })
    return normalized


# ---------------------------------------------------------------------------
# Amount parsing
# ---------------------------------------------------------------------------

def _parse_amount(amount_str) -> float:
    if isinstance(amount_str, (int, float)):
        return abs(float(amount_str))
    s = str(amount_str).strip()
    # Remove currency symbols
    s = re.sub(r"[$€£¥₹]", "", s).strip()
    # Remove leading minus (we apply abs() at end)
    s = s.lstrip("-").strip()
    try:
        # European format: 1.234,56 or 1,5
        if re.match(r"^\d{1,3}(\.\d{3})*(,\d+)$", s):
            s = s.replace(".", "").replace(",", ".")
            return abs(float(s))
        # Comma as decimal separator with no thousands: 1,5
        if re.match(r"^\d+,\d+$", s):
            s = s.replace(",", ".")
            return abs(float(s))
        # Standard format: remove thousands separator commas
        s = s.replace(",", "")
        return abs(float(s))
    except (ValueError, TypeError):
        return 0.0


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _parse_json_from_llm(llm_output: str) -> list:
    text = llm_output

    # Strip markdown code fences
    text = re.sub(r"```(?:json)?", "", text).strip()

    # Strategy 1: brace-depth scan for [...] array boundary
    try:
        start = text.find("[")
        if start != -1:
            depth = 0
            for i, ch in enumerate(text[start:], start):
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start: i + 1]
                        parsed = json.loads(candidate)
                        if isinstance(parsed, list):
                            return parsed
                        break
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: extract top-level {...} objects
    try:
        objects = []
        depth = 0
        start = None
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    obj_str = text[start: i + 1]
                    try:
                        obj = json.loads(obj_str)
                        if isinstance(obj, dict):
                            objects.append(obj)
                    except (json.JSONDecodeError, ValueError):
                        pass
                    start = None
        if objects:
            return objects
    except Exception:
        pass

    # Strategy 3: full string fallback
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    return []


# ---------------------------------------------------------------------------
# Single-file processor
# ---------------------------------------------------------------------------

def _process_single_file(file_bytes: bytes, filename: str) -> tuple:
    file_hash = _md5(file_bytes)
    if file_hash in _file_cache:
        return _file_cache[file_hash], f"Cache hit for {filename}"

    markdown_text = _pdf_to_markdown(file_bytes)
    doc_type = _detect_doc_type(filename, markdown_text)
    prompt = _get_extraction_prompt(doc_type, markdown_text)
    llm_output = invoke_llm(prompt, max_new_tokens=4096)
    raw_rows = _parse_json_from_llm(llm_output)
    rows = _normalize_expenses(raw_rows, filename, markdown_text)

    debug = (
        f"doc_type={doc_type}, raw_rows={len(raw_rows)}, "
        f"normalized={len(rows)}, llm_chars={len(llm_output)}"
    )

    # Only cache successful extractions — do not cache empty results so the
    # file can be retried (e.g. after a transient LLM failure).
    if rows:
        _file_cache[file_hash] = rows
    return rows, debug


# ---------------------------------------------------------------------------
# Public: process_invoices
# ---------------------------------------------------------------------------

def process_invoices(uploaded_files, max_workers: int = 2, progress_callback=None):
    all_rows = []
    debug_info: dict[str, str] = {}
    total = len(uploaded_files)
    completed = 0

    futures = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for uf in uploaded_files:
            name = uf.name if hasattr(uf, "name") else str(uf)
            # Always use getvalue() — it is non-destructive and works even if
            # the stream was already read once by the caller.
            data = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
            future = executor.submit(_process_single_file, data, name)
            futures[future] = name

        for future in as_completed(futures):
            name = futures[future]
            completed += 1
            try:
                rows, debug = future.result()
                if rows:
                    for row in rows:
                        row["_source"] = name
                    all_rows.extend(rows)
                    debug_info[name] = debug
                else:
                    debug_info[name] = f"ERROR: 0 rows extracted — {debug}"
            except Exception as exc:
                debug_info[name] = f"ERROR: {exc}"

            if progress_callback:
                progress_callback(completed, total, name)

    if not all_rows:
        cols = ["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount", "Confidence"]
        return pd.DataFrame(columns=cols), debug_info

    df = pd.DataFrame(all_rows)
    df = df.rename(columns={
        "date": "Date",
        "vendor": "Vendor",
        "doc_type": "Doc Type",
        "category": "Category",
        "description": "Description",
        "currency": "Currency",
        "amount": "Amount",
        "confidence": "Confidence",
    })
    keep_cols = ["Date", "Vendor", "Doc Type", "Category", "Description", "Currency", "Amount", "Confidence"]
    for col in keep_cols:
        if col not in df.columns:
            df[col] = "" if col not in ("Amount", "Confidence") else 0.0
    return df[keep_cols], debug_info


# ---------------------------------------------------------------------------
# Public: analyze_invoices
# ---------------------------------------------------------------------------

_CHART_COLORS = {
    "Office Supplies": "#3B82F6",
    "Equipment": "#A855F7",
    "Services": "#10B981",
    "Utilities": "#F59E0B",
}

def analyze_invoices(df, category_budgets: dict = None, dark_mode: bool = False):
    # Theme-aware layout tokens
    if dark_mode:
        bg         = "rgba(0,0,0,0)"
        font_color = "#F1EEFF"
        grid_color = "rgba(255,255,255,0.08)"
        axis_color = "rgba(255,255,255,0.15)"
        legend_bg  = "rgba(26,16,53,0.85)"
    else:
        bg         = "rgba(0,0,0,0)"
        font_color = "#1E0A4A"
        grid_color = "rgba(0,0,0,0.06)"
        axis_color = "rgba(0,0,0,0.15)"
        legend_bg  = "rgba(255,255,255,0.9)"

    base = dict(
        font=dict(family="Inter, sans-serif", size=13, color=font_color),
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        legend=dict(
            bgcolor=legend_bg,
            bordercolor=axis_color,
            borderwidth=1,
            font=dict(color=font_color),
        ),
    )

    def axis_style(title):
        return dict(
            title=title,
            title_font=dict(color=font_color),
            tickfont=dict(color=font_color),
            gridcolor=grid_color,
            linecolor=axis_color,
            zerolinecolor=axis_color,
        )

    # 1. Horizontal bar chart: total by vendor
    vendor_totals = df.groupby("Vendor")["Amount"].sum().sort_values(ascending=True)
    fig1 = go.Figure(go.Bar(
        x=vendor_totals.values,
        y=vendor_totals.index.tolist(),
        orientation="h",
        marker_color="#7C5CD8",
        marker=dict(
            color=vendor_totals.values,
            colorscale=[[0, "#3B82D4"], [1, "#7C5CD8"]],
            showscale=False,
        ),
    ))
    fig1.update_layout(
        **base,
        xaxis=axis_style("Total Amount"),
        yaxis=axis_style(""),
    )

    # 2. Donut chart: by category
    cat_totals = df.groupby("Category")["Amount"].sum()
    donut_colors = [
        "#7C5CD8", "#3B82D4", "#10B981", "#F59E0B",
        "#EF4444", "#8B5CF6", "#06B6D4", "#EC4899",
    ]
    fig2 = go.Figure(go.Pie(
        labels=cat_totals.index.tolist(),
        values=cat_totals.values,
        hole=0.45,
        marker=dict(colors=donut_colors[:len(cat_totals)]),
        textfont=dict(color=font_color),
    ))
    pie_layout = {k: v for k, v in base.items() if k not in ("xaxis", "yaxis")}
    fig2.update_layout(**pie_layout)

    # 3. Bar chart: by document type
    doc_totals = df.groupby("Doc Type")["Amount"].sum()
    dt_palette = {
        "Office Supplies": "#7C5CD8",
        "Equipment":       "#3B82D4",
        "Services":        "#10B981",
        "Utilities":       "#F59E0B",
    }
    doc_colors = [dt_palette.get(dt, "#7C5CD8") for dt in doc_totals.index]
    fig3 = go.Figure(go.Bar(
        x=doc_totals.index.tolist(),
        y=doc_totals.values,
        marker_color=doc_colors,
    ))
    fig3.update_layout(
        **base,
        xaxis=axis_style("Document Type"),
        yaxis=axis_style("Total Amount"),
    )

    if category_budgets is None:
        return fig1, fig2, fig3

    # 4. Budget vs Actual
    categories = ["Office Supplies", "Equipment", "Services", "Utilities"]
    actual_values = []
    budget_values = []
    actual_colors = []

    for cat in categories:
        actual = float(
            df[df["Doc Type"] == cat]["Amount"].sum()
            if "Doc Type" in df.columns
            else 0.0
        )
        budget = float(category_budgets.get(cat, 0))
        actual_values.append(actual)
        budget_values.append(budget)
        actual_colors.append("#EF4444" if actual > budget else "#7C5CD8")

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        name="Budgeted",
        x=categories,
        y=budget_values,
        marker_color="#94A3B8" if not dark_mode else "#4A4070",
    ))
    fig4.add_trace(go.Bar(
        name="Actual",
        x=categories,
        y=actual_values,
        marker_color=actual_colors,
    ))
    fig4_base = {k: v for k, v in base.items() if k != "legend"}
    fig4.update_layout(
        **fig4_base,
        title=dict(text="Budget vs. Actual by Category", font=dict(color=font_color)),
        barmode="group",
        xaxis=axis_style("Category"),
        yaxis=axis_style("Amount"),
        legend=dict(
            orientation="h", y=1.1,
            bgcolor=legend_bg,
            bordercolor=axis_color,
            font=dict(color=font_color),
        ),
    )

    return fig1, fig2, fig3, fig4
