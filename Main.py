import io
import csv
from pathlib import Path
import difflib

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


# =========================
# Helpers
# =========================

def get_file_ext(uploaded_file) -> str:
    return Path(uploaded_file.name).suffix.lower()


def style_diff(df: pd.DataFrame, diff_mask: pd.DataFrame):
    """
    Return a Styler that highlights cells where diff_mask is True.
    """
    diff_mask = diff_mask.reindex(index=df.index, columns=df.columns, fill_value=False)

    def highlight(_):
        return np.where(diff_mask.to_numpy(), "background-color: #ffcccc", "")

    return df.style.apply(highlight, axis=None)


def compare_two_dfs(df1: pd.DataFrame, df2: pd.DataFrame, sheet_name: str):
    """
    Compare two dataframes and return:
      - df1, df2 (reset index, for display)
      - diff_mask (bool DataFrame)
      - diff_report (flat table of changed cells)
      - error (if shapes/columns don’t match)
    """
    result = {
        "sheet": sheet_name,
        "df1": None,
        "df2": None,
        "diff_mask": None,
        "diff_report": None,
        "error": None,
    }

    if df1.shape != df2.shape or list(df1.columns) != list(df2.columns):
        result["error"] = (
            f"Sheet '{sheet_name}': shape/column mismatch.\n"
            f"File 1 shape: {df1.shape}, File 2 shape: {df2.shape}\n"
            f"File 1 columns: {list(df1.columns)}\n"
            f"File 2 columns: {list(df2.columns)}"
        )
        return result

    df1_reset = df1.reset_index(drop=True)
    df2_reset = df2.reset_index(drop=True)

    # Treat NaN == NaN as equal by filling with same placeholder
    df1_filled = df1_reset.fillna("__NaN__")
    df2_filled = df2_reset.fillna("__NaN__")

    diff_mask = df1_filled.ne(df2_filled)

    # Build flat diff report
    stacked = diff_mask.stack()
    changed = stacked[stacked]

    records = []
    for (row_idx, col_name), _ in changed.items():
        records.append(
            {
                "sheet": sheet_name,
                "row": row_idx + 1,  # 1-based for readability
                "column": col_name,
                "value_file1": df1_reset.at[row_idx, col_name],
                "value_file2": df2_reset.at[row_idx, col_name],
            }
        )

    if records:
        diff_report = pd.DataFrame(
            records, columns=["sheet", "row", "column", "value_file1", "value_file2"]
        )
    else:
        diff_report = pd.DataFrame(
            columns=["sheet", "row", "column", "value_file1", "value_file2"]
        )

    result["df1"] = df1_reset
    result["df2"] = df2_reset
    result["diff_mask"] = diff_mask
    result["diff_report"] = diff_report

    return result


def build_excel_report(results_by_sheet, file1_name: str, file2_name: str) -> io.BytesIO:
    """
    Build an Excel report that includes:
      - Summary sheet with counts of changed cells/rows per sheet
      - Files sheet listing the two input files
      - One *_diff sheet per compared sheet with the flat diff table
      - One *_view sheet per compared sheet with a side-by-side colored view
    """
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        workbook = writer.book

        # Formats for colored view
        diff_format = workbook.add_format({"bg_color": "#FFC7CE"})  # light red
        header_format = workbook.add_format({"bold": True, "bg_color": "#D9D9D9"})

        summary_rows = []

        for sheet, res in results_by_sheet.items():
            if res["error"]:
                # Skip problematic sheets; you could log or add an Errors sheet if needed
                continue

            diff_report = res["diff_report"]
            df1 = res["df1"]
            df2 = res["df2"]
            diff_mask = res["diff_mask"]

            # Base name truncated so "_diff"/"_view" still fit under 31 chars
            base_name = sheet if len(sheet) <= 25 else sheet[:25]
            diff_sheet_name = f"{base_name}_diff"
            view_sheet_name = f"{base_name}_view"

            # 1) Diff table sheet
            if diff_report is not None and not diff_report.empty:
                diff_report.to_excel(writer, sheet_name=diff_sheet_name, index=False)

                summary_rows.append(
                    {
                        "sheet": sheet,
                        "cells_changed": len(diff_report),
                        "rows_changed": diff_report["row"].nunique(),
                    }
                )
            else:
                empty_df = pd.DataFrame(
                    columns=["sheet", "row", "column", "value_file1", "value_file2"]
                )
                empty_df.to_excel(writer, sheet_name=diff_sheet_name, index=False)
                summary_rows.append(
                    {
                        "sheet": sheet,
                        "cells_changed": 0,
                        "rows_changed": 0,
                    }
                )

            # 2) Side-by-side colored view sheet
            ws = workbook.add_worksheet(view_sheet_name)
            writer.sheets[view_sheet_name] = ws  # register with writer

            n_rows, n_cols = df1.shape

            # Layout parameters
            title_row = 0
            header_row = 1
            start_row_data = header_row + 1

            start_col_f1 = 0
            start_col_f2 = n_cols + 3  # gap between the two tables

            # Titles
            ws.write(title_row, start_col_f1, f"File 1: {file1_name}", header_format)
            ws.write(title_row, start_col_f2, f"File 2: {file2_name}", header_format)

            # Column headers for both tables
            for j, col_name in enumerate(df1.columns):
                ws.write(header_row, start_col_f1 + j, col_name, header_format)
                ws.write(header_row, start_col_f2 + j, col_name, header_format)

            # Data with coloring on diffs
            for i in range(n_rows):
                for j in range(n_cols):
                    v1 = df1.iat[i, j]
                    v2 = df2.iat[i, j]
                    row_excel = start_row_data + i

                    is_diff = bool(diff_mask.iat[i, j]) if diff_mask is not None else False
                    cell_format = diff_format if is_diff else None

                    ws.write(row_excel, start_col_f1 + j, v1, cell_format)
                    ws.write(row_excel, start_col_f2 + j, v2, cell_format)

            # Simple auto-width for both blocks
            for j, col_name in enumerate(df1.columns):
                # Sample first 50 rows for width
                sample_vals = df1.iloc[:, j].head(50).astype(str).tolist()
                max_len = max(
                    [len(str(col_name))] + [len(v) for v in sample_vals]
                )
                width = min(max_len + 2, 40)
                ws.set_column(start_col_f1 + j, start_col_f1 + j, width)
                ws.set_column(start_col_f2 + j, start_col_f2 + j, width)

        # Summary + Files sheets
        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
        else:
            summary_df = pd.DataFrame(
                [{"sheet": "", "cells_changed": 0, "rows_changed": 0}]
            )

        summary_df.to_excel(writer, sheet_name="Summary", index=False)

        meta_df = pd.DataFrame({"File 1": [file1_name], "File 2": [file2_name]})
        meta_df.to_excel(writer, sheet_name="Files", index=False)

    buffer.seek(0)
    return buffer


def compare_text_files(file1, file2) -> str:
    """
    Use difflib.HtmlDiff to create a side-by-side HTML diff of two text files.
    """
    text1 = file1.getvalue().decode("utf-8", errors="replace").splitlines()
    text2 = file2.getvalue().decode("utf-8", errors="replace").splitlines()

    diff = difflib.HtmlDiff(tabsize=4, wrapcolumn=120)
    html = diff.make_file(
        text1,
        text2,
        fromdesc=file1.name,
        todesc=file2.name,
        context=True,
        numlines=3,
    )
    return html


def read_csv_smart(uploaded_file) -> pd.DataFrame:
    """
    Robust CSV reader for report-style exports that often have
    1–2 metadata lines before the real header row.

    - Auto-detects delimiter (comma, semicolon, tab, pipe)
    - Scans the first ~200 rows to find the row with the widest
      number of fields and treats that as the header
    - Skips all rows above that header
    """
    text = uploaded_file.getvalue().decode("utf-8", errors="replace")

    if not text.strip():
        return pd.DataFrame()

    # Detect delimiter
    sample = text[:10000]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        sep = dialect.delimiter
    except csv.Error:
        sep = ","

    reader = csv.reader(io.StringIO(text), delimiter=sep)
    lengths = []
    for i, row in zip(range(200), reader):  # inspect up to 200 rows
        lengths.append((i, len(row)))

    max_len = max((l for _, l in lengths), default=0)

    # If everything is 1 column, just do a normal read
    if max_len <= 1:
        return pd.read_csv(io.StringIO(text), sep=sep, engine="python")

    # First row index with max field count is assumed header
    header_idx = next(i for i, l in lengths if l == max_len)

    lines = text.splitlines()
    text_sub = "\n".join(lines[header_idx:])

    try:
        df = pd.read_csv(io.StringIO(text_sub), sep=sep, engine="python")
    except pd.errors.ParserError:
        df = pd.read_csv(
            io.StringIO(text_sub),
            sep=sep,
            engine="python",
            on_bad_lines="skip",
        )

    return df


# =========================
# Streamlit UI
# =========================

st.set_page_config(
    page_title="Smart File Diff Viewer",
    layout="wide",
)

st.title("🔍 Smart File Diff Viewer")
st.caption(
    "Compare Excel workbooks, CSVs, or text files side-by-side, highlight differences, and export reports."
)

with st.expander("ℹ️ How this tool works", expanded=True):
    st.markdown(
        """
- **Excel (`.xlsx`, `.xls`)**
  - Compare a specific sheet vs another sheet, or all matching sheets by name.
  - See row + cell-level highlights directly in the app.
  - Export a rich Excel report with:
    - Per-sheet `_diff` tables
    - Per-sheet `_view` sheets with side-by-side colored cells
    - `Summary` and `Files` sheets
- **CSV (`.csv`)**
  - Option 1: **Fast mode (treat CSV as text)** → quick line-by-line diff via HTML (good for huge files).
  - Option 2: **Structured comparison** → treat CSV as a table (like Excel) and export colored diff report.
- **Text (`.txt`)**
  - Side-by-side HTML diff with additions/removals highlighted.
  - Exportable HTML diff file.
        """
    )

with st.sidebar:
    st.header("① Upload files")
    file1 = st.file_uploader(
        "Upload first file",
        type=["txt", "xlsx", "xls", "csv"],
        key="file1",
    )
    file2 = st.file_uploader(
        "Upload second file",
        type=["txt", "xlsx", "xls", "csv"],
        key="file2",
    )

    st.markdown("---")
    st.markdown(
        "**Supported types:**\n\n"
        "- Excel: `.xlsx`, `.xls`\n"
        "- CSV: `.csv`\n"
        "- Text: `.txt`"
    )

if not file1 or not file2:
    st.info("Upload two files in the sidebar to begin.")
    st.stop()

ext1 = get_file_ext(file1)
ext2 = get_file_ext(file2)

if ext1 != ext2:
    st.error("Please upload two files of the **same type** (both text, both Excel, or both CSV).")
    st.stop()

file_type_label = {
    ".xlsx": "Excel workbook",
    ".xls": "Excel workbook",
    ".csv": "CSV",
    ".txt": "Text file",
}.get(ext1, ext1)

top_col1, top_col2, top_col3 = st.columns([3, 3, 2])
with top_col1:
    st.metric("File 1", file1.name)
with top_col2:
    st.metric("File 2", file2.name)
with top_col3:
    st.metric("Type", file_type_label)

st.markdown("---")

# =========================
# Excel comparison
# =========================

if ext1 in [".xlsx", ".xls"]:
    st.subheader("📊 Excel comparison")

    file1_bytes = file1.getvalue()
    file2_bytes = file2.getvalue()

    xls1 = pd.ExcelFile(io.BytesIO(file1_bytes))
    xls2 = pd.ExcelFile(io.BytesIO(file2_bytes))

    sheet_names1 = xls1.sheet_names
    sheet_names2 = xls2.sheet_names

    mode = st.radio(
        "Comparison mode",
        ["Compare specific sheets", "Compare all matching sheets in both workbooks"],
        horizontal=True,
    )

    results_by_sheet = None

    if mode == "Compare specific sheets":
        c1, c2 = st.columns(2)
        with c1:
            sheet1 = st.selectbox("Sheet from File 1", sheet_names1)
        with c2:
            default_index = (
                sheet_names2.index(sheet1) if sheet1 in sheet_names2 else 0
            )
            sheet2 = st.selectbox("Sheet from File 2", sheet_names2, index=default_index)

        if st.button("Run sheet comparison", type="primary"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            status.write(f"Reading sheet `{sheet1}` from File 1...")
            df1 = xls1.parse(sheet1)
            progress_bar.progress(0.33)

            status.write(f"Reading sheet `{sheet2}` from File 2...")
            df2 = xls2.parse(sheet2)
            progress_bar.progress(0.66)

            status.write("Comparing data...")
            label = f"{sheet1} vs {sheet2}"
            res = compare_two_dfs(df1, df2, label)
            results_by_sheet = {label: res}
            progress_bar.progress(1.0)
            status.write("Sheet comparison complete ✅")

    else:
        common_sheets = sorted(set(sheet_names1).intersection(sheet_names2))
        if not common_sheets:
            st.error(
                "No matching sheet names between the two workbooks. "
                "Rename sheets so they match, or use the 'Compare specific sheets' mode."
            )
        else:
            st.write(
                f"Common sheets to compare: `{', '.join(common_sheets)}`"
            )
            if st.button("Run workbook comparison", type="primary"):
                results_by_sheet = {}
                total = len(common_sheets)
                status = st.empty()
                progress_bar = st.progress(0.0)

                for idx, sheet in enumerate(common_sheets, start=1):
                    status.write(f"Comparing sheet {idx}/{total}: `{sheet}` ...")
                    df1 = xls1.parse(sheet)
                    df2 = xls2.parse(sheet)
                    res = compare_two_dfs(df1, df2, sheet)
                    results_by_sheet[sheet] = res
                    progress_bar.progress(idx / total)

                status.write("Workbook comparison complete ✅")

    if results_by_sheet is not None:
        report_buffer = build_excel_report(results_by_sheet, file1.name, file2.name)
        st.download_button(
            "📥 Download Excel difference report",
            data=report_buffer,
            file_name="excel_comparison_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

        sheet_labels = list(results_by_sheet.keys())
        tabs = st.tabs(sheet_labels)

        for sheet_label, tab in zip(sheet_labels, tabs):
            with tab:
                res = results_by_sheet[sheet_label]

                if res["error"]:
                    st.error(res["error"])
                    continue

                st.markdown(f"### Sheet: `{sheet_label}`")

                diff_report = res["diff_report"]
                diff_mask = res["diff_mask"]
                df1_display = res["df1"]
                df2_display = res["df2"]

                if diff_report is None or diff_report.empty:
                    st.success("No differences found on this sheet.")
                else:
                    st.info(
                        f"{len(diff_report)} cell(s) differ across "
                        f"{diff_report['row'].nunique()} row(s)."
                    )

                col_left, col_right = st.columns(2)

                with col_left:
                    st.caption("File 1")
                    st.dataframe(
                        style_diff(df1_display, diff_mask),
                        use_container_width=True,
                    )

                with col_right:
                    st.caption("File 2")
                    st.dataframe(
                        style_diff(df2_display, diff_mask),
                        use_container_width=True,
                    )

                if diff_report is not None:
                    with st.expander("View difference table for this sheet"):
                        st.dataframe(diff_report, use_container_width=True)


# =========================
# CSV comparison
# =========================

elif ext1 == ".csv":
    st.subheader("📄 CSV comparison")

    fast_mode = st.checkbox(
        "⚡ Treat CSV as text (faster, line-by-line diff)",
        value=False,
        help="Enable this for very large CSVs. Compares files as plain text using a fast HTML diff instead of cell-by-cell.",
    )

    if fast_mode:
        st.info(
            "Fast mode enabled: CSV will be treated as raw text. "
            "You get a line-by-line HTML diff (no Excel export)."
        )

        if st.button("Run fast text-based comparison", type="primary"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            status.write("Building text diff...")
            html = compare_text_files(file1, file2)
            progress_bar.progress(1.0)
            status.write("Comparison complete ✅")

            components.html(html, height=600, scrolling=True)

            st.download_button(
                "📥 Download HTML diff report",
                data=html.encode("utf-8"),
                file_name="csv_text_diff_report.html",
                mime="text/html",
            )
    else:
        st.info(
            "Structured mode: CSV will be read as a table (like Excel). "
            "You get cell-level highlights and an Excel diff report."
        )

        if st.button("Run structured CSV comparison", type="primary"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            status.write("Reading first CSV...")
            df1 = read_csv_smart(file1)
            progress_bar.progress(0.33)

            status.write("Reading second CSV...")
            df2 = read_csv_smart(file2)
            progress_bar.progress(0.66)

            status.write("Comparing data...")
            sheet_label = "CSV"
            res = compare_two_dfs(df1, df2, sheet_label)
            results_by_sheet = {sheet_label: res}
            progress_bar.progress(1.0)
            status.write("Comparison complete ✅")

            report_buffer = build_excel_report(results_by_sheet, file1.name, file2.name)
            st.download_button(
                "📥 Download Excel difference report",
                data=report_buffer,
                file_name="csv_comparison_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

            if res["error"]:
                st.error(res["error"])
            else:
                diff_report = res["diff_report"]
                diff_mask = res["diff_mask"]
                df1_display = res["df1"]
                df2_display = res["df2"]

                if diff_report is None or diff_report.empty:
                    st.success("No differences found.")
                else:
                    st.info(
                        f"{len(diff_report)} cell(s) differ across "
                        f"{diff_report['row'].nunique()} row(s)."
                    )

                col_left, col_right = st.columns(2)

                with col_left:
                    st.caption("File 1")
                    st.dataframe(
                        style_diff(df1_display, diff_mask),
                        use_container_width=True,
                    )

                with col_right:
                    st.caption("File 2")
                    st.dataframe(
                        style_diff(df2_display, diff_mask),
                        use_container_width=True,
                    )

                if diff_report is not None:
                    with st.expander("View difference table for this sheet"):
                        st.dataframe(diff_report, use_container_width=True)


# =========================
# CSV comparison
# =========================

elif ext1 == ".csv":
    st.subheader("📄 CSV comparison")

    fast_mode = st.checkbox(
        "⚡ Treat CSV as text (faster, line-by-line diff)",
        value=False,
        help="Enable this for very large CSVs. Compares files as plain text using a fast HTML diff instead of cell-by-cell.",
    )

    if fast_mode:
        st.info(
            "Fast mode enabled: CSV will be treated as raw text. "
            "You get a line-by-line HTML diff (no Excel export)."
        )

        if st.button("Run fast text-based comparison", type="primary"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            status.write("Building text diff...")
            html = compare_text_files(file1, file2)
            progress_bar.progress(1.0)
            status.write("Comparison complete ✅")

            components.html(html, height=600, scrolling=True)

            st.download_button(
                "📥 Download HTML diff report",
                data=html.encode("utf-8"),
                file_name="csv_text_diff_report.html",
                mime="text/html",
            )
    else:
        st.info(
            "Structured mode: CSV will be read as a table (like Excel). "
            "You get cell-level highlights and an Excel diff report."
        )

        if st.button("Run structured CSV comparison", type="primary"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            status.write("Reading first CSV...")
            df1 = read_csv_smart(file1)
            progress_bar.progress(0.33)

            status.write("Reading second CSV...")
            df2 = read_csv_smart(file2)
            progress_bar.progress(0.66)

            status.write("Comparing data...")
            sheet_label = "CSV"
            res = compare_two_dfs(df1, df2, sheet_label)
            results_by_sheet = {sheet_label: res}
            progress_bar.progress(1.0)
            status.write("Comparison complete ✅")

            report_buffer = build_excel_report(results_by_sheet, file1.name, file2.name)
            st.download_button(
                "📥 Download Excel difference report",
                data=report_buffer,
                file_name="csv_comparison_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

            if res["error"]:
                st.error(res["error"])
            else:
                diff_report = res["diff_report"]
                diff_mask = res["diff_mask"]
                df1_display = res["df1"]
                df2_display = res["df2"]

                if diff_report is None or diff_report.empty:
                    st.success("No differences found.")
                else:
                    st.info(
                        f"{len(diff_report)} cell(s) differ across "
                        f"{diff_report['row'].nunique()} row(s)."
                    )

                col_left, col_right = st.columns(2)

                with col_left:
                    st.caption("File 1")
                    st.dataframe(
                        style_diff(df1_display, diff_mask),
                        use_container_width=True,
                    )

                with col_right:
                    st.caption("File 2")
                    st.dataframe(
                        style_diff(df2_display, diff_mask),
                        use_container_width=True,
                    )

                if diff_report is not None:
                    with st.expander("View difference table"):
                        st.dataframe(diff_report, use_container_width=True)


# =========================
# Text comparison
# =========================

elif ext1 == ".txt":
    st.subheader("📄 Text comparison")

    if st.button("Run text comparison", type="primary"):
        status = st.empty()
        progress_bar = st.progress(0.0)

        status.write("Building text diff...")
        html = compare_text_files(file1, file2)
        progress_bar.progress(1.0)
        status.write("Comparison complete ✅")

        components.html(html, height=600, scrolling=True)

        st.download_button(
            "📥 Download HTML diff report",
            data=html.encode("utf-8"),
            file_name="text_diff_report.html",
            mime="text/html",
        )

# =========================
# Fallback
# =========================

else:
    st.error("Unsupported file type. Use `.txt`, `.xlsx`, `.xls`, or `.csv`.")
