import io
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


def _auto_fit_columns(ws: Any) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = str(cell.value or "")
            if len(val) > max_len:
                max_len = len(val)
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 48)


def build_benchmark_excel_bytes(
    current_summary: dict[str, Any],
    all_versions: list[dict[str, Any]],
    epoch_history: list[dict[str, Any]] | None = None,
) -> bytes:
    """Create a multi-sheet .xlsx workbook containing version metrics, history, and epoch logs."""
    wb = Workbook()

    header_fill = PatternFill(start_color="0E7490", end_color="0E7490", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    best_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    bold_font = Font(bold=True)

    # Sheet 1: Current Version Summary
    ws1 = wb.active
    ws1.title = "Version_Benchmark"
    ws1.append(["Metric / Field", "Value"])
    for cell in ws1[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center")

    summary_rows = [
        ("Annotation Class", current_summary.get("class_name")),
        ("Version Tag", current_summary.get("version_tag")),
        ("Engine / License", current_summary.get("engine_label")),
        ("Training Strategy", current_summary.get("training_mode_label")),
        ("Parent / Baseline Version", current_summary.get("parent_version_tag") or "None (Baseline)"),
        ("Compute Device", str(current_summary.get("device_mode", "")).upper()),
        ("Architecture / Size", current_summary.get("model_variant")),
        ("Image Size (imgsz)", current_summary.get("imgsz")),
        ("Precision Mode", str(current_summary.get("precision_mode", "fp32")).upper()),
        ("Epochs Completed / Target", current_summary.get("epochs")),
        ("New Images Trained (This Version)", current_summary.get("total_images")),
        ("Cumulative Dataset Images", current_summary.get("cumulative_images")),
        (
            "Dataset Split (Train / Val / Test)",
            f"{current_summary.get('train_count', 0)} / {current_summary.get('val_count', 0)} / {current_summary.get('test_count', 0)}",
        ),
        ("Accuracy / F1 (%)", current_summary.get("accuracy")),
        ("Precision (%)", current_summary.get("precision_score")),
        ("Recall (%)", current_summary.get("recall_score")),
        ("mAP50 (%)", current_summary.get("map50")),
        ("mAP50-95 (%)", current_summary.get("map50_95")),
        ("Inference Latency (ms / image)", current_summary.get("latency_ms")),
        ("Drive Output Folder", current_summary.get("drive_folder_path")),
        ("Completed At (UTC)", current_summary.get("completed_at")),
    ]
    for k, v in summary_rows:
        ws1.append([k, v if v is not None else "N/A"])
    for r in range(2, ws1.max_row + 1):
        ws1.cell(row=r, column=1).font = bold_font
    _auto_fit_columns(ws1)

    # Sheet 2: All Versions History (with Best Model marker)
    ws2 = wb.create_sheet("All_Versions_History")
    headers = [
        "Version",
        "Engine / License",
        "Strategy",
        "Trained Images",
        "Cumulative Images",
        "Split (T/V/Te)",
        "Epochs",
        "ImgSz",
        "Architecture",
        "Precision",
        "Device",
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "mAP50 (%)",
        "mAP50-95 (%)",
        "Latency (ms)",
        "Best Model",
        "Timestamp",
    ]
    ws2.append(headers)
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font

    best_map = max(
        (float(v.get("map50") or -1.0) for v in all_versions if v.get("status") == "completed" or v.get("version_tag") == current_summary.get("version_tag")),
        default=-1.0,
    )

    for v in all_versions:
        is_best = best_map >= 0 and float(v.get("map50") or -1.0) == best_map
        row_idx = ws2.max_row + 1
        ws2.append([
            v.get("version_tag"),
            "Apache-2.0 (YOLOX)" if v.get("engine_type") == "apache_yolox" else "Ultralytics",
            "Fine Tuning (+prev best.pt)" if v.get("training_mode") == "incremental" else "Baseline",
            v.get("total_images"),
            v.get("cumulative_images") or v.get("total_images"),
            f"{v.get('train_count', 0)}/{v.get('val_count', 0)}/{v.get('test_count', 0)}",
            v.get("epochs"),
            v.get("imgsz"),
            v.get("model_variant"),
            str(v.get("precision_mode", "fp32")).upper(),
            str(v.get("device_mode", "cpu")).upper(),
            v.get("accuracy"),
            v.get("precision_score"),
            v.get("recall_score"),
            v.get("map50"),
            v.get("map50_95"),
            v.get("latency_ms"),
            "★ BEST" if is_best else "",
            v.get("completed_at") or v.get("created_at") or "",
        ])
        if is_best:
            for cell in ws2[row_idx]:
                cell.fill = best_fill
                cell.font = bold_font
    _auto_fit_columns(ws2)

    # Sheet 3: Epoch History
    if epoch_history:
        ws3 = wb.create_sheet("Epoch_History")
        keys = list(epoch_history[0].keys())
        ws3.append(keys)
        for cell in ws3[1]:
            cell.fill = header_fill
            cell.font = header_font
        for row in epoch_history:
            ws3.append([row.get(k) for k in keys])
        _auto_fit_columns(ws3)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
