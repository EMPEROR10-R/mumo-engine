"""Optional Excel and PDF report exporters."""

from __future__ import annotations

import json
from typing import Any


def to_excel(results: Any, path: str = "report.xlsx") -> str:
    """Write metrics, diagnostics, and audit metadata to an Excel workbook."""
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise ImportError(
            'Excel export requires the export extra: pip install "mumo-engine[export]"'
        ) from exc
    workbook = Workbook()
    metrics_sheet = workbook.active
    metrics_sheet.title = "Metrics"
    metrics_sheet.append(["Metric", "Value"])
    for name, value in results.metrics.items():
        metrics_sheet.append([name, value])
    details = workbook.create_sheet("Diagnostics")
    details.append(["Section", "Details"])
    details.append(["MI vs. MBV", json.dumps(results.diagnostics.get("MI_vs_MBV", {}))])
    details.append(["Core spreads", json.dumps(results.diagnostics.get("core_spreads", {}))])
    details.append(["Blind-Spot Alerts", json.dumps(results.blind_spot_alerts)])
    details.append(["Audit stamp", json.dumps(results.audit_stamp)])
    workbook.save(path)
    return path


def to_pdf(results: Any, path: str = "report.pdf") -> str:
    """Write an executive summary and metric table to a PDF."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table
    except ImportError as exc:
        raise ImportError(
            'PDF export requires the export extra: pip install "mumo-engine[export]"'
        ) from exc
    document = SimpleDocTemplate(path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Mumo Executive Summary", styles["Title"]),
        Spacer(1, 12),
        Paragraph(results.executive_summary(), styles["BodyText"]),
        Spacer(1, 12),
        Table([["Metric", "Value"]] + [[key, value] for key, value in results.metrics.items()]),
        Spacer(1, 12),
        Paragraph(
            "Audit stamp: {}".format(json.dumps(results.audit_stamp, sort_keys=True)),
            styles["BodyText"],
        ),
    ]
    document.build(story)
    return path


__all__ = ["to_excel", "to_pdf"]
