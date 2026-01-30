from pathlib import Path
from typing import Optional
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
from fpdf import FPDF

from logging_utils import load_history

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_pdf_report(output_path: Optional[str] = None) -> str:
    records = load_history()
    if not records:
        raise ValueError("Нет данных в истории для отчёта.")

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    plt.figure(figsize=(6, 4))
    plt.plot(df["timestamp"], df["bicycle_count"], marker="o")
    plt.xlabel("Time")
    plt.ylabel("Number of bicycles")
    plt.title("Bicycles over time")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plot1_path = REPORTS_DIR / "plot_bicycle_over_time.png"
    plt.savefig(plot1_path, dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    max_bikes = int(df["bicycle_count"].max())
    bins = range(0, max_bikes + 2)
    plt.hist(df["bicycle_count"], bins=bins, edgecolor="black")
    plt.xlabel("Bicycles per image")
    plt.ylabel("Number of requests")
    plt.title("Distribution of bicycles per image")
    plt.tight_layout()
    plot2_path = REPORTS_DIR / "plot_bicycle_hist.png"
    plt.savefig(plot2_path, dpi=150)
    plt.close()

    if output_path is None:
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = REPORTS_DIR / f"bike_report_{timestamp_str}.pdf"
    else:
        output_path = Path(output_path)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Bike parking analytics report", ln=True)

    pdf.ln(4)
    pdf.set_font("Arial", "", 11)
    pdf.multi_cell(
        0,
        5,
        "This report summarizes bicycle detection results obtained "
        "from the web application. Each row corresponds to one processed image.",
    )

    pdf.ln(6)
    pdf.set_font("Arial", "B", 11)
    pdf.cell(45, 8, "Timestamp", border=1)
    pdf.cell(25, 8, "Bicycles", border=1)
    pdf.cell(30, 8, "Total objects", border=1)
    pdf.cell(25, 8, "Time [s]", border=1)
    pdf.cell(30, 8, "Occ. class", border=1)
    pdf.ln()

    occ_label_map = {
        "пусто": "empty",
        "низкая": "low",
        "средняя": "medium",
        "высокая": "high",
    }

    pdf.set_font("Arial", "", 9)
    for _, row in df.iterrows():
        ts_str = row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        bicycles = str(row["bicycle_count"])
        total = str(row["total_detections"])
        tproc = str(row["processing_time_sec"])
        occ_class = str(row.get("occupancy_class", ""))
        occ_label_ru = row.get("occupancy_label", "")
        occ_label_en = occ_label_map.get(occ_label_ru, "")

        pdf.cell(45, 6, ts_str, border=1)
        pdf.cell(25, 6, bicycles, border=1)
        pdf.cell(30, 6, total, border=1)
        pdf.cell(25, 6, tproc, border=1)
        pdf.cell(30, 6, f"{occ_class} ({occ_label_en})", border=1)
        pdf.ln()
        if pdf.get_y() > 260:
            pdf.add_page()

        pdf.add_page()
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 10, "Plots", ln=True)

        pdf.set_font("Arial", "", 11)
        pdf.multi_cell(0, 5, "Bicycles count over time:")
        pdf.ln(3)
        pdf.image(str(plot1_path), w=180)

        pdf.ln(5)
        pdf.multi_cell(0, 5, "Distribution of bicycles per image:")
        pdf.ln(3)
        pdf.image(str(plot2_path), w=180)

        pdf.output(str(output_path))
        return str(output_path)
