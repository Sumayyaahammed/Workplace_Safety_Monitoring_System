import csv
import io
from collections import Counter

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table


def source(row):
    if row["camera_id"]:
        return row.get("camera_name") or "Camera %s" % row["camera_id"]
    if row["video_id"]:
        return "Video %s" % row["video_id"]
    return "Unknown"


def csv_report(rows):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Type", "Category", "Time", "Source", "Confidence"])
    for row in rows:
        writer.writerow([
            row["violation_id"],
            row["type_name"],
            row["category"],
            row["detected_at"],
            source(row),
            row["confidence"],
        ])
    return output.getvalue()


def bar_chart(counts):
    """Horizontal bars, one per (label, count) pair."""
    height = 18 * len(counts)
    drawing = Drawing(450, height)
    largest = max(count for _, count in counts)

    for index, (label, count) in enumerate(counts):
        y = height - 18 * (index + 1) + 4
        width = 240 * count / largest
        drawing.add(String(0, y + 2, str(label)[:28], fontSize=9))
        drawing.add(Rect(160, y, width, 11, strokeColor=None,
                         fillColor=colors.HexColor("#1d4ed8")))
        drawing.add(String(166 + width, y + 2, str(count), fontSize=9))

    return drawing


def pdf_report(rows, path, title="Safety Violation Report"):
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph("Total violations: %d" % len(rows), styles["Normal"]),
    ]
    if len(rows) >= 1000:
        story.append(Paragraph(
            "Only the latest 1,000 records are included.", styles["Normal"]))

    if rows:
        by_type = Counter(row["type_name"] for row in rows)
        by_source = Counter(source(row) for row in rows)
        by_day = Counter(str(row["detected_at"])[:10] for row in rows)
        by_month = Counter(str(row["detected_at"])[:7] for row in rows)

        for heading, counts in (
            ("By violation type", by_type.most_common()),
            ("By camera or video", by_source.most_common(15)),
            ("By day (latest 14 days with violations)",
             sorted(by_day.items())[-14:]),
            ("By month", sorted(by_month.items())[-12:]),
        ):
            story.append(Paragraph(heading, styles["Heading2"]))
            story.append(bar_chart(counts))

    data = [["ID", "Type", "Time", "Source", "Confidence"]]
    data.extend([
        row["violation_id"],
        row["type_name"],
        str(row["detected_at"]),
        source(row),
        str(row["confidence"]),
    ] for row in rows)

    story += [Spacer(1, 16), Paragraph("Records", styles["Heading2"]),
              Table(data, repeatRows=1, style=[
                  ("FONTSIZE", (0, 0), (-1, -1), 8),
                  ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                  ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
              ])]

    SimpleDocTemplate(path, pagesize=A4).build(story)