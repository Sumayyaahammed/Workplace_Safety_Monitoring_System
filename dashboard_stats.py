"""Statistics for the dashboard: trends, risk areas and peak times."""

from datetime import date, timedelta

from db import query

RANGES = (7, 30, 90)
CATEGORY_COLORS = {"PPE": "#f2b04b", "Zone": "#f06a62", "Machine Guard": "#5b86d6"}
SPARE_COLORS = ["#58b89a", "#b08be0", "#d8b77e", "#7fc6ee"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def share(part, whole):
    return round(100 * part / whole) if whole else 0


def change(now, before):
    """Percent change against the earlier period, or None if there is no earlier data."""
    if not before:
        return None
    return round(100 * (now - before) / before)


def get_dashboard_stats(days=30):
    days = days if days in RANGES else 30
    today = date.today()
    start = today - timedelta(days=days - 1)
    before_start = start - timedelta(days=days)

    daily_rows = query(
        """
        SELECT DATE(v.detected_at) AS day, t.category AS category, COUNT(*) AS total
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        WHERE v.detected_at >= %s
        GROUP BY DATE(v.detected_at), t.category
        """,
        (before_start,),
    )
    type_rows = query(
        """
        SELECT t.type_name AS label, t.category AS category, COUNT(*) AS total
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        WHERE v.detected_at >= %s
        GROUP BY t.type_id, t.type_name, t.category
        ORDER BY total DESC
        """,
        (start,),
    )
    source_rows = query(
        """
        SELECT COALESCE(c.camera_name, 'Uploaded video') AS label, COUNT(*) AS total
        FROM violations AS v
        LEFT JOIN cameras AS c ON v.camera_id = c.camera_id
        WHERE v.detected_at >= %s
        GROUP BY label
        ORDER BY total DESC
        LIMIT 6
        """,
        (start,),
    )
    heat_rows = query(
        """
        SELECT DAYOFWEEK(detected_at) AS dow, HOUR(detected_at) AS hr, COUNT(*) AS total
        FROM violations
        WHERE detected_at >= %s
        GROUP BY DAYOFWEEK(detected_at), HOUR(detected_at)
        """,
        (start,),
    )
    recent_rows = query(
        """
        SELECT t.type_name, t.category, v.detected_at, c.camera_name
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        LEFT JOIN cameras AS c ON v.camera_id = c.camera_id
        ORDER BY v.detected_at DESC
        LIMIT 6
        """
    )
    all_total = query("SELECT COUNT(*) AS total FROM violations", one=True)["total"]

    # Violations per day, split by category, for this period and the one before it.
    per_day = {}
    for row in daily_rows:
        per_day.setdefault(str(row["day"]), {})[row["category"]] = row["total"]

    every_day = [before_start + timedelta(days=i) for i in range(days * 2)]
    day_totals = [sum(per_day.get(str(d), {}).values()) for d in every_day]
    average = []
    for i in range(len(every_day)):
        window = day_totals[max(0, i - 6): i + 1]
        average.append(round(sum(window) / len(window), 2))

    period_days = every_day[days:]
    period_totals = day_totals[days:]
    total = sum(period_totals)
    before_total = sum(day_totals[:days])

    # Categories in the period, largest first, each with a fixed colour.
    category_totals = {}
    for row in type_rows:
        category_totals[row["category"]] = category_totals.get(row["category"], 0) + row["total"]
    ordered = sorted(category_totals, key=category_totals.get, reverse=True)
    spare = iter(SPARE_COLORS)
    categories = [
        {
            "label": name,
            "value": category_totals[name],
            "color": CATEGORY_COLORS.get(name) or next(spare, "#9ba8bd"),
        }
        for name in ordered
    ]
    colors = {item["label"]: item["color"] for item in categories}

    series = [
        {
            "label": item["label"],
            "color": item["color"],
            "values": [per_day.get(str(d), {}).get(item["label"], 0) for d in period_days],
        }
        for item in categories
    ]

    # Shares are measured against the records counted in the type query.
    counted = sum(row["total"] for row in type_rows)

    # Violation types with their share and running total (Pareto view).
    running = 0
    types = []
    for row in type_rows:
        running += row["total"]
        types.append({
            "label": row["label"],
            "category": row["category"],
            "color": colors.get(row["category"], "#9ba8bd"),
            "value": row["total"],
            "share": share(row["total"], counted),
            "running": share(running, counted),
        })

    sources = [
        {"label": row["label"], "value": row["total"], "share": share(row["total"], counted)}
        for row in source_rows
    ]

    # Weekday by hour heat map and peak times.
    grid = [[0] * 24 for _ in range(7)]
    for row in heat_rows:
        grid[(row["dow"] + 5) % 7][row["hr"]] += row["total"]
    by_hour = [sum(grid[d][h] for d in range(7)) for h in range(24)]
    by_weekday = [sum(row) for row in grid]
    peak_hour = by_hour.index(max(by_hour)) if total else None
    busiest_day = WEEKDAYS[by_weekday.index(max(by_weekday))] if total else None

    # Plain-language findings for the supervisor.
    insights = []
    movement = change(total, before_total)
    if total:
        if movement is not None:
            word = "up" if movement > 0 else "down" if movement < 0 else "unchanged"
            insights.append({
                "tone": "bad" if movement > 0 else "good" if movement < 0 else "info",
                "text": (
                    f"Violations are {word} {abs(movement)}% compared with the previous {days} days."
                    if movement else f"Violations are unchanged compared with the previous {days} days."
                ),
            })
        top = types[0]
        insights.append({"tone": "info", "text": f"{top['label']} is the most frequent violation: {top['value']} of {total} records ({top['share']}%)."})
        if len(types) > 1:
            insights.append({"tone": "info", "text": f"The top two violation types make up {types[1]['running']}% of all records."})
        if sources:
            insights.append({"tone": "info", "text": f"{sources[0]['label']} has the most violations ({sources[0]['share']}% of the total)."})
        insights.append({"tone": "info", "text": f"Most violations happen between {peak_hour:02d}:00 and {(peak_hour + 1) % 24:02d}:00. {busiest_day} is the busiest day."})

    return {
        "days": days,
        "ranges": list(RANGES),
        "total": total,
        "before_total": before_total,
        "change": movement,
        "all_total": all_total,
        "today": day_totals[-1],
        "yesterday": day_totals[-2],
        "top_type": types[0] if types else None,
        "peak_hour": peak_hour,
        "busiest_day": busiest_day,
        "categories": categories,
        "types": types,
        "sources": sources,
        "insights": insights,
        "trend": {
            "labels": [d.strftime("%d %b") for d in period_days],
            "totals": period_totals,
            "average": average[days:],
            "series": series,
        },
        "heat": {"grid": grid, "max": max(max(row) for row in grid), "days": WEEKDAYS},
        "recent": [
            {
                "type": row["type_name"],
                "category": row["category"],
                "source": row["camera_name"] or "Uploaded video",
                "time": row["detected_at"].strftime("%d %b, %H:%M"),
            }
            for row in recent_rows
        ],
    }