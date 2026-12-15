"""Statistics for the dashboard: trends, risk areas and peak times."""

from datetime import date, datetime, timedelta

from db import query
from shifts import clock, load_shifts

RANGES = (7, 30, 90)
CATEGORY_COLORS = {"PPE": "#f2b04b", "Zone": "#f06a62", "Machine Guard": "#5b86d6"}
SPARE_COLORS = ["#58b89a", "#b08be0", "#d8b77e", "#7fc6ee"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SHIFT_COLORS = ["#f2b04b", "#5b86d6", "#b08be0", "#58b89a", "#f06a62", "#7fc6ee"]


def find_shift(name, shifts):
    """Return the position of the shift called name, or None for all shifts."""
    for i, item in enumerate(shifts):
        if str(name).lower() == item["name"].lower():
            return i
    return None


def minute_of_day(column):
    return f"(HOUR({column}) * 60 + MINUTE({column}))"


def shift_filter(shift, column):
    """SQL and values that keep only violations inside one shift."""
    if shift is None:
        return "", ()
    begin, finish = shift["start"], shift["end"]
    minute = minute_of_day(column)
    if begin < finish:
        return f" AND {minute} >= %s AND {minute} < %s", (begin, finish)
    return f" AND ({minute} >= %s OR {minute} < %s)", (begin, finish)


def shift_index(minute, shifts):
    for i, item in enumerate(shifts):
        start, end = item["start"], item["end"]
        if (start <= minute < end) if start < end else (minute >= start or minute < end):
            return i
    return None


def share(part, whole):
    return round(100 * part / whole) if whole else 0


def change(now, before):
    """Percent change against the earlier period, or None if there is no earlier data."""
    if not before:
        return None
    return round(100 * (now - before) / before)


def get_dashboard_stats(days=30, shift=None):
    days = days if days in RANGES else 30
    today = date.today()
    start = today - timedelta(days=days - 1)
    before_start = start - timedelta(days=days)

    SHIFTS = load_shifts()
    chosen = find_shift(shift, SHIFTS)
    only, only_args = shift_filter(SHIFTS[chosen] if chosen is not None else None, "v.detected_at")

    daily_rows = query(
        """
        SELECT DATE(v.detected_at) AS day, t.category AS category, COUNT(*) AS total
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        WHERE v.detected_at >= %s{only}
        GROUP BY DATE(v.detected_at), t.category
        """.format(only=only),
        (before_start, *only_args),
    )
    type_rows = query(
        """
        SELECT t.type_name AS label, t.category AS category, COUNT(*) AS total
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        WHERE v.detected_at >= %s{only}
        GROUP BY t.type_id, t.type_name, t.category
        ORDER BY total DESC
        """.format(only=only),
        (start, *only_args),
    )
    source_rows = query(
        """
        SELECT COALESCE(c.camera_name, 'Uploaded video') AS label, COUNT(*) AS total
        FROM violations AS v
        LEFT JOIN cameras AS c ON v.camera_id = c.camera_id
        WHERE v.detected_at >= %s{only}
        GROUP BY label
        ORDER BY total DESC
        LIMIT 6
        """.format(only=only),
        (start, *only_args),
    )
    heat_rows = query(
        """
        SELECT DAYOFWEEK(detected_at) AS dow, HOUR(detected_at) AS hr, COUNT(*) AS total
        FROM violations AS v
        WHERE v.detected_at >= %s{only}
        GROUP BY DAYOFWEEK(detected_at), HOUR(detected_at)
        """.format(only=only),
        (start, *only_args),
    )
    recent_rows = query(
        """
        SELECT t.type_name, t.category, v.detected_at, c.camera_name
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        LEFT JOIN cameras AS c ON v.camera_id = c.camera_id
        WHERE 1 = 1{only}
        ORDER BY v.detected_at DESC
        LIMIT 6
        """.format(only=only),
        only_args,
    )
    all_total = query("SELECT COUNT(*) AS total FROM violations", one=True)["total"]
    shift_rows = query(
        """
        SELECT (HOUR(v.detected_at) * 60 + MINUTE(v.detected_at)) AS mn, t.type_name AS label, COUNT(*) AS total
        FROM violations AS v
        JOIN violation_types AS t ON v.type_id = t.type_id
        WHERE v.detected_at >= %s
        GROUP BY mn, t.type_name
        """,
        (start,),
    )
    today_rows = query(
        """
        SELECT v.detected_at AS detected_at
        FROM violations AS v
        WHERE v.detected_at >= %s{only}
        ORDER BY v.detected_at
        """.format(only=only),
        (today, *only_args),
    )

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

    # Violations by work shift, with the most frequent types in each shift.
    shift_totals = [0] * len(SHIFTS)
    shift_types = [{} for _ in SHIFTS]
    for row in shift_rows:
        i = shift_index(int(row["mn"]), SHIFTS)
        if i is None:
            continue
        shift_totals[i] += row["total"]
        shift_types[i][row["label"]] = shift_types[i].get(row["label"], 0) + row["total"]

    shift_sum = sum(shift_totals)
    current_shift = shift_index(datetime.now().hour * 60 + datetime.now().minute, SHIFTS)
    shifts = []
    for i, item in enumerate(SHIFTS):
        name = item["name"]
        ranked = sorted(shift_types[i].items(), key=lambda pair: pair[1], reverse=True)
        shifts.append({
            "name": name,
            "hours": f"{clock(item['start'])} to {clock(item['end'])}",
            "value": shift_totals[i],
            "share": share(shift_totals[i], shift_sum),
            "color": SHIFT_COLORS[i % len(SHIFT_COLORS)],
            "current": i == current_shift,
            "top": [{"label": label, "value": value} for label, value in ranked[:3]],
        })

    # Today: when the first violation happened and how the day is going.
    today_times = [row["detected_at"] for row in today_rows]
    today_hours = [0] * 24
    today_shift_totals = [0] * len(SHIFTS)
    for moment in today_times:
        today_hours[moment.hour] += 1
        i = shift_index(moment.hour * 60 + moment.minute, SHIFTS)
        if i is not None:
            today_shift_totals[i] += 1
    today_detail = {
        "first": today_times[0].strftime("%H:%M") if today_times else None,
        "last": today_times[-1].strftime("%H:%M") if today_times else None,
        "first_shift": (
            SHIFTS[shift_index(today_times[0].hour * 60 + today_times[0].minute, SHIFTS)]["name"]
            if today_times and shift_index(today_times[0].hour * 60 + today_times[0].minute, SHIFTS) is not None else None
        ),
        "hours": today_hours,
        "max_hour": max(today_hours),
        "shifts": [
            {"name": SHIFTS[i]["name"], "color": SHIFT_COLORS[i % len(SHIFT_COLORS)], "value": today_shift_totals[i]}
            for i in range(len(SHIFTS))
        ],
    }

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
        if shift_sum:
            worst = max(shifts, key=lambda item: item["value"])
            insights.append({"tone": "info", "text": f"The {worst['name']} shift ({worst['hours']}) has the most violations: {worst['value']} records ({worst['share']}%)."})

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
        "shifts": shifts,
        "shift": SHIFTS[chosen]["name"] if chosen is not None else "",
        "shift_hours": f"{clock(SHIFTS[chosen]['start'])} to {clock(SHIFTS[chosen]['end'])}" if chosen is not None else "",
        "shift_names": [item["name"] for item in SHIFTS],
        "today_detail": today_detail,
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