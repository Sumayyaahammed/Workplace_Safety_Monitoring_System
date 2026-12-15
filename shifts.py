"""Work shifts set by the admin. Times are stored as minutes after midnight."""

from db import query

MAX_SHIFTS = 6

# Used until the admin saves shifts (or if the shifts table does not exist yet).
DEFAULT_SHIFTS = [
    {"id": None, "name": "Morning", "start": 6 * 60, "end": 14 * 60},
    {"id": None, "name": "Afternoon", "start": 14 * 60, "end": 22 * 60},
    {"id": None, "name": "Night", "start": 22 * 60, "end": 6 * 60},
]


def clock(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def to_minutes(text):
    """Turn '14:30' into 870. Returns None if the text is not a time."""
    try:
        hour, minute = str(text).strip().split(":")[:2]
        hour, minute = int(hour), int(minute)
    except ValueError:
        return None
    if 0 <= hour < 24 and 0 <= minute < 60:
        return hour * 60 + minute
    return None


def load_shifts():
    """Saved shifts in start order, or the defaults when none are saved."""
    try:
        rows = query(
            """
            SELECT shift_id, shift_name,
                   TIME_TO_SEC(start_time) DIV 60 AS start_min,
                   TIME_TO_SEC(end_time) DIV 60 AS end_min
            FROM shifts
            ORDER BY start_time
            """
        )
    except Exception as error:
        print("Shifts not loaded (run shifts.sql?):", error)
        rows = None
    if not rows:
        return [dict(item) for item in DEFAULT_SHIFTS]
    return [
        {"id": row["shift_id"], "name": row["shift_name"],
         "start": int(row["start_min"]), "end": int(row["end_min"])}
        for row in rows
    ]


def minutes_in(start, end):
    """Every minute of the day inside a shift. A shift may cross midnight."""
    if start < end:
        return set(range(start, end))
    return set(range(start, 1440)) | set(range(0, end))


def check_shift(name, start, end, others):
    """Return a message if the shift cannot be saved, otherwise None."""
    if not name:
        return "Enter a shift name."
    if len(name) > 40:
        return "The shift name must be 40 characters or fewer."
    if start is None or end is None:
        return "Enter a valid start and end time."
    if start == end:
        return "The start and end time must be different."
    mine = minutes_in(start, end)
    for other in others:
        if other["name"].lower() == name.lower():
            return f"There is already a shift called {other['name']}."
        if mine & minutes_in(other["start"], other["end"]):
            return (f"{name} overlaps {other['name']} "
                    f"({clock(other['start'])} to {clock(other['end'])}). Change the times so shifts do not overlap.")
    return None