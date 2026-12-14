"""Stops live monitoring saving the same violation on every frame. Run once."""
import re
import shutil
from pathlib import Path

path = Path("monitor.py")
text = path.read_text(encoding="utf-8")

if "service.mark_recorded(" in text:
    raise SystemExit("Already fixed. Nothing changed.")

pattern = r'\n([ \t]*)print\("SUCCESS: VIOLATION SAVED", result\)'
new_text, count = re.subn(
    pattern,
    lambda m: (f'\n{m[1]}service.mark_recorded(\n{m[1]}    selected_id, '
               f'violation["violation_type"], track_id)' + m[0]),
    text)

if count != 1:
    raise SystemExit("Could not find the line in monitor.py. Nothing changed.")

shutil.copy(path, "monitor.py.duplicates.bak")
path.write_text(new_text, encoding="utf-8")
print("monitor.py fixed.")