import json
import time

from db import query


class MonitorService:

    def __init__(self, cooldown_seconds=30):
        self.cooldown_seconds = cooldown_seconds
        self.last_alert_times = {}
        self.record_once_per_source = False
        self.recorded_source_violations = set()

    def get_cameras(self):
        """
        Load all registered cameras from MySQL.
        """
        return query(
            """
            SELECT camera_id, camera_name, source_url, location
            FROM cameras
            ORDER BY camera_id
            """
        )

    def get_zones(self, camera_id):
        """
        Load saved zones for a particular camera.
        """
        rows = query(
            """
            SELECT zone_id, camera_id, zone_type, polygon_json
            FROM restricted_zones
            WHERE camera_id = %s
            """,
            (camera_id,)
        )

        zones = []

        for row in rows:
            try:
                polygon = json.loads(row["polygon_json"])

                if not isinstance(polygon, list) or len(polygon) < 3:
                    continue

                zones.append({
                    "zone_id": row["zone_id"],
                    "zone_type": row["zone_type"],
                    "polygon": polygon
                })

            except (ValueError, TypeError, KeyError):
                print(
                    "Skipping invalid zone:",
                    row.get("zone_id")
                )

        return zones

    def should_record(self, camera_id, violation_type, track_id=None):
        """Check eligibility without marking the violation as recorded."""
        key = (camera_id, violation_type, track_id)

        if self.record_once_per_source:
            return key not in self.recorded_source_violations

        current_time = time.monotonic()
        previous_time = self.last_alert_times.get(key, 0)

        return (
            current_time - previous_time
            >= self.cooldown_seconds
        )

    def mark_recorded(self, camera_id, violation_type, track_id=None):
        """Mark a violation after its database save succeeds."""
        key = (camera_id, violation_type, track_id)

        if self.record_once_per_source:
            self.recorded_source_violations.add(key)
        else:
            self.last_alert_times[key] = time.monotonic()

    def record_violation(
        self,
        camera_id,
        violation,
        snapshot_path=None,
        video_id=None
    ):
        """
        Save a violation and create a dashboard alert.
        """

        violation_name = violation["violation_type"]

        # Map the rules-engine name to the existing DB name.
        type_mapping = {
            "Restricted Zone Entry": "Restricted Zone Entry",
        }

        database_name = type_mapping.get(violation_name, violation_name)

        violation_type = query(
            """
            SELECT type_id
            FROM violation_types
            WHERE type_name = %s
            LIMIT 1
            """,
            (database_name,),
            one=True
        )

        if not violation_type:
            raise ValueError(
                f"Violation type not found: {database_name}"
            )

        # Insert violation record.
        violation_id = query(
            """
            INSERT INTO violations
            (
                type_id,
                camera_id,
                video_id,
                track_id,
                detected_at,
                confidence,
                snapshot_path
            )
            VALUES
            (
                %s,
                %s,
                %s,
                %s,
                NOW(),
                %s,
                %s
            )
            """,
            (
                violation_type["type_id"],
                camera_id,
                video_id,
                violation.get("track_id"),
                violation["confidence"],
                snapshot_path
            ),
            commit=True
        )

        if not violation_id:
            raise RuntimeError("Failed to save violation.")

        # Create a dashboard alert.
        alert_id = query(
            """
            INSERT INTO alerts
            (
                violation_id,
                channel,
                status
            )
            VALUES
            (
                %s,
                'Dashboard',
                'New'
            )
            """,
            (violation_id,),
            commit=True
        )

        return {
            "violation_id": violation_id,
            "alert_id": alert_id
        }