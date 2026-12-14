
from monitor_service import MonitorService


service = MonitorService()

print("\nTesting camera database connection...")

cameras = service.get_cameras()

print("Registered cameras:", len(cameras))

for camera in cameras:
    print(
        camera["camera_id"],
        camera["camera_name"],
        camera["source_url"],
        camera["location"]
    )

    print("\nLoading zones for this camera...")

    zones = service.get_zones(camera["camera_id"])

    print("Zones found:", len(zones))

    for zone in zones:
        print(
            zone["zone_id"],
            zone["zone_type"],
            zone["polygon"]
        )

print("\nDatabase monitoring service test completed.")
