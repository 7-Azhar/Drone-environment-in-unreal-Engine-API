import airsim
import cv2
import numpy as np
from ultralytics import YOLO
import time
import requests
import json
import math
from datetime import datetime

print("🚁 SAR Drone Vision Prototype v5 - Yaw + Dashboard + Spiral Search")

# Flask server URL (same machine)
DASHBOARD_URL = "http://localhost:5000/detections"

client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

client.takeoffAsync().join()
client.moveToZAsync(1, 1.5).join()  # Stable hover altitude

# Your C2A model
model = YOLO(r"C:\Users\azhar\CODES\New folder\models\best_c2a_yolov8n.pt")

total_detections = 0
high_conf_detections = 0

# Spiral pattern (21 waypoints)
search_points = [
    (0, 0, 5),      # Center start
    (4, 0, 5), (4, 4, 5), (-4, 4, 5), (-4, 0, 5), (-4, -4, 5),
    (4, -4, 5), (6, -2, 5), (6, 2, 5), (2, 6, 5), (-2, 6, 5),
    (-6, 2, 5), (-6, -2, 5), (0, 8, 5), (8, 0, 5), (0, -8, 5),
    (-8, 0, 5), (6, 6, 5), (6, -6, 5), (-6, 6, 5), (-6, -6, 5),
    (8, 8, 5), (8, -8, 5), (-8, 8, 5), (-8, -8, 5)  # Corners
]

print(f"🗺️ Spiral search: {len(search_points)} waypoints (3s scans + yaw rotation)")
print(f"📡 Streaming detections to dashboard: {DASHBOARD_URL}")

def send_detections_to_dashboard(dets, drone_lat=17.7, drone_lon=83.3):
    """Send detections to Flask dashboard."""
    payload = {
        "timestamp": datetime.utcnow().isoformat(),
        "lat": drone_lat,      # TODO: replace with real GPS
        "lon": drone_lon,
        "num_detections": len(dets),
        "detections": dets
    }
    try:
        requests.post(DASHBOARD_URL, json=payload, timeout=0.5)
        print(f"   📡 Sent {len(dets)} detections to dashboard")
    except Exception as e:
        print(f"   ⚠️ Dashboard send failed: {e}")

def yaw_to_next(curr, nxt):
    """Calculate yaw angle to face next waypoint."""
    dx = nxt[0] - curr[0]
    dy = nxt[1] - curr[1]
    return math.degrees(math.atan2(dy, dx))

for i, waypoint in enumerate(search_points):
    print(f"\n📍 Waypoint {i+1}/{len(search_points)}: {waypoint}")
    
    # Calculate yaw to next waypoint (loop back to start)
    next_wp = search_points[(i + 1) % len(search_points)]
    yaw = yaw_to_next(waypoint, next_wp)
    
    yaw_mode = airsim.YawMode()
    yaw_mode.is_rate = False
    yaw_mode.yaw_or_rate = yaw
    
    try:
        print(f"   ↻ Rotating {yaw:.1f}° toward next waypoint...")
        
        client.moveToPositionAsync(
            waypoint[0], waypoint[1], waypoint[2],
            2.0,  # Speed
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=yaw_mode
        ).join()
        
        time.sleep(0.5)  # Stabilize
        
        print("   🔍 Scanning 3s (conf>0.65 + size filter)...")
        scan_start = time.time()
        
        # Collect detections for this waypoint
        waypoint_dets = []
        
        while time.time() - scan_start < 3:
            raw = client.simGetImage("0", airsim.ImageType.Scene)
            if raw is None:
                continue
            
            img1d = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(img1d, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue
            
            # YOLO detection
            results = model(frame, imgsz=640, verbose=False)
            annotated = results[0].plot()
            
            # STRICT FILTERS: only realistic persons
            frame_dets = []
            for box in results[0].boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Filter 1: person class + high confidence
                if cls != 0 or conf < 0.65:
                    continue
                
                # Filter 2: reasonable size
                bbox_w = x2 - x1
                bbox_h = y2 - y1
                bbox_area = bbox_w * bbox_h
                
                if bbox_area < 200 or bbox_area > 30000:
                    continue
                
                # Filter 3: reasonable aspect ratio
                aspect_ratio = bbox_w / bbox_h
                if aspect_ratio < 0.2 or aspect_ratio > 3.0:
                    continue
                
                # VALID DETECTION! Add to lists
                total_detections += 1
                high_conf_detections += 1 if conf > 0.75 else 0
                
                # Format for dashboard
                frame_dets.append({
                    "class_id": cls,
                    "class_name": model.names[cls],
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "area": bbox_area,
                    "aspect_ratio": aspect_ratio
                })
                
                print(f"   🎯 PERSON #{total_detections}: {conf:.2f} (size:{bbox_area}, AR:{aspect_ratio:.1f})")
            
            # Send detections for this frame
            if frame_dets:
                waypoint_dets.extend(frame_dets)
                send_detections_to_dashboard(frame_dets)
            
            cv2.imshow("🚁 SAR Drone - Yaw + Filtered", annotated)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to abort
                break
        
        print(f"   📊 Waypoint summary: {len(waypoint_dets)} detections")
        
    except KeyboardInterrupt:
        print("\n⏹️ Aborted by user")
        break
    except Exception as e:
        print(f"   ❌ Waypoint error: {e}")
        continue

print(f"\n✅ Mission complete!")
print(f"Total detections (strict): {total_detections}")
print(f"High confidence (>0.75): {high_conf_detections}")

# Return home safely
print("🏠 Returning home...")
try:
    client.moveToPositionAsync(0, 0, 1, 3).join()
    client.landAsync().join()
except:
    pass

client.armDisarm(False)
client.enableApiControl(False)
cv2.destroyAllWindows()