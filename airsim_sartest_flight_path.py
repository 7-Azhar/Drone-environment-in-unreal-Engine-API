import airsim
import time

print("🧪 DEBUG: Pure waypoint test (no vision)")

client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

client.takeoffAsync().join()
time.sleep(2)

search_points = [
    (4, 4, 5), (4, 0, 5), (4, -4, 5),
    (0, 4, 5), (0, 0, 5), (0, -4, 5),
    (-4, 4, 5), (-4, 0, 5), (-4, -4, 5)
]
print("Starting waypoint test...")

for i, (x, y, z) in enumerate(search_points):
    print(f"📍 WP {i+1}/9: ({x},{y},{z})")
    
    # NON-ASYNC version - more reliable
    client.moveToPositionAsync(x, y, z, 2).join()  # NO .join() - fire and forget
    time.sleep(4)  # Let it move
    
    # Check position
    state = client.getMultirotorState()
    print(f"   Pos: X={state.kinematics_estimated.position.x_val:.1f}, "
          f"Y={state.kinematics_estimated.position.y_val:.1f}, "
          f"Z={state.kinematics_estimated.position.z_val:.1f}")

print("🛬 Returning...")
client.moveToPositionAsync(0, 0, 0, 3).join()
time.sleep(5)
client.landAsync().join()
client.armDisarm(False)
client.enableApiControl(False)

print("✅ Test complete!")