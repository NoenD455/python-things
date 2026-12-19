import os
import time
import json
import mss
from PIL import Image
from pynput import keyboard, mouse

# --- CONFIG ---
RES = 256          # Final output size for your neural network
CAPTURE_RES = 512  # The size of the square we grab from the screen (Higher = Wider FOV)
OUTPUT_DIR = "nn_dataset"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGE_DIR, exist_ok=True)

# --- STATE ---
is_recording = False
frame_count = 0
dataset = []

# Input tracking
pressed_keys = set()
mouse_dx = 0
mouse_dy = 0
last_mouse_x = 0
last_mouse_y = 0

# --- INPUT LISTENERS ---
def on_press(key):
    try:
        pressed_keys.add(key.char)
    except AttributeError:
        pressed_keys.add(str(key).replace("Key.", ""))

def on_release(key):
    try:
        pressed_keys.discard(key.char)
    except AttributeError:
        pressed_keys.discard(str(key).replace("Key.", ""))
    
    # Press F7 to toggle recording
    if key == keyboard.Key.f7:
        global is_recording, frame_count, dataset
        is_recording = not is_recording
        if is_recording:
            print("[Python Logger] Started recording...")
        else:
            print(f"[Python Logger] Stopped. Saving {len(dataset)} frames...")
            save_json()
            dataset = []
            frame_count = 0

def on_move(x, y):
    global mouse_dx, mouse_dy, last_mouse_x, last_mouse_y
    if last_mouse_x != 0 or last_mouse_y != 0:
        mouse_dx += x - last_mouse_x
        mouse_dy += y - last_mouse_y
    last_mouse_x = x
    last_mouse_y = y

# Start listeners in background
keyboard.Listener(on_press=on_press, on_release=on_release).start()
mouse.Listener(on_move=on_move).start()

def save_json():
    with open(os.path.join(OUTPUT_DIR, "data.json"), "w") as f:
        json.dump(dataset, f, indent=2)

# --- MAIN LOOP ---
print("[Python Logger] Press F7 in-game to start/stop recording.")
print("[Python Logger] Make sure the game is visible and not minimized.")

# Calculate center of primary monitor
with mss.MSS() as sct:
    mon = sct.monitors[1] # Primary monitor
    screen_w = mon["width"]
    screen_h = mon["height"]

# Ensure CAPTURE_RES doesn't exceed screen dimensions
actual_capture_res = min(CAPTURE_RES, screen_w, screen_h)

capture_x = (screen_w - actual_capture_res) // 2
capture_y = (screen_h - actual_capture_res) // 2
monitor_area = {"top": capture_y, "left": capture_x, "width": actual_capture_res, "height": actual_capture_res}

try:
    with mss.MSS() as sct:
        while True:
            if is_recording:
                # 1. Capture larger screen area
                sct_img = sct.grab(monitor_area)
                
                # Convert to PIL Image
                img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
                
                # 2. Resize down to RES (256x256) for the neural network
                img = img.resize((RES, RES), Image.LANCZOS)
                
                # 3. Save Image
                frame_name = f"frame_{frame_count:06d}.png"
                img.save(os.path.join(IMAGE_DIR, frame_name))
                
                # 4. Record Data
                frame_data = {
                    "image": frame_name,
                    "mouse_dx": mouse_dx,
                    "mouse_dy": mouse_dy,
                    "keys": list(pressed_keys)
                }
                dataset.append(frame_data)
                
                # 5. Reset deltas for next frame
                mouse_dx = 0
                mouse_dy = 0
                frame_count += 1
                
                # Cap at roughly 30 FPS
                time.sleep(0.033) 
            else:
                time.sleep(0.1)

except KeyboardInterrupt:
    print("\nExiting...")
