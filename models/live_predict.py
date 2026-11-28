from pynput import keyboard
import time
import pandas as pd
import joblib
import os
from datetime import datetime

MODEL_PATH = "models/typesense_model.pkl"
SESSION_SECONDS = 30
LOG_FILE = "live_prediction_log.csv"

key_press_times = {}
events = []
last_release_time = None

print("Live prediction started.")
print(f"Type normally for {SESSION_SECONDS} seconds...")
print("Press ESC to stop early.\n")

start_session_time = time.time()


def on_press(key):
    try:
        k = key.char
    except:
        k = str(key)

    key_press_times[k] = time.time()


def on_release(key):
    global last_release_time

    try:
        k = key.char
    except:
        k = str(key)

    release_time = time.time()

    hold_time = None
    if k in key_press_times:
        hold_time = release_time - key_press_times[k]

    flight_time = None
    if last_release_time:
        flight_time = release_time - last_release_time

    backspace = 1 if k == "Key.backspace" else 0
    pause = 1 if flight_time and flight_time > 0.5 else 0

    events.append({
        "key": k,
        "hold_time": hold_time,
        "flight_time": flight_time,
        "backspace": backspace,
        "pause": pause,
        "time": release_time
    })

    last_release_time = release_time

    if key == keyboard.Key.esc:
        return False

    if time.time() - start_session_time >= SESSION_SECONDS:
        return False


with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()

if len(events) < 2:
    print("Not enough typing data collected.")
    exit()

df = pd.DataFrame(events)
df = df.dropna(subset=["hold_time"])

total_time = df["time"].iloc[-1] - df["time"].iloc[0]

if total_time == 0:
    total_time = 1

features = pd.DataFrame([{
    "WPM": (len(df) / 5) / (total_time / 60),
    "avg_hold": df["hold_time"].mean(),
    "avg_flight": df["flight_time"].mean(),
    "backspace_rate": df["backspace"].sum() / len(df),
    "pause_rate": df["pause"].sum() / len(df),
    "hold_var": df["hold_time"].var(),
    "flight_var": df["flight_time"].var()
}])

model = joblib.load(MODEL_PATH)
prediction = model.predict(features)[0]

print("\n--- Live Typing Features ---")
print(features.round(4).to_string(index=False))

print("\n--- Live Prediction Result ---")
print(f"Cognitive State: {prediction}")

# Save prediction log
log_row = features.copy()
log_row["prediction"] = prediction
log_row["datetime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if os.path.exists(LOG_FILE):
    log_row.to_csv(LOG_FILE, mode="a", header=False, index=False)
else:
    log_row.to_csv(LOG_FILE, index=False)

print(f"\nResult saved to {LOG_FILE}")