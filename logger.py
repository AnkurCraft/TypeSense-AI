from pynput import keyboard
import time
import csv
from datetime import datetime

file_name = "data/typing_data.csv"

key_press_times = {}
last_release_time = None

with open(file_name, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow([
        "timestamp",
        "key",
        "hold_time",
        "flight_time",
        "backspace",
        "pause"
    ])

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

        # Human-readable timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

        release_time = time.time()

        # Hold time
        hold_time = None
        if k in key_press_times:
            hold_time = release_time - key_press_times[k]

        # Flight time
        flight_time = None
        if last_release_time:
            flight_time = release_time - last_release_time

        # Backspace detection
        backspace = 1 if k == 'Key.backspace' else 0

        # Pause detection (> 0.5 sec gap)
        pause = 1 if flight_time and flight_time > 0.5 else 0

        # Safe print
        print(f"{k} | Hold: {hold_time} | Flight: {flight_time} | Pause: {pause}")

        # Save data
        writer.writerow([
            timestamp,
            k,
            hold_time,
            flight_time,
            backspace,
            pause
        ])

        last_release_time = release_time

        # Stop on ESC
        if key == keyboard.Key.esc:
            return False

    with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
        listener.join()