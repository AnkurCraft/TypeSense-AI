import pandas as pd
import numpy as np

df = pd.read_csv("data/typing_data.csv")

df = df.dropna(subset=["timestamp", "hold_time"])

df["hold_time"] = pd.to_numeric(df["hold_time"], errors="coerce")
df["flight_time"] = pd.to_numeric(df["flight_time"], errors="coerce")
df["backspace"] = pd.to_numeric(df["backspace"], errors="coerce")
df["pause"] = pd.to_numeric(df["pause"], errors="coerce")

df = df.dropna(subset=["hold_time"])
df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S.%f")

start_time = df["timestamp"].iloc[0]
end_time = df["timestamp"].iloc[-1]
total_time = (end_time - start_time).total_seconds()

if total_time <= 0:
    total_time = 1

wpm = (len(df) / 5) / (total_time / 60)

avg_hold = df["hold_time"].mean()
avg_flight = df["flight_time"].mean()

backspace_rate = df["backspace"].sum() / len(df)
pause_rate = df["pause"].sum() / len(df)

hold_var = df["hold_time"].var()
flight_var = df["flight_time"].var()

wpm_var = df["flight_time"].std()

valid_flight = df["flight_time"].dropna()

if len(valid_flight) > 0 and valid_flight.quantile(0.1) > 0:
    burst_speed = 1 / valid_flight.quantile(0.1)
else:
    burst_speed = 0

pause_density = df["pause"].sum() / total_time
error_density = df["backspace"].sum() / total_time

print("\n--- Extracted Features ---")
print(f"WPM: {round(wpm, 4)}")
print(f"Avg Hold Time: {round(avg_hold, 4)}")
print(f"Avg Flight Time: {round(avg_flight, 4)}")
print(f"Backspace Rate: {round(backspace_rate, 4)}")
print(f"Pause Rate: {round(pause_rate, 4)}")
print(f"Hold Variance: {round(hold_var, 6)}")
print(f"Flight Variance: {round(flight_var, 6)}")
print(f"WPM Variability: {round(wpm_var, 6)}")
print(f"Burst Speed: {round(burst_speed, 6)}")
print(f"Pause Density: {round(pause_density, 6)}")
print(f"Error Density: {round(error_density, 6)}")

print("\n--- Excel-ready row format ---")
print(
    f"{round(wpm,4)},"
    f"{round(avg_hold,4)},"
    f"{round(avg_flight,4)},"
    f"{round(backspace_rate,4)},"
    f"{round(pause_rate,4)},"
    f"{round(hold_var,6)},"
    f"{round(flight_var,6)},"
    f"{round(wpm_var,6)},"
    f"{round(burst_speed,6)},"
    f"{round(pause_density,6)},"
    f"{round(error_density,6)},"
    f"label_here"
)