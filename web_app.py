"""TypeSense-AI: one-file Flask typing dynamics app.

Run:
    python web_app.py

Open:
    http://127.0.0.1:5000

The browser records keyboard timing metadata only. The typed text remains in the
textarea and is never sent to Flask or saved on disk.
"""

from __future__ import annotations

import csv
import logging
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance
from typing import Any

import joblib
import pandas as pd
from xgboost import XGBClassifier
from flask import Flask, jsonify, render_template_string, request


app = Flask(__name__)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("typesense-ai")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "typesense_xgb_model.json"
SECRET_MODEL_PATH = Path("/etc/secrets/typesense_xgb_model.json")
ENCODER_PATH = BASE_DIR / "models" / "label_encoder.pkl"
LATEST_FEATURES_PATH = BASE_DIR / "latest_features.csv"
DEFAULT_PORT = 5000

FEATURE_COLUMNS = [
    "WPM",
    "avg_hold",
    "avg_flight",
    "backspace_rate",
    "pause_rate",
    "hold_var",
    "flight_var",
    "wpm_var",
    "burst_speed",
    "pause_density",
    "error_density",
]

MIN_KEYSTROKES = 5
PAUSE_THRESHOLD_MS = 1000
BURST_GAP_MS = 500

MODEL = None
LABEL_ENCODER = None
MODEL_ERROR = None


HTML_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TypeSense-AI</title>
  <style>
    :root {
      --primary: #14B8A6;
      --secondary: #1E3A8A;
      --accent: #22C55E;
      --ink: #0F172A;
      --muted: #64748B;
      --surface: #FFFFFF;
      --soft: #F4F7FB;
      --line: #DCE6F2;
      --red: #EF4444;
      --yellow: #FACC15;
      --shadow: 0 18px 42px rgba(15, 23, 42, 0.12);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background:
        linear-gradient(135deg, rgba(20, 184, 166, 0.16), rgba(20, 184, 166, 0) 34%),
        linear-gradient(315deg, rgba(30, 58, 138, 0.12), rgba(30, 58, 138, 0) 36%),
        var(--soft);
    }

    .page {
      width: min(1120px, calc(100% - 32px));
      margin: 0 auto;
      padding: 30px 0;
    }

    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 26px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }

    .mark {
      width: 44px;
      height: 44px;
      display: grid;
      place-items: center;
      flex: 0 0 auto;
      color: white;
      font-weight: 900;
      border-radius: 8px;
      background: var(--primary);
      box-shadow: 0 12px 24px rgba(20, 184, 166, 0.28);
    }

    h1 {
      margin: 0;
      color: var(--secondary);
      font-size: clamp(1.75rem, 5vw, 3.6rem);
      line-height: 1;
      letter-spacing: 0;
    }

    .privacy-pill {
      padding: 10px 14px;
      color: var(--secondary);
      font-weight: 700;
      white-space: nowrap;
      border: 1px solid rgba(30, 58, 138, 0.18);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.75);
    }

    .intro {
      display: grid;
      grid-template-columns: 1.15fr 0.85fr;
      gap: 22px;
      margin-bottom: 22px;
    }

    .intro p,
    .muted {
      margin: 0;
      color: var(--muted);
      line-height: 1.65;
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1.12fr) minmax(330px, 0.88fr);
      gap: 22px;
      align-items: start;
    }

    .panel {
      background: rgba(255, 255, 255, 0.93);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }

    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 18px 20px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.72);
    }

    h2 {
      margin: 0;
      color: var(--secondary);
      font-size: 1rem;
      letter-spacing: 0;
    }

    .count {
      color: var(--muted);
      font-size: 0.92rem;
      white-space: nowrap;
    }

    textarea {
      display: block;
      width: 100%;
      min-height: 330px;
      resize: vertical;
      padding: 20px;
      border: 0;
      outline: 0;
      color: var(--ink);
      background: white;
      font: 1rem/1.7 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    textarea:focus {
      box-shadow: inset 0 0 0 2px rgba(20, 184, 166, 0.35);
    }

    .actions {
      display: flex;
      gap: 12px;
      padding: 16px 20px 20px;
      border-top: 1px solid var(--line);
      background: #FBFDFF;
    }

    button {
      min-height: 44px;
      padding: 0 18px;
      border: 0;
      border-radius: 8px;
      font-weight: 800;
      cursor: pointer;
      transition: transform 140ms ease, box-shadow 140ms ease, opacity 140ms ease;
    }

    button:hover { transform: translateY(-1px); }
    button:disabled { cursor: not-allowed; opacity: 0.64; transform: none; }

    .primary {
      color: white;
      background: var(--primary);
      box-shadow: 0 10px 22px rgba(20, 184, 166, 0.3);
    }

    .secondary {
      color: var(--secondary);
      background: #EAF2FF;
    }

    .result {
      padding: 20px;
    }

    .state-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      min-height: 42px;
      padding: 0 16px;
      border-radius: 8px;
      font-weight: 900;
      text-transform: uppercase;
      letter-spacing: 0;
    }

    .low {
      color: #064E3B;
      background: rgba(34, 197, 94, 0.2);
      border: 1px solid rgba(34, 197, 94, 0.5);
    }

    .medium {
      color: #713F12;
      background: rgba(250, 204, 21, 0.3);
      border: 1px solid rgba(250, 204, 21, 0.75);
    }

    .high {
      color: #7F1D1D;
      background: rgba(239, 68, 68, 0.18);
      border: 1px solid rgba(239, 68, 68, 0.45);
    }

    .confidence {
      color: var(--muted);
      font-size: 0.92rem;
      white-space: nowrap;
    }

    .explanation {
      margin: 0 0 18px;
      color: var(--ink);
      line-height: 1.6;
    }

    .message,
    .error {
      line-height: 1.6;
      border-radius: 8px;
      padding: 14px 15px;
    }

    .message {
      color: var(--muted);
      background: #F8FBFF;
      border: 1px solid var(--line);
    }

    .error {
      color: #991B1B;
      background: #FEF2F2;
      border: 1px solid #FECACA;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 8px;
      font-size: 0.92rem;
    }

    th,
    td {
      padding: 11px 12px;
      border-bottom: 1px solid var(--line);
      text-align: left;
    }

    tr:last-child td { border-bottom: 0; }

    th {
      color: var(--secondary);
      background: #F8FBFF;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0;
    }

    td:last-child {
      text-align: right;
      font-variant-numeric: tabular-nums;
    }

    .about {
      margin-top: 22px;
      padding: 18px 20px;
      border-left: 5px solid var(--accent);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.78);
    }

    @media (max-width: 860px) {
      .page { width: min(100% - 20px, 1120px); padding: 18px 0; }
      .topbar { align-items: flex-start; flex-direction: column; }
      .privacy-pill { white-space: normal; }
      .intro,
      .layout { grid-template-columns: 1fr; }
      .actions { flex-direction: column; }
      button { width: 100%; }
      textarea { min-height: 280px; }
    }
  </style>
</head>
<body>
  <main class="page">
    <div class="topbar">
      <div class="brand">
        <div class="mark">T</div>
        <h1>TypeSense-AI</h1>
      </div>
      <div class="privacy-pill">Timing only. No typed text is saved.</div>
    </div>

    <section class="intro" aria-label="Project explanation">
      <p>TypeSense-AI estimates cognitive load from typing dynamics such as speed, key hold time, pauses, corrections, and rhythm variability.</p>
      <p class="muted">Type naturally for a few sentences, then click Analyze Typing. The browser sends keyboard timing events to Flask, not the text itself.</p>
    </section>

    <section class="layout">
      <div class="panel">
        <div class="panel-head">
          <h2>Typing Area</h2>
          <span class="count" id="eventCount">0 events</span>
        </div>
        <textarea id="typingBox" autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false" placeholder="Type here. Try at least a full sentence for a better reading."></textarea>
        <div class="actions">
          <button class="primary" id="analyzeButton" type="button">Analyze Typing</button>
          <button class="secondary" id="resetButton" type="button">Reset</button>
        </div>
      </div>

      <aside class="panel" aria-live="polite">
        <div class="panel-head">
          <h2>Prediction</h2>
        </div>
        <div class="result" id="result">
          <div class="message">Your low, medium, or high cognitive state estimate will appear here.</div>
        </div>
      </aside>
    </section>

    <section class="about">
      <p class="muted">Feature columns are WPM, avg_hold, avg_flight, backspace_rate, pause_rate, hold_var, flight_var, wpm_var, burst_speed, pause_density, and error_density. Any local feature logging writes only these derived values.</p>
    </section>
  </main>

  <script>
    const typingBox = document.getElementById("typingBox");
    const analyzeButton = document.getElementById("analyzeButton");
    const resetButton = document.getElementById("resetButton");
    const eventCount = document.getElementById("eventCount");
    const result = document.getElementById("result");
    let events = [];

    function timingKey(key) {
      if (key === " ") return "Space";
      if (key.length === 1) return "Character";
      if (["Backspace", "Delete", "Enter", "Tab"].includes(key)) return key;
      return "Control";
    }

    function captureKeyboardEvent(event, type) {
      if (event.repeat) return;
      events.push({
        type: type,
        key: timingKey(event.key),
        time: performance.now()
      });
      eventCount.textContent = `${events.length} events`;
    }

    typingBox.addEventListener("keydown", (event) => captureKeyboardEvent(event, "keydown"));
    typingBox.addEventListener("keyup", (event) => captureKeyboardEvent(event, "keyup"));

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function renderError(message) {
      result.innerHTML = `<div class="error">${escapeHtml(message)}</div>`;
    }

    function renderPrediction(data) {
      const rows = data.feature_columns
        .map((name) => `<tr><td>${name}</td><td>${data.features[name]}</td></tr>`)
        .join("");
      const confidence = data.confidence === null ? "" : `<span class="confidence">${Math.round(data.confidence * 100)}% confidence</span>`;
      result.innerHTML = `
        <div class="state-row">
          <span class="badge ${data.prediction}">${data.prediction}</span>
          ${confidence}
        </div>
        <p class="explanation">${escapeHtml(data.explanation)}</p>
        <table aria-label="Extracted feature table">
          <thead><tr><th>Feature</th><th>Value</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    analyzeButton.addEventListener("click", async () => {
      analyzeButton.disabled = true;
      result.innerHTML = `<div class="message">Analyzing timing patterns...</div>`;

      try {
        const response = await fetch("/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ events: events })
        });

        const data = await response.json();
        if (!response.ok) {
          renderError(data.error || "Typing analysis failed.");
          return;
        }
        renderPrediction(data);
      } catch (error) {
        renderError("Could not contact Flask. Make sure python web_app.py is still running.");
      } finally {
        analyzeButton.disabled = false;
      }
    });

    resetButton.addEventListener("click", () => {
      events = [];
      typingBox.value = "";
      eventCount.textContent = "0 events";
      result.innerHTML = `<div class="message">Your low, medium, or high cognitive state estimate will appear here.</div>`;
      typingBox.focus();
    });
  </script>
</body>
</html>
"""


def is_typing_key(key: str) -> bool:
    """Return True for keys that represent typing or correction actions."""
    return key in {"Character", "Space", "Enter", "Tab", "Backspace", "Delete"}


def is_character_key(key: str) -> bool:
    """Return True for keys that contribute to typing speed."""
    return key in {"Character", "Space", "Enter", "Tab"}


def safe_float(value: Any) -> float | None:
    try:
      number = float(value)
    except (TypeError, ValueError):
      return None
    return number if number >= 0 else None


def round_features(features: dict[str, float]) -> dict[str, float]:
    return {name: round(float(features[name]), 4) for name in FEATURE_COLUMNS}


def value_variance(values: list[float]) -> float:
    return variance(values) if len(values) > 1 else 0.0


def calculate_wpm(char_count: int, start_time: float, end_time: float) -> float:
    elapsed_minutes = max((end_time - start_time) / 60000, 1 / 60000)
    return (char_count / 5) / elapsed_minutes


def calculate_wpm_variance(key_times: list[float]) -> float:
    """Estimate rhythm stability with WPM variance across 10-second windows."""
    if len(key_times) < 3:
        return 0.0

    first = key_times[0]
    buckets: dict[int, int] = defaultdict(int)
    for timestamp in key_times:
        bucket = int((timestamp - first) // 10000)
        buckets[bucket] += 1

    window_wpms = [(count / 5) * 6 for count in buckets.values()]
    return value_variance(window_wpms)


def extract_features(events: Any) -> dict[str, float]:
    """Convert browser key timings into the exact model feature columns."""
    if not isinstance(events, list):
        raise ValueError("Invalid input. Keyboard events must be sent as a list.")

    cleaned_events = []
    for event in events:
        if not isinstance(event, dict):
            continue

        event_type = event.get("type")
        key = str(event.get("key", ""))
        timestamp = safe_float(event.get("time"))
        if event_type not in {"keydown", "keyup"} or timestamp is None or not key:
            continue

        cleaned_events.append({"type": event_type, "key": key, "time": timestamp})

    cleaned_events.sort(key=lambda item: item["time"])

    keydowns = [
        event for event in cleaned_events
        if event["type"] == "keydown" and is_typing_key(event["key"])
    ]
    character_keydowns = [
        event for event in keydowns
        if is_character_key(event["key"])
    ]

    if len(keydowns) < MIN_KEYSTROKES:
        raise ValueError("Please type at least 5 keystrokes before analyzing.")

    if len(character_keydowns) < 2:
        raise ValueError("Please type a few letters or spaces before analyzing.")

    down_times_by_key: dict[str, list[float]] = defaultdict(list)
    hold_times = []
    for event in cleaned_events:
        key = event["key"]
        if event["type"] == "keydown":
            down_times_by_key[key].append(event["time"])
            continue

        if down_times_by_key[key]:
            hold_time = event["time"] - down_times_by_key[key].pop(0)
            if 0 <= hold_time <= 5000:
                hold_times.append(hold_time)

    key_times = [event["time"] for event in character_keydowns]
    flight_times = [
        key_times[index] - key_times[index - 1]
        for index in range(1, len(key_times))
        if 0 <= key_times[index] - key_times[index - 1] <= 10000
    ]

    start_time = keydowns[0]["time"]
    end_time = keydowns[-1]["time"]
    elapsed_minutes = max((end_time - start_time) / 60000, 1 / 60000)

    backspace_count = sum(1 for event in keydowns if event["key"] == "Backspace")
    pause_count = sum(1 for gap in flight_times if gap >= PAUSE_THRESHOLD_MS)
    burst_gaps = [gap for gap in flight_times if 0 < gap <= BURST_GAP_MS]

    if burst_gaps:
        burst_minutes = max(sum(burst_gaps) / 60000, 1 / 60000)
        burst_speed = (len(burst_gaps) / 5) / burst_minutes
    else:
        burst_speed = 0.0

    features = {
        "WPM": calculate_wpm(len(character_keydowns), key_times[0], key_times[-1]),
        "avg_hold": mean(hold_times) if hold_times else 0.0,
        "avg_flight": mean(flight_times) if flight_times else 0.0,
        "backspace_rate": backspace_count / max(len(keydowns), 1),
        "pause_rate": pause_count / max(len(flight_times), 1),
        "hold_var": value_variance(hold_times),
        "flight_var": value_variance(flight_times),
        "wpm_var": calculate_wpm_variance(key_times),
        "burst_speed": burst_speed,
        "pause_density": pause_count / elapsed_minutes,
        "error_density": backspace_count / elapsed_minutes,
    }
    return round_features(features)

def load_model_artifacts() -> tuple[Any, Any]:
    """Load the trained XGBoost JSON model and label encoder once."""
    global MODEL, LABEL_ENCODER, MODEL_ERROR

    if MODEL is not None and LABEL_ENCODER is not None:
        return MODEL, LABEL_ENCODER

    if MODEL_ERROR is not None:
        raise RuntimeError(MODEL_ERROR)

    # Use a local model for development, or Render's private Secret File.
    model_source = MODEL_PATH if MODEL_PATH.exists() else SECRET_MODEL_PATH
    missing = [
        str(path)
        for path in (model_source, ENCODER_PATH)
        if not path.exists()
    ]
    if missing:
        MODEL_ERROR = (
            "Missing model artifact(s): "
            + ", ".join(missing)
            + ". Check the private XGBoost JSON model and models/label_encoder.pkl."
        )
        raise RuntimeError(MODEL_ERROR)

    try:
        MODEL = XGBClassifier()
        MODEL.load_model(str(model_source))
        LABEL_ENCODER = joblib.load(ENCODER_PATH)
    except Exception as exc:
        MODEL_ERROR = f"Could not load model artifacts: {exc}"
        raise RuntimeError(MODEL_ERROR) from exc

    return MODEL, LABEL_ENCODER


def build_model_artifact_error(missing: list[str]) -> str:
    """Create a clear message for local runs and deployment logs."""
    return (
        "Missing model artifact(s): "
        + ", ".join(missing)
        + ". Expected files are models/typesense_xgb_model.json and "
        + "models/label_encoder.pkl. Run `python models/train_model.py` before "
        + "starting the app, then include the generated files in your deployment."
    )


def validate_model_artifacts_at_startup() -> None:
    """Log model artifact availability without preventing the UI from loading."""
    model_source = MODEL_PATH if MODEL_PATH.exists() else SECRET_MODEL_PATH
    missing = [
        str(path)
        for path in (model_source, ENCODER_PATH)
        if not path.exists()
    ]

    if missing:
        logger.error("Missing model artifact(s): %s", ", ".join(missing))
        return

    logger.info("Model artifacts found and ready.")


def get_port() -> int:
    """Use Render's PORT environment variable, falling back to local port 5000."""
    raw_port = os.environ.get("PORT", str(DEFAULT_PORT))
    try:
        return int(raw_port)
    except ValueError as exc:
        raise RuntimeError(f"Invalid PORT value {raw_port!r}. PORT must be an integer.") from exc


def decode_prediction(raw_prediction: Any, label_encoder: Any) -> str:
    """Handle models that return either encoded labels or text labels."""
    if isinstance(raw_prediction, str):
        label = raw_prediction.lower()
    else:
        try:
            label = str(label_encoder.inverse_transform([raw_prediction])[0]).lower()
        except Exception:
            label = str(raw_prediction).lower()

    if label not in {"low", "medium", "high"}:
        raise RuntimeError(f"Model returned an unknown label: {label}")
    return label


def predict_state(features: dict[str, float]) -> dict[str, Any]:
    model, label_encoder = load_model_artifacts()
    frame = pd.DataFrame([[features[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

    raw_prediction = model.predict(frame)[0]
    prediction = decode_prediction(raw_prediction, label_encoder)

    probabilities = {}
    confidence = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(frame)[0]
            class_labels = [
                decode_prediction(class_id, label_encoder)
                for class_id in getattr(model, "classes_", range(len(proba)))
            ]
            probabilities = {
                label: round(float(probability), 4)
                for label, probability in zip(class_labels, proba)
            }
            confidence = probabilities.get(prediction)
        except Exception:
            logger.info("Model supports predict_proba, but probabilities could not be decoded.")

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def prediction_explanation(label: str) -> str:
    explanations = {
        "low": "Low suggests your typing rhythm is steady, with fewer pauses or corrections and a smoother overall pace.",
        "medium": "Medium suggests some signs of effort, such as moderate pauses, corrections, or rhythm changes while typing.",
        "high": "High suggests stronger fatigue or cognitive load signals, often reflected by slower bursts, more pauses, or more corrections.",
    }
    return explanations[label]


def save_latest_features(features: dict[str, float]) -> None:
    """Save only timing-derived features, never typed content."""
    with LATEST_FEATURES_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerow({column: features[column] for column in FEATURE_COLUMNS})


@app.route("/")
def home() -> str:
    return render_template_string(HTML_PAGE)


@app.post("/analyze")
def analyze():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid request. Please send JSON with an events list."}), 400

    try:
        features = extract_features(payload.get("events"))
        prediction = predict_state(features)
        save_latest_features(features)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        logger.error(str(exc))
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Unexpected analysis error")
        return jsonify({"error": "Unexpected server error while analyzing typing timing."}), 500

    return jsonify({
        "prediction": prediction["prediction"],
        "confidence": prediction["confidence"],
        "probabilities": prediction["probabilities"],
        "explanation": prediction_explanation(prediction["prediction"]),
        "features": features,
        "feature_columns": FEATURE_COLUMNS,
    })


validate_model_artifacts_at_startup()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=get_port(), debug=False, use_reloader=False)
