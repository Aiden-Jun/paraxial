import os
import uuid
import tempfile
import threading
from flask import Flask, render_template, request
from core.modules import Modules


app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
sessions = {}


def analyze_image(session_id, img_path):
    steps = [
        ("exif", "Extracting EXIF metadata\u2026"),
        ("landmark", "Analyzing landmarks\u2026"),
        ("store", "Analyzing stores & businesses\u2026"),
        ("architecture", "Analyzing architecture styles\u2026"),
        ("text", "Detecting text & language\u2026"),
        ("weather", "Analyzing weather & time\u2026"),
        ("candidates", "Generating candidate locations\u2026"),
    ]

    try:
        modules = Modules(img_path)

        exif_data = {}
        landmark_data = {}
        store_data = {}
        architecture_data = {}
        text_data = {}
        weather_data = {}

        for step_id, processing_msg in steps:
            sessions[session_id]["current"] = {"step": step_id, "message": processing_msg}
            sessions[session_id]["status"] = "processing"

            if step_id == "exif":
                result = modules.exif_extraction()
                exif_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {
                        "Date": result["date"],
                        "Time": result["time"],
                        "Latitude": result["latitude"],
                        "Longitude": result["longitude"],
                    },
                })
            elif step_id == "landmark":
                result = modules.landmark_recognition()
                landmark_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {"Landmarks": result["landmarks"]},
                })
            elif step_id == "store":
                result = modules.store_recognition()
                store_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {"Stores": result["stores"]},
                })
            elif step_id == "architecture":
                result = modules.architecture_recognition()
                architecture_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {"Types": result["types"]},
                })
            elif step_id == "text":
                result = modules.text_detection()
                text_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {
                        "Texts": result["texts"],
                        "Language": result["language"],
                        "Confidence": result["prob"],
                    },
                })
            elif step_id == "weather":
                result = modules.weather_time_recognition()
                weather_data = result
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {
                        "Weather": result["weather"],
                        "Time": result["time"],
                    },
                })
            elif step_id == "candidates":
                result = modules.generate_candidates(
                    date=exif_data.get("date", ""),
                    time=exif_data.get("time", ""),
                    latitude=exif_data.get("latitude", -1.0),
                    longitude=exif_data.get("longitude", -1.0),
                    landmarks=landmark_data.get("landmarks", []),
                    stores=store_data.get("stores", []),
                    architectures=architecture_data.get("types", []),
                    texts=text_data.get("texts", []),
                    lang=text_data.get("language"),
                    lang_confidence=text_data.get("prob"),
                    weather=weather_data.get("weather", ""),
                    time_of_day=weather_data.get("time", ""),
                )
                sessions[session_id]["completed"].append({
                    "step": step_id, "message": result["msg"],
                    "data": {"Candidates": result["candidates"]},
                })

        sessions[session_id] = {
            "completed": sessions[session_id]["completed"],
            "current": None,
            "status": "done",
        }

    except Exception as e:
        sessions[session_id] = {
            "completed": sessions.get(session_id, {}).get("completed", []),
            "current": None,
            "status": "error",
            "error": str(e),
        }

    finally:
        os.unlink(img_path)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if not file:
        return {"error": "No image provided"}, 400

    ext = os.path.splitext(file.filename or "image.jpg")[1] or ".jpg"
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    file.save(tmp.name)
    tmp.close()

    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "completed": [],
        "current": {"step": "exif", "message": "Starting\u2026"},
        "status": "processing",
    }
    threading.Thread(target=analyze_image, args=(session_id, tmp.name), daemon=True).start()

    return {"session_id": session_id}


@app.route("/status/<session_id>")
def status(session_id):
    data = sessions.get(session_id)
    if not data:
        return {"error": "Session not found"}, 404
    return data


if __name__ == "__main__":
    app.run(debug=True, port=1234)
