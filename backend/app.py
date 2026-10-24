
from ultralytics import YOLO
import io
import os
import sqlite3
from datetime import datetime

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# 1. FLASK CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "BlackPepper_MobileNetV2_Best.keras"
)
LEAF_DETECTOR_PATH = os.path.join(
    BASE_DIR, "model", "yolo11x_leaf.pt"
)
HISTORY_DB = os.path.join(BASE_DIR, "prediction_history.db")

MAX_UPLOAD_SIZE = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LEAF_DETECTION_THRESHOLD = 0.25

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
    static_url_path="/static",
)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


# ============================================================
# 2. LOAD EXISTING MOBILENETV2 CLASSIFIER
# ============================================================

print("Loading PiperGuard MobileNetV2 classifier...")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Classifier model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

print("MobileNetV2 classifier loaded successfully!")
print("Classifier output shape:", model.output_shape)


# ============================================================
# 3. LOAD YOLO LEAF DETECTOR
# ============================================================

print("Loading PiperGuard leaf detector...")

if not os.path.isfile(LEAF_DETECTOR_PATH):
    raise FileNotFoundError(
        f"Leaf detector not found: {LEAF_DETECTOR_PATH}"
    )

leaf_detector = YOLO(LEAF_DETECTOR_PATH)
detector_names = leaf_detector.names

print("Detector classes:", detector_names)

if isinstance(detector_names, dict):
    leaf_class_ids = [
        int(class_id)
        for class_id, class_name in detector_names.items()
        if str(class_name).strip().lower() == "leaf"
    ]
else:
    leaf_class_ids = [
        index
        for index, class_name in enumerate(detector_names)
        if str(class_name).strip().lower() == "leaf"
    ]

if not leaf_class_ids:
    raise ValueError(
        "No class named 'leaf' exists in the YOLO detector. "
        f"Available classes: {detector_names}"
    )

LEAF_CLASS_ID = leaf_class_ids[0]
print("Leaf detector loaded successfully!")


# ============================================================
# 4. CLASS NAMES — KEEP ORIGINAL TRAINING ORDER
# ============================================================

CLASS_NAMES = [
    "HEALTHY_LEAVES",
    "IRON_DEFICIENCY",
    "MAGNESIUM_DEFICIENCY",
    "NITROGEN_DEFICIENCY",
    "POTASSIUM_DEFICIENCY",
]

DISPLAY_NAMES = {
    "HEALTHY_LEAVES": "Healthy Leaf",
    "IRON_DEFICIENCY": "Iron Deficiency",
    "MAGNESIUM_DEFICIENCY": "Magnesium Deficiency",
    "NITROGEN_DEFICIENCY": "Nitrogen Deficiency",
    "POTASSIUM_DEFICIENCY": "Potassium Deficiency",
}


# ============================================================
# 5. FERTILIZER RECOMMENDATIONS
# ============================================================

FERTILIZER_RECOMMENDATIONS = {
    "HEALTHY_LEAVES": {
        "title": "Healthy Leaf Care",
        "fertilizer": (
            "No deficiency-specific fertilizer is recommended "
            "based on this prediction."
        ),
        "organic_option": (
            "Suitable, well-decomposed farmyard manure or compost "
            "can support normal cultivation."
        ),
        "advice": (
            "Maintain balanced nutrition and avoid unnecessary "
            "fertilizer application."
        ),
    },
    "NITROGEN_DEFICIENCY": {
        "title": "Nitrogen Deficiency Management",
        "fertilizer": (
            "A nitrogen fertilizer such as urea may be considered "
            "after confirming the deficiency."
        ),
        "organic_option": (
            "Well-decomposed farmyard manure or compost can "
            "support soil fertility."
        ),
        "advice": (
            "Determine the appropriate quantity using soil-test "
            "results and local black pepper cultivation guidance."
        ),
    },
    "POTASSIUM_DEFICIENCY": {
        "title": "Potassium Deficiency Management",
        "fertilizer": (
            "Muriate of potash (MOP) may be considered if "
            "potassium deficiency is confirmed."
        ),
        "organic_option": (
            "Well-decomposed compost supports soil health but may "
            "not supply enough potassium to correct a deficiency."
        ),
        "advice": (
            "Confirm the deficiency and follow locally "
            "recommended application rates."
        ),
    },
    "MAGNESIUM_DEFICIENCY": {
        "title": "Magnesium Deficiency Management",
        "fertilizer": (
            "Magnesium sulphate may be considered after "
            "confirming magnesium deficiency."
        ),
        "organic_option": (
            "Well-decomposed compost supports general soil health "
            "but is not a guaranteed magnesium treatment."
        ),
        "advice": (
            "Check soil conditions and consult local agricultural "
            "guidance before applying magnesium products."
        ),
    },
    "IRON_DEFICIENCY": {
        "title": "Iron Deficiency Management",
        "fertilizer": (
            "An appropriate iron chelate or another locally "
            "recommended iron product may be considered after "
            "confirming the deficiency."
        ),
        "organic_option": (
            "Well-decomposed farmyard manure or compost supports "
            "soil health but may not directly correct iron deficiency."
        ),
        "advice": (
            "Check soil pH and confirm the diagnosis before "
            "applying iron products."
        ),
    },
}


# ============================================================
# 6. DATABASE INITIALIZATION
# PRESERVES EXISTING RECORDS
# ============================================================

def initialize_history_db():
    with sqlite3.connect(HISTORY_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                predicted_class TEXT NOT NULL,
                detected_class TEXT NOT NULL,
                confidence REAL,
                image_filename TEXT,
                created_at TEXT NOT NULL
            )
        """)


initialize_history_db()


# ============================================================
# 7. DETECT AND CROP THE LARGEST LEAF
# ============================================================

def detect_and_crop_leaf(image):
    """
    Detect leaves using YOLO and crop the largest detected leaf.

    Returns:
        cropped_leaf, confidence, bounding_box

    Returns None, None, None if no leaf is detected.
    """

    image = image.convert("RGB")
    image_array = np.asarray(image)

    results = leaf_detector.predict(
        source=image_array,
        conf=LEAF_DETECTION_THRESHOLD,
        verbose=False,
    )

    if not results:
        return None, None, None

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return None, None, None

    width, height = image.size
    candidates = []

    for box in boxes:
        class_id = int(box.cls[0].item())

        if class_id != LEAF_CLASS_ID:
            continue

        coordinates = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = coordinates.astype(int)

        # Convert coordinates to regular Python integers.
        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(0, min(int(x2), width))
        y2 = max(0, min(int(y2), height))

        if x2 <= x1 or y2 <= y1:
            continue

        confidence = float(box.conf[0].item())
        area = (x2 - x1) * (y2 - y1)

        candidates.append(
            (area, confidence, x1, y1, x2, y2)
        )

    if not candidates:
        return None, None, None

    # Select the largest detected leaf.
    _, confidence, x1, y1, x2, y2 = max(
        candidates,
        key=lambda item: item[0],
    )

    # Add padding to avoid cutting off leaf edges.
    pad_x = int((x2 - x1) * 0.08)
    pad_y = int((y2 - y1) * 0.08)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    cropped_leaf = image.crop((x1, y1, x2, y2))

    # IMPORTANT: this dictionary and return statement are
    # indented inside detect_and_crop_leaf().
    bounding_box = {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
    }

    return cropped_leaf, float(confidence), bounding_box


# ============================================================
# 8. PAGE ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analysis")
def analysis_page():
    return render_template("analysis.html")


@app.route("/guide")
def guide_page():
    return render_template("guide.html")


@app.route("/history")
def history_page():
    return render_template("history.html")


@app.route("/about")
def about_page():
    return render_template("about.html")


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "message": "PiperGuard backend is running.",
        "model_loaded": model is not None,
        "leaf_detector_loaded": leaf_detector is not None,
        "classes": len(CLASS_NAMES),
    })


# ============================================================
# 10. IMAGE PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # A. Validate the upload.
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image received. Please select an image.",
            }), 400

        uploaded_file = request.files["image"]

        if not uploaded_file.filename:
            return jsonify({
                "success": False,
                "error": "Please select an image.",
            }), 400

        safe_filename = secure_filename(uploaded_file.filename)

        if not safe_filename:
            safe_filename = "uploaded_image"

        extension = os.path.splitext(safe_filename)[1].lower()

        if extension not in ALLOWED_EXTENSIONS:
            return jsonify({
                "success": False,
                "error": (
                    "Unsupported image format. Use JPG, JPEG, PNG, "
                    "WEBP, or BMP."
                ),
            }), 400

        file_bytes = uploaded_file.read()

        if not file_bytes:
            return jsonify({
                "success": False,
                "error": "The uploaded file is empty.",
            }), 400

        # B. Decode the image.
        try:
            with Image.open(io.BytesIO(file_bytes)) as source_image:
                source_image.load()
                image = source_image.convert("RGB")

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ):
            return jsonify({
                "success": False,
                "error": "The uploaded file is not a valid image.",
            }), 400

        original_width, original_height = image.size

        # C. Detect the leaf before classification.
        leaf_image, leaf_confidence, leaf_box = (
            detect_and_crop_leaf(image)
        )

        if leaf_image is None:
            return jsonify({
                "success": False,
                "code": "LEAF_NOT_DETECTED",
                "leaf_detected": False,
                "error": (
                    "No leaf was detected in this image. Please upload "
                    "a clear photo containing a visible black pepper leaf."
                ),
            }), 422

        # D. Preprocess the detected leaf for MobileNetV2.
        resampling = getattr(Image, "Resampling", Image).LANCZOS

        leaf_image = leaf_image.resize(
            (224, 224),
            resampling,
        )

        image_array = np.asarray(
            leaf_image,
            dtype=np.float32,
        )
        image_array = np.expand_dims(image_array, axis=0)

        # Preserve the original classifier preprocessing.
        image_array = preprocess_input(image_array)

        # E. Run the existing classifier.
        predictions = model.predict(
            image_array,
            verbose=0,
        )
        predictions = np.asarray(predictions)

        if predictions.ndim != 2 or predictions.shape[0] != 1:
            raise ValueError(
                f"Unexpected model output shape: {predictions.shape}"
            )

        scores = predictions[0]

        if len(scores) != len(CLASS_NAMES):
            raise ValueError(
                f"Model outputs {len(scores)} scores, but "
                f"{len(CLASS_NAMES)} class names are configured."
            )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "The model returned invalid prediction scores."
            )

        predicted_index = int(np.argmax(scores))
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(scores[predicted_index]) * 100.0

        # F. Prepare status and recommendation.
        status = (
            "Healthy"
            if predicted_class == "HEALTHY_LEAVES"
            else "Deficiency Detected"
        )

        recommendation = FERTILIZER_RECOMMENDATIONS[predicted_class]

        created_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        # G. Save successful predictions to the existing database.
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.execute("""
                INSERT INTO prediction_history (
                    predicted_class,
                    detected_class,
                    confidence,
                    image_filename,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                DISPLAY_NAMES[predicted_class],
                predicted_class,
                round(confidence, 2),
                safe_filename,
                created_at,
            ))

        # H. Return the prediction.
        return jsonify({
            "success": True,
            "prediction": DISPLAY_NAMES[predicted_class],
            "detected_class": predicted_class,
            "status": status,
            "confidence": round(confidence, 2),
            "recommendation": recommendation,
            "leaf_detected": True,
            "leaf_detection_confidence": round(
                float(leaf_confidence) * 100, 2
            ),
            "leaf_bounding_box": leaf_box,
            "original_size": f"{original_width}x{original_height}",
            "model_input": "224x224",
        }), 200

    except Exception:
        app.logger.exception("Prediction error")

        return jsonify({
            "success": False,
            "error": (
                "Unable to analyze the image. Please try again. "
                "Check the server terminal for details."
            ),
        }), 500


# ============================================================
# 11. GET PREDICTION HISTORY
# ============================================================

@app.route("/api/history", methods=["GET"])
def get_prediction_history():
    try:
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT
                    id,
                    predicted_class,
                    detected_class,
                    confidence,
                    image_filename,
                    created_at
                FROM prediction_history
                ORDER BY id DESC
                LIMIT 50
            """).fetchall()

        return jsonify({
            "success": True,
            "history": [dict(row) for row in rows],
        }), 200

    except Exception:
        app.logger.exception("History retrieval error")

        return jsonify({
            "success": False,
            "error": "Unable to load prediction history.",
            "history": [],
        }), 500


# ============================================================
# 12. CLEAR PREDICTION HISTORY
# ============================================================

@app.route("/api/history/clear", methods=["POST"])
def clear_prediction_history():
    try:
        with sqlite3.connect(HISTORY_DB) as conn:
            conn.execute("DELETE FROM prediction_history")

        return jsonify({
            "success": True,
            "message": "Prediction history cleared.",
        }), 200

    except Exception:
        app.logger.exception("Clear history error")

        return jsonify({
            "success": False,
            "error": "Unable to clear prediction history.",
        }), 500


# ============================================================
# 13. ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "success": False,
        "error": "Image is too large. Please upload an image under 10 MB.",
    }), 413


@app.errorhandler(404)
def page_not_found(_error):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({
            "success": False,
            "error": "The requested endpoint was not found.",
        }), 404

    return "Page not found. Please check the URL.", 404


@app.errorhandler(500)
def internal_server_error(_error):
    return jsonify({
        "success": False,
        "error": "An internal server error occurred.",
    }), 500


# ============================================================
# 14. START SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
    )
