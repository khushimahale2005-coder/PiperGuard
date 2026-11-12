
import io
import os
import sqlite3
from datetime import datetime
from threading import Lock

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename


# ============================================================
# 1. FLASK CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "BlackPepper_MobileNetV2.tflite"
)

if os.environ.get("VERCEL") == "1":
    HISTORY_DB = os.path.join("/tmp", "prediction_history.db")
else:
    HISTORY_DB = os.path.join(BASE_DIR, "prediction_history.db")

MAX_UPLOAD_SIZE = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
    static_url_path="/static"
)

CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


# ============================================================
# 2. LOAD MOBILENETV2 CLASSIFIER USING LITERT
# ============================================================

print("Loading PiperGuard MobileNetV2 LiteRT classifier...")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Classifier model not found: {MODEL_PATH}"
    )

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Protect the interpreter during simultaneous requests.
interpreter_lock = Lock()

print("MobileNetV2 LiteRT classifier loaded successfully!")
print("Input shape:", input_details[0]["shape"])
print("Output shape:", output_details[0]["shape"])


# ============================================================
# 3. CLASS NAMES
# KEEP THE SAME ORDER USED DURING MODEL TRAINING
# ============================================================

CLASS_NAMES = [
    "HEALTHY_LEAVES",
    "IRON_DEFICIENCY",
    "MAGNESIUM_DEFICIENCY",
    "NITROGEN_DEFICIENCY",
    "POTASSIUM_DEFICIENCY"
]

DISPLAY_NAMES = {
    "HEALTHY_LEAVES": "Healthy Leaf",
    "IRON_DEFICIENCY": "Iron Deficiency",
    "MAGNESIUM_DEFICIENCY": "Magnesium Deficiency",
    "NITROGEN_DEFICIENCY": "Nitrogen Deficiency",
    "POTASSIUM_DEFICIENCY": "Potassium Deficiency"
}


# ============================================================
# 4. FERTILIZER RECOMMENDATIONS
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
        )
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
        )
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
        )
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
        )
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
        )
    }
}


# ============================================================
# 5. DATABASE INITIALIZATION
# ============================================================

def initialize_history_db():
    """Create the history table without deleting existing records."""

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

    print("Prediction history database initialized.")


initialize_history_db()


# ============================================================
# 6. SMART FARMING CHATBOT KNOWLEDGE
# RULE-BASED CHATBOT - NO API KEY REQUIRED
# ============================================================

CHATBOT_KNOWLEDGE = {
    "HEALTHY_LEAVES": {
        "symptoms": (
            "Healthy black pepper leaves are generally green and "
            "well-formed. Maintain balanced nutrition and avoid "
            "unnecessary fertilizer application."
        ),
        "care": (
            "Maintain good drainage, suitable soil moisture, "
            "balanced nutrition, and regular monitoring for pests "
            "and diseases."
        )
    },

    "IRON_DEFICIENCY": {
        "symptoms": (
            "Iron deficiency may cause yellowing between the veins, "
            "especially on young leaves. Similar symptoms can have "
            "other causes, so confirm the diagnosis."
        ),
        "care": (
            "Check soil pH and root health. An appropriate iron "
            "product may be considered after confirmation and local "
            "agricultural guidance."
        )
    },

    "MAGNESIUM_DEFICIENCY": {
        "symptoms": (
            "Magnesium deficiency can cause yellow areas between "
            "the veins, often on older leaves, while veins may "
            "remain green. Other problems can cause similar symptoms."
        ),
        "care": (
            "Confirm the deficiency before considering magnesium "
            "sulphate. Check soil conditions and follow local "
            "agricultural recommendations."
        )
    },

    "NITROGEN_DEFICIENCY": {
        "symptoms": (
            "Nitrogen deficiency may cause older leaves to become "
            "pale or yellow. These symptoms alone cannot confirm "
            "the cause."
        ),
        "care": (
            "Consider nitrogen fertilizer only after confirming "
            "the deficiency. Use soil-test results and local "
            "guidance to determine appropriate application."
        )
    },

    "POTASSIUM_DEFICIENCY": {
        "symptoms": (
            "Potassium deficiency may cause yellowing or browning "
            "around leaf edges. Other stresses may produce similar "
            "symptoms."
        ),
        "care": (
            "Confirm potassium deficiency before considering "
            "muriate of potash (MOP). Follow locally recommended "
            "application rates."
        )
    }
}


def get_chatbot_reply(message, detected_class=None):
    """Generate farming guidance from the predefined knowledge base."""

    text = message.lower().strip()

    if not text:
        return "Please type a question about black pepper farming."

    result_phrases = (
        "my result",
        "prediction result",
        "explain result",
        "explain my prediction",
        "what does my result mean",
        "my prediction",
        "latest result"
    )

    if any(phrase in text for phrase in result_phrases):
        if detected_class in CHATBOT_KNOWLEDGE:
            info = CHATBOT_KNOWLEDGE[detected_class]
            name = DISPLAY_NAMES.get(
                detected_class, detected_class
            )
            recommendation = FERTILIZER_RECOMMENDATIONS.get(
                detected_class, {}
            )

            return (
                f"Your latest PiperGuard prediction is: {name}.\n\n"
                f"What it may mean: {info['symptoms']}\n\n"
                f"Fertilizer guidance: "
                f"{recommendation.get('fertilizer', 'Not available')}\n\n"
                f"Organic option: "
                f"{recommendation.get('organic_option', 'Not available')}\n\n"
                f"Advice: "
                f"{recommendation.get('advice', 'Seek local guidance')}\n\n"
                "This is an image-based prediction, not a confirmed "
                "agricultural diagnosis."
            )

        return (
            "Please analyze a leaf first, then ask me to explain "
            "your result. I can also explain individual nutrient "
            "deficiencies."
        )

    if text in ("hi", "hello", "hey", "hi there", "hello there"):
        return (
            "Hello! 🌿 I'm the PiperGuard Smart Farming Assistant. "
            "Ask me about leaf deficiencies, fertilizer guidance, "
            "organic manure, or black pepper plant care."
        )

    if any(word in text for word in (
        "magnesium", "mg deficiency"
    )):
        key = "MAGNESIUM_DEFICIENCY"

    elif any(word in text for word in (
        "nitrogen", "n deficiency"
    )):
        key = "NITROGEN_DEFICIENCY"

    elif any(word in text for word in (
        "potassium", "k deficiency"
    )):
        key = "POTASSIUM_DEFICIENCY"

    elif any(word in text for word in (
        "iron deficiency", "fe deficiency", "iron"
    )):
        key = "IRON_DEFICIENCY"

    elif any(word in text for word in (
        "healthy leaf", "healthy leaves",
        "healthy plant", "healthy"
    )):
        key = "HEALTHY_LEAVES"

    else:
        key = None

    if key:
        info = CHATBOT_KNOWLEDGE[key]
        recommendation = FERTILIZER_RECOMMENDATIONS[key]

        if any(word in text for word in (
            "fertilizer", "fertiliser", "manure",
            "compost", "treatment", "manage",
            "remedy", "solution", "cure"
        )):
            return (
                f"{recommendation['title']}\n\n"
                f"Fertilizer guidance: "
                f"{recommendation['fertilizer']}\n\n"
                f"Organic option: "
                f"{recommendation['organic_option']}\n\n"
                f"Advice: {recommendation['advice']}"
            )

        return (
            f"{recommendation['title']}\n\n"
            f"Symptoms: {info['symptoms']}\n\n"
            f"Care guidance: {info['care']}"
        )

    if any(word in text for word in (
        "organic manure", "compost", "farmyard manure"
    )):
        return (
            "Well-decomposed farmyard manure or compost can support "
            "soil health. It may not correct every nutrient deficiency. "
            "Choose suitable quantities based on soil conditions and "
            "local black pepper cultivation guidance."
        )

    if any(word in text for word in (
        "plant care", "care tips", "maintain",
        "prevention", "water", "drainage", "watering"
    )):
        return (
            "Black pepper plant care tips:\n"
            "1. Maintain good soil drainage.\n"
            "2. Avoid waterlogging.\n"
            "3. Monitor leaves for nutrient symptoms, pests, and disease.\n"
            "4. Use soil testing to guide fertilizer decisions.\n"
            "5. Follow recommendations from local agricultural experts."
        )

    if "fertilizer" in text or "fertiliser" in text:
        return (
            "The right fertilizer depends on the confirmed nutrient "
            "deficiency, soil conditions, and plant age. Ask me about "
            "nitrogen, potassium, magnesium, or iron for more specific "
            "general guidance."
        )

    return (
        "I can help with black pepper leaf health, nutrient deficiencies, "
        "fertilizer guidance, organic manure, and plant care.\n\n"
        "Try asking:\n"
        "• What are the symptoms of iron deficiency?\n"
        "• How can I manage potassium deficiency?\n"
        "• What organic manure can I use?\n"
        "• Give me black pepper plant care tips.\n"
        "• Explain my result."
    )


# ============================================================
# 7. CHATBOT API
# ============================================================

@app.route("/chat", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    detected_class = data.get("detected_class")

    if not isinstance(message, str) or not message.strip():
        return jsonify({
            "success": False,
            "reply": "Please type a question first."
        }), 400

    if len(message) > 500:
        return jsonify({
            "success": False,
            "reply": "Please keep your question under 500 characters."
        }), 400

    if detected_class not in CHATBOT_KNOWLEDGE:
        detected_class = None

    try:
        reply = get_chatbot_reply(message, detected_class)

        return jsonify({
            "success": True,
            "reply": reply
        }), 200

    except Exception:
        app.logger.exception("Chatbot error")

        return jsonify({
            "success": False,
            "reply": "Sorry, I couldn't answer that. Please try again."
        }), 500


# ============================================================
# 8. WEBSITE PAGE ROUTES
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/assistant")
def assistant_page():
    return render_template("assistant.html")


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
# 9. HEALTH CHECK API
# ============================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "message": "PiperGuard backend is running.",
        "model_loaded": interpreter is not None,
        "classifier": "MobileNetV2 LiteRT",
        "classes": len(CLASS_NAMES)
    }), 200


# ============================================================
# 10. IMAGE PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image received. Please select an image."
            }), 400

        uploaded_file = request.files["image"]

        if not uploaded_file.filename:
            return jsonify({
                "success": False,
                "error": "Please select an image."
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
                )
            }), 400

        file_bytes = uploaded_file.read()

        if not file_bytes:
            return jsonify({
                "success": False,
                "error": "The uploaded file is empty."
            }), 400

        # Decode the uploaded image.
        try:
            with Image.open(io.BytesIO(file_bytes)) as source_image:
                source_image.load()
                image = source_image.convert("RGB")

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ):
            return jsonify({
                "success": False,
                "error": "The uploaded file is not a valid image."
            }), 400

        original_width, original_height = image.size

        # Resize the uploaded image directly for MobileNetV2.
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        image = image.resize((224, 224), resampling)

        # Same MobileNetV2 preprocessing used during training.
        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)
        image_array = (image_array / 127.5) - 1.0

        # Run classification using the LiteRT interpreter.
        with interpreter_lock:
            interpreter.set_tensor(
                input_details[0]["index"],
                image_array.astype(input_details[0]["dtype"])
            )
            interpreter.invoke()
            predictions = interpreter.get_tensor(
                output_details[0]["index"]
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

        # Assumes the model outputs softmax probabilities.
        confidence = float(scores[predicted_index]) * 100.0

        status = (
            "Healthy"
            if predicted_class == "HEALTHY_LEAVES"
            else "Deficiency Detected"
        )

        recommendation = FERTILIZER_RECOMMENDATIONS[predicted_class]

        created_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        # Save successful predictions to history.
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
                created_at
            ))

        return jsonify({
            "success": True,
            "prediction": DISPLAY_NAMES[predicted_class],
            "detected_class": predicted_class,
            "status": status,
            "confidence": round(confidence, 2),
            "recommendation": recommendation,
            "original_size": f"{original_width}x{original_height}",
            "model_input": "224x224"
        }), 200

    except Exception:
        app.logger.exception("Prediction error")

        return jsonify({
            "success": False,
            "error": (
                "Unable to analyze the image. Please try again. "
                "Check the server terminal for details."
            )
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
            "history": [dict(row) for row in rows]
        }), 200

    except Exception:
        app.logger.exception("History retrieval error")

        return jsonify({
            "success": False,
            "error": "Unable to load prediction history.",
            "history": []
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
            "message": "Prediction history cleared."
        }), 200

    except Exception:
        app.logger.exception("Clear history error")

        return jsonify({
            "success": False,
            "error": "Unable to clear prediction history."
        }), 500


# ============================================================
# 13. ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "success": False,
        "error": "Image is too large. Please upload an image under 10 MB."
    }), 413


@app.errorhandler(404)
def page_not_found(_error):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({
            "success": False,
            "error": "The requested endpoint was not found."
        }), 404

    return "Page not found. Please check the URL.", 404


@app.errorhandler(500)
def internal_server_error(_error):
    return jsonify({
        "success": False,
        "error": "An internal server error occurred."
    }), 500


# ============================================================
# 14. START SERVER
# ============================================================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
