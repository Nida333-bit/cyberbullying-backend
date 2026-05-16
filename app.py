from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline
import os

app = Flask(__name__)
CORS(app)

# -------------------------
# LOAD BERT MODEL (AI)
# -------------------------
classifier = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

# -------------------------
# STRONGER KEYWORD LIST (SOCIAL + INDIRECT CYBERBULLYING)
# -------------------------
danger_keywords = [
    "careful", "damage", "rumors", "destroy",
    "leak", "private", "spread", "embarrass",
    "watching", "reputation", "warning",
    "nobody wants you", "no one wants you",
    "everyone hates you", "tired of you",
    "stop talking", "shut up",
    "pretend to like you",
    "useless", "worthless", "annoying"
]

# -------------------------
# API ROUTE
# -------------------------
@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()

    # safer input handling
    text = data.get('text', '').lower()

    # empty input check
    if text.strip() == "":
        return jsonify({
            "prediction": "invalid",
            "confidence": 0.0
        })

    # AI prediction
    result = classifier(text)[0]

    label = result['label']
    score = result['score']

    # -------------------------
    # HYBRID LOGIC (IMPROVED)
    # -------------------------
    keyword_match = any(word in text for word in danger_keywords)

    # LOWER threshold for better sensitivity
    if (label == "toxic" and score >= 0.50) or keyword_match:
        prediction = "toxic"
    else:
        prediction = "safe"

    # return result
    return jsonify({
        "prediction": prediction,
        "confidence": float(score)
    })


# -------------------------
# RUN SERVER (RAILWAY FIXED)
# -------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)