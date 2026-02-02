from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
CORS(app)   # ✅ THIS FIXES THE ISSUE

model = tf.keras.models.load_model("../model/hematovision_wbc_model.h5")

CLASSES = [
    'BASOPHIL',
    'EOSINOPHIL',
    'LYMPHOCYTE',
    'MONOCYTE',
    'NEUTROPHIL'
]

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(file).resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    idx = np.argmax(preds)

    return jsonify({
        "prediction": CLASSES[idx],
        "confidence": float(preds[idx]) * 100
    })

if __name__ == "__main__":
    app.run(debug=True)

