from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import os
import io
import math
from collections import Counter

# Import local configurations
import config
import utils

app = Flask(__name__)

# Try loading the model globally
MODEL = None
try:
    import tensorflow as tf
    # Only load if it exists
    if os.path.exists(config.MODEL_PATH):
        MODEL = tf.keras.models.load_model(config.MODEL_PATH)
        print("Model loaded globally in backend.")
    else:
        print("Model not found. Please train it first.")
except Exception as e:
    print(f"Failed to load TF model: {e}")

CLASSES = [chr(i) for i in range(ord('A'), ord('Z')+1)]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_frame', methods=['POST'])
def predict_frame():
    """
    Expects a JSON payload with 'image': base64 string
    Returns predicted letter or none.
    """
    if MODEL is None:
        return jsonify({'prediction': 'Model missing', 'confidence': 0.0})

    data = request.json
    if not data or 'image' not in data:
        return jsonify({'error': 'No image provided'})

    image_data = data['image']
    # If the image_data starts with 'data:image/jpeg;base64,', split it
    if ',' in image_data:
        image_data = image_data.split(',')[1]

    try:
        # Decode base64
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Assuming the image is cropped or we process the whole frame 
        # Usually webcams send the full frame. We can resize the whole frame
        # to focus on hands, or let the user align with a virtual box. 
        # For simplicity, we just resize the entire image here to match input size.
        # Alternatively, we predict directly on the center. Let's just resize.
        processed = utils.preprocess_image(img, config.IMAGE_SIZE)
        processed = np.expand_dims(processed, axis=0) # batch dim
        if len(processed.shape) == 3:
            processed = np.expand_dims(processed, axis=-1) # channel dim

        preds = MODEL.predict(processed, verbose=0)[0]
        max_idx = np.argmax(preds)
        confidence = float(preds[max_idx])

        if confidence > config.CONFIDENCE_THRESHOLD:
            prediction = CLASSES[max_idx]
        else:
            prediction = "?"

        return jsonify({'prediction': prediction, 'confidence': confidence})

    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
