import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import sys
import copy

import config
import utils

def main():
    try:
        model = tf.keras.models.load_model(config.MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please train the model first by running train.py")
        sys.exit(1)

    print("Model loaded successfully.")
    
    # In some cases, we need the labels mapping
    # Assuming A-Z classes alphabetically
    classes = [chr(i) for i in range(ord('A'), ord('Z')+1)]
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    # Accumulate last N predictions for smoothing
    N = 10
    prediction_history = deque(maxlen=N)
    
    sentence = ""
    current_word = ""

    print("Press 'q' to quit. Press 'SPACE' to add a space to the sentence. Press 'c' to clear.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1) # Mirror
        display_frame = copy.deepcopy(frame)
        
        # Region of Interest for gesture
        # Top right corner
        h, w, _ = frame.shape
        roi_size = 250
        cv2.rectangle(display_frame, (w-roi_size-20, 20), (w-20, roi_size+20), (0, 255, 0), 2)
        
        roi = frame[20:roi_size+20, w-roi_size-20:w-20]
        
        try:
            processed_roi = utils.preprocess_image(roi, config.IMAGE_SIZE)
            # Expand dims to match batch size 1 and channels 1 (or 3)
            processed_roi = np.expand_dims(processed_roi, axis=0)
            if len(processed_roi.shape) == 3:
                processed_roi = np.expand_dims(processed_roi, axis=-1)
                
            predictions = model.predict(processed_roi, verbose=0)[0]
            max_idx = np.argmax(predictions)
            prob = predictions[max_idx]
            
            if prob > config.CONFIDENCE_THRESHOLD:
                predicted_class = classes[max_idx]
                prediction_history.append(predicted_class)
            else:
                prediction_history.append(None)
                
            # Smoothing: majority vote
            if len(prediction_history) > 0:
                valid_preds = [p for p in prediction_history if p is not None]
                if len(valid_preds) > N // 2:
                    majority_pred = max(set(valid_preds), key=valid_preds.count)
                    
                    # Accumulate sentence logic:
                    # Only append if it's different from the last letter we committed
                    # For simplicity, let's just display the current stable gesture.
                    # Appending to sentence can be tricky without trigger keys.
                    # Let's say if predicted is stable for N frames, and different from last added.
                else:
                    majority_pred = "Waiting..."
            else:
                majority_pred = "Waiting..."

            cv2.putText(display_frame, f"Prediction: {majority_pred} ({prob:.2f})", (10, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                        
            # Display current sentence
            cv2.putText(display_frame, f"Sentence: {sentence}{current_word}", (10, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        
        except Exception as e:
            # ROI issue or processing error
            pass

        cv2.imshow("ISL Real-time Prediction", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '): # Spacebar
            sentence += current_word + " "
            current_word = ""
            prediction_history.clear()
        elif key == ord('c'):
            sentence = ""
            current_word = ""
        elif key == ord('a'): # Accept current letter
            if majority_pred != "Waiting...":
                current_word += majority_pred
                prediction_history.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
