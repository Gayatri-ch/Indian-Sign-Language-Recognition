# Indian Sign Language (ISL) Recognition System

A real-time hand gesture recognition system designed to translate Indian Sign Language alphabets (A-Z) using a Convolutional Neural Network (CNN) and a Flask-based web interface.

## Features
- **Local OpenCV Prediction**: Test and visualize the gesture recognition locally using `predict.py`.
- **Flask Web Interface**: A sleek web interface that uses browser webcams and streams to a backend API for real-time predictions.
- **Dynamic Sentence Building**: The system incorporates a temporal smoothing algorithm (majority voting) to accumulate stable letter predictions and construct valid sentences interactively using keyboard commands ('a' to add, 'Space' for spaces, 'c' to clear).
- **Embedded Sign Manual**: A dynamically populated reference manual to help users mimic the correct gestures on camera.

## Project Structure
- `config.py` - Hyperparameters, dataset paths, and configurations.
- `utils.py` - Core utilities for image ingestion, normalization, and sentence-level Levenshtein accuracy evaluation.
- `train.py` - Training pipeline for the CNN using `tf.keras`.
- `predict.py` - Local OpenCV continuous prediction script.
- `evaluate.py` - Testing script to preview sentence-level evaluation functions.
- `app.py` - Flask server to run the frontend application.
- `copy_images.py` - Helper script to extract static manual images from the dataset.
- `templates/` and `static/` - HTML, CSS, JavaScript files.

## Setup Instructions

1. **Install Dependencies**
   It's highly recommended to use a virtual environment. Install the required Python packages:
   ```bash
   pip install flask opencv-python numpy tensorflow matplotlib
   ```

2. **Prepare the Dataset**
   - Extract your `grs.zip` dataset. Ideally, your classes should be inside `dataset/own-data/own-data/A...Z`.
   - Run the image extraction tool to populate the web manual:
     ```bash
     python copy_images.py
     ```

3. **Train the Model**
   ```bash
   python train.py
   ```
   This will output a `model.h5` file inside your repository.

4. **Run the Application**
   - **For Local OpenCV window**: 
     ```bash
     python predict.py
     ```
   - **For Web Frontend Viewer**: 
     ```bash
     python app.py
     ```
     Navigate to `http://127.0.0.1:5000` to interact with your system.
