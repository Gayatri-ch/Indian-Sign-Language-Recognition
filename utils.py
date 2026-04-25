import os
import cv2
import numpy as np

def preprocess_image(img, image_size):
    # Resize and normalize
    # img is expected to be a BGR image from cv2
    img = cv2.resize(img, image_size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # Often grayscale works better for simple shapes, but let's keep RGB/Gray flexible.
    img = img / 255.0
    return img

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]

def calculate_sentence_accuracy(predicted, expected):
    """
    Computes a simple similarity score based on Levenshtein distance.
    Returns value between 0.0 and 1.0
    """
    if not expected:
        return 0.0 if predicted else 1.0
    
    distance = levenshtein_distance(predicted, expected)
    max_len = max(len(predicted), len(expected))
    
    if max_len == 0:
        return 1.0
        
    return max(0.0, 1.0 - (distance / max_len))
