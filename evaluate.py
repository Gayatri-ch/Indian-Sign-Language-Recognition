import numpy as np
import utils

def test_sentence_accuracy():
    print("Testing Sentence Accuracy Metrics")
    print("-" * 30)
    
    test_cases = [
        ("HELLO", "HELLO"),        # Exact match
        ("HELO", "HELLO"),         # Missing letter
        ("HELLLO", "HELLO"),       # Extra letter
        ("WORLD", "WORD"),         # Different length/spelling
        ("A", "B"),                # Single letter mismatch
        ("", "TEST")               # Empty prediction
    ]
    
    for pred, expected in test_cases:
        acc = utils.calculate_sentence_accuracy(pred, expected)
        distance = utils.levenshtein_distance(pred, expected)
        print(f"Predicted: '{pred}' | Expected: '{expected}'")
        print(f"  -> Levenshtein Distance: {distance}")
        print(f"  -> Accuracy Score: {acc:.2f}")
        print("-" * 30)

if __name__ == '__main__':
    test_sentence_accuracy()
