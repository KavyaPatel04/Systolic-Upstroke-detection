#!/usr/bin/env python3
"""
Inference script for ECG upstroke detection.
"""

import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data import ECGUpstrokeDataset
from models import UpstrokeNet
from utils import seed_everything


def load_model(model_path, metadata_path, device='cuda'):
    """
    Load trained model and metadata.
    
    Args:
        model_path (str): Path to saved model weights
        metadata_path (str): Path to model metadata
        device (str): Device to load model on
    
    Returns:
        tuple: (model, metadata)
    """
    # Load metadata
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Initialize model
    model = UpstrokeNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model, metadata


def predict_upstroke(model, ecg_segment, device='cuda'):
    """
    Predict upstroke position for a single ECG segment.
    
    Args:
        model: Trained model
        ecg_segment (np.array): ECG segment array
        device (str): Device to use for inference
    
    Returns:
        float: Predicted upstroke position (normalized 0-1)
    """
    # Preprocess segment
    mean = ecg_segment.mean()
    std = ecg_segment.std() + 1e-7
    segment_normalized = (ecg_segment - mean) / std
    
    # Convert to tensor
    segment_tensor = torch.from_numpy(segment_normalized).float().unsqueeze(0).unsqueeze(0)
    segment_tensor = segment_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        prediction = model(segment_tensor)
    
    return prediction.cpu().item()


def visualize_prediction(ecg_segment, r_peak_idx, upstroke_idx, fs, title="ECG Segment with Upstroke Prediction"):
    """
    Visualize ECG segment with R-peak and predicted upstroke.
    
    Args:
        ecg_segment (np.array): ECG segment
        r_peak_idx (int): R-peak index in segment
        upstroke_idx (int): Predicted upstroke index
        fs (int): Sampling frequency
        title (str): Plot title
    """
    plt.figure(figsize=(12, 4))
    plt.plot(ecg_segment, label='ECG Segment')
    plt.axvline(r_peak_idx, color='red', linestyle='--', label='R-peak')
    plt.axvline(upstroke_idx, color='green', linestyle=':', label='Predicted Upstroke')
    plt.xlabel('Samples')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def main():
    """Main inference pipeline."""
    
    # Configuration
    MODEL_PATH = "artifacts/final_model.pt"
    METADATA_PATH = "artifacts/model_metadata.json"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}")
        print("Please train the model first using: python scripts/train.py")
        return
    
    if not os.path.exists(METADATA_PATH):
        print(f"Metadata not found at {METADATA_PATH}")
        return
    
    # Load model
    print("Loading trained model...")
    model, metadata = load_model(MODEL_PATH, METADATA_PATH, DEVICE)
    print(f"Model loaded successfully!")
    print(f"Model parameters: {metadata.get('total_params', 'Unknown'):,}")
    print(f"Training records: {metadata.get('train_records', [])}")
    print(f"Test records: {metadata.get('test_records', [])}")
    
    # Example: Load a test dataset for inference
    test_csv_path = "data/segments/test/upstroke_annotations.csv"
    if os.path.exists(test_csv_path):
        print("\nLoading test dataset for inference...")
        test_dataset = ECGUpstrokeDataset("data/segments/test", test_csv_path)
        
        # Run inference on a few samples
        print("Running inference on test samples...")
        for i in range(min(3, len(test_dataset))):
            segment, true_upstroke = test_dataset[i]
            segment_array = segment.squeeze().numpy()
            
            # Predict upstroke
            predicted_upstroke = predict_upstroke(model, segment_array, DEVICE)
            
            # Convert to indices
            seg_len = len(segment_array)
            r_peak_idx = seg_len // 4  # Approximate R-peak position
            true_idx = int(true_upstroke.item() * seg_len)
            pred_idx = int(predicted_upstroke * seg_len)
            
            # Calculate error
            error_ms = abs(pred_idx - true_idx) * 1000 / metadata['fs']
            
            print(f"\nSample {i+1}:")
            print(f"  True upstroke: {true_idx} samples ({true_upstroke.item():.3f} normalized)")
            print(f"  Predicted upstroke: {pred_idx} samples ({predicted_upstroke:.3f} normalized)")
            print(f"  Error: {error_ms:.2f} ms")
            
            # Visualize
            visualize_prediction(segment_array, r_peak_idx, pred_idx, metadata['fs'], 
                               f"Sample {i+1} - Error: {error_ms:.2f} ms")
    else:
        print(f"Test dataset not found at {test_csv_path}")
        print("Please run training first to generate test data.")


if __name__ == "__main__":
    main()
