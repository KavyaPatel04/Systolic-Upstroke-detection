#!/usr/bin/env python3
"""
Main training script for ECG upstroke detection.
"""

import os
import sys
import json
import pandas as pd
import torch
from torch.utils.data import random_split

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data import ECGUpstrokeDataset, process_ecg_record
from models import UpstrokeNet
from utils import seed_everything, train_model, evaluate_model


def main():
    """Main training pipeline."""
    
    # Configuration parameters
    TRAIN_RECORDS = ['100', '101', '102', '103', '104']  # Records for training
    TEST_RECORDS = ['105', '106']                       # Records for testing (unseen data)
    PN_DIR = 'mitdb'                                    # PhysioNet database name
    LEAD = 0                                            # ECG lead to use
    
    # Window design parameters
    PRE_SEC = 0.10       # 100 ms before R-peak
    POST_SEC = 0.30      # 300 ms after R-peak
    POST_LABEL_SEC_MIN = 0.010  # search start for upstroke label (10 ms after R)
    POST_LABEL_SEC_MAX = 0.150  # search end for upstroke label (150 ms after R)
    
    # Training parameters
    EPOCHS = 20
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3
    
    # Create directories for saving data
    os.makedirs("data/segments/train", exist_ok=True)
    os.makedirs("data/segments/test", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    
    # Set random seeds for reproducibility
    seed_everything(42)
    
    # Set device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    
    # Process training records
    print("Processing training records...")
    train_annotations = []
    for rec_id in TRAIN_RECORDS:
        df_rec = process_ecg_record(rec_id, "data/segments/train", 
                                  pn_dir=PN_DIR, lead=LEAD,
                                  pre_sec=PRE_SEC, post_sec=POST_SEC,
                                  post_label_sec_min=POST_LABEL_SEC_MIN,
                                  post_label_sec_max=POST_LABEL_SEC_MAX)
        train_annotations.append(df_rec)
        print(f"[{rec_id}] Created {len(df_rec)} segments")
    
    # Process test records (unseen data)
    print("Processing test records...")
    test_annotations = []
    for rec_id in TEST_RECORDS:
        df_rec = process_ecg_record(rec_id, "data/segments/test", is_test=True,
                                  pn_dir=PN_DIR, lead=LEAD,
                                  pre_sec=PRE_SEC, post_sec=POST_SEC,
                                  post_label_sec_min=POST_LABEL_SEC_MIN,
                                  post_label_sec_max=POST_LABEL_SEC_MAX)
        test_annotations.append(df_rec)
        print(f"[{rec_id}] Created {len(df_rec)} segments")
    
    # Save annotations
    train_labels_df = pd.concat(train_annotations, ignore_index=True) if train_annotations else pd.DataFrame()
    train_csv_path = "data/segments/train/upstroke_annotations.csv"
    train_labels_df.to_csv(train_csv_path, index=False)
    print(f"Saved training labels to: {train_csv_path}")
    
    test_labels_df = pd.concat(test_annotations, ignore_index=True) if test_annotations else pd.DataFrame()
    test_csv_path = "data/segments/test/upstroke_annotations.csv"
    test_labels_df.to_csv(test_csv_path, index=False)
    print(f"Saved test labels to: {test_csv_path}")
    
    print(f"Total training segments: {len(train_labels_df)}")
    print(f"Total test segments: {len(test_labels_df)}")
    
    # Create datasets
    train_dataset = ECGUpstrokeDataset("data/segments/train", train_csv_path, standardize='zscore')
    test_dataset = ECGUpstrokeDataset("data/segments/test", test_csv_path, standardize='zscore')
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Split training data into train and validation sets
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Training subset: {len(train_subset)} samples")
    print(f"Validation subset: {len(val_subset)} samples")
    
    # Initialize model
    model = UpstrokeNet().to(DEVICE)
    print("Model architecture:")
    print(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Train the model
    model, train_losses, val_losses = train_model(
        model, train_subset, val_subset, 
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, device=DEVICE
    )
    
    # Get parameters for evaluation
    fs = int(train_labels_df['fs'].iloc[0])
    seg_len = int(train_labels_df['seg_len'].iloc[0])
    
    # Evaluate on training data
    print("=" * 50)
    evaluate_model(model, train_dataset, fs=fs, seg_len=seg_len, 
                  dataset_name="Training", device=DEVICE)
    
    # Evaluate on validation data
    print("=" * 50)
    evaluate_model(model, val_subset, fs=fs, seg_len=seg_len, 
                  dataset_name="Validation", device=DEVICE)
    
    # Evaluate on test data (unseen records)
    print("=" * 50)
    evaluate_model(model, test_dataset, fs=fs, seg_len=seg_len, 
                  dataset_name="Test (Unseen)", device=DEVICE)
    
    # Save final model and metadata
    torch.save(model.state_dict(), "artifacts/final_model.pt")
    
    meta = {
        "train_records": TRAIN_RECORDS,
        "test_records": TEST_RECORDS,
        "fs": fs,
        "seg_len": seg_len,
        "pre_samples": int(train_labels_df['r_in_seg'].iloc[0]),
        "post_samples": seg_len - int(train_labels_df['r_in_seg'].iloc[0]),
        "device": str(DEVICE),
        "total_params": total_params,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE
    }
    
    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print("Model and metadata saved to 'artifacts' directory")


if __name__ == "__main__":
    main()
