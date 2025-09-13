"""
Training and evaluation utilities for ECG upstroke detection.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import json


def train_model(model, train_dataset, val_dataset, epochs=20, batch_size=32, lr=1e-3, device='cuda'):
    """
    Train the upstroke detection model.
    
    Args:
        model: PyTorch model to train
        train_dataset: Training dataset
        val_dataset: Validation dataset
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        lr (float): Learning rate
        device (str): Device to use for training
    
    Returns:
        tuple: (trained_model, train_losses, val_losses)
    """
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=2, pin_memory=True)

    # Initialize optimizer and loss function
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3)

    # Track training progress
    train_losses = []
    val_losses = []
    best_val = float('inf')
    best_state = None

    print("Starting training...")
    for epoch in range(1, epochs+1):
        # Training phase
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            y_hat = model(x)
            loss = loss_fn(y_hat, y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(train_dataset)
        train_losses.append(tr_loss)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)
                y_hat = model(x)
                loss = loss_fn(y_hat, y)
                val_loss += loss.item() * x.size(0)
        val_loss /= len(val_dataset)
        val_losses.append(val_loss)

        # Update learning rate
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d} | Train MSE: {tr_loss:.6f} | Val MSE: {val_loss:.6f} | LR: {opt.param_groups[0]['lr']:.2e}")

        # Save best model
        if val_loss < best_val:
            best_val = val_loss
            best_state = model.state_dict().copy()
            torch.save(best_state, "artifacts/best_model.pt")

    # Load best weights
    model.load_state_dict(best_state)

    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, epochs+1), train_losses, label='Training Loss')
    plt.plot(range(1, epochs+1), val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig("artifacts/training_history.png", dpi=300, bbox_inches='tight')
    plt.show()

    return model, train_losses, val_losses


def evaluate_model(model, dataset, fs, seg_len, batch_size=64, dataset_name="Dataset", device='cuda'):
    """
    Evaluate the model on a dataset.
    
    Args:
        model: Trained PyTorch model
        dataset: Dataset to evaluate on
        fs (int): Sampling frequency
        seg_len (int): Segment length
        batch_size (int): Batch size for evaluation
        dataset_name (str): Name of the dataset for display
        device (str): Device to use for evaluation
    
    Returns:
        dict: Evaluation metrics
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y_hat = model(x).cpu().numpy()
            preds.append(y_hat)
            trues.append(y.numpy())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    # Convert to indices (samples)
    preds_idx = np.clip((preds * seg_len), 0, seg_len-1)
    trues_idx = np.clip((trues * seg_len), 0, seg_len-1)

    # Calculate metrics
    mae_samples = np.mean(np.abs(preds_idx - trues_idx))
    mae_ms = (1000.0 * mae_samples) / fs

    within_10ms = np.mean(np.abs(preds_idx - trues_idx) <= (0.010 * fs)) * 100.0
    within_20ms = np.mean(np.abs(preds_idx - trues_idx) <= (0.020 * fs)) * 100.0

    # Calculate RMSE
    rmse_samples = np.sqrt(np.mean((preds_idx - trues_idx) ** 2))
    rmse_ms = (1000.0 * rmse_samples) / fs

    print(f"{dataset_name} Results:")
    print(f"MAE: {mae_samples:.3f} samples (~{mae_ms:.2f} ms @ {fs} Hz)")
    print(f"RMSE: {rmse_samples:.3f} samples (~{rmse_ms:.2f} ms @ {fs} Hz)")
    print(f"Within ±10 ms: {within_10ms:.1f}% | Within ±20 ms: {within_20ms:.1f}%")

    # Plot error distribution
    errors_ms = (1000.0 * np.abs(preds_idx - trues_idx)) / fs
    plt.figure(figsize=(10, 5))
    plt.hist(errors_ms, bins=50, alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5, label='Error Distribution')
    plt.axvline(x=mae_ms, color='red', linestyle='dashed', linewidth=2, label=f'MAE: {mae_ms:.2f} ms')
    plt.xlabel('Absolute Error (ms)')
    plt.ylabel('Frequency')
    plt.title(f'Error Distribution - {dataset_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    return {
        "mae_samples": float(mae_samples),
        "mae_ms": float(mae_ms),
        "rmse_samples": float(rmse_samples),
        "rmse_ms": float(rmse_ms),
        "within_10ms_pct": float(within_10ms),
        "within_20ms_pct": float(within_20ms),
        "preds_rel": preds,
        "trues_rel": trues
    }
