"""
Plotting utilities for ECG upstroke detection visualization.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_ecg_with_peaks(signal, rpeaks, fs, duration=5, title="ECG with R-peaks"):
    """
    Plot ECG signal with R-peak annotations.
    
    Args:
        signal (np.array): ECG signal
        rpeaks (np.array): R-peak indices
        fs (int): Sampling frequency
        duration (int): Duration to plot in seconds
        title (str): Plot title
    """
    plt.figure(figsize=(12, 3))
    dur = min(duration * fs, len(signal))
    plt.plot(signal[:dur], label=f"ECG (first {duration} s)")
    rseg = rpeaks[rpeaks < dur]
    plt.scatter(rseg, signal[rseg], s=12, color='red', label="R-peaks")
    plt.legend()
    plt.title(title)
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.show()


def plot_training_samples(dataset, labels_df, n_samples=4):
    """
    Plot training samples with upstroke labels.
    
    Args:
        dataset: ECGUpstrokeDataset instance
        labels_df: DataFrame with segment metadata
        n_samples (int): Number of samples to plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for i in range(min(n_samples, len(dataset))):
        seg, y = dataset[i]
        seg = seg.squeeze().numpy()
        up_idx = int(y.item() * len(seg))
        r_idx = int(labels_df.iloc[i]["r_in_seg"])

        axes[i].plot(seg)
        axes[i].axvline(r_idx, color='red', linestyle='--', label='R-peak')
        axes[i].axvline(up_idx, color='green', linestyle=':', label='Upstroke')
        axes[i].set_title(f'Sample {i+1}: Upstroke at {up_idx} ({(y.item()*100):.1f}% of segment)')
        axes[i].set_xlabel('Samples')
        axes[i].set_ylabel('Normalized Amplitude')
        axes[i].legend()

    plt.tight_layout()
    plt.show()


def plot_error_distribution(errors_ms, mae_ms, dataset_name="Dataset"):
    """
    Plot error distribution histogram.
    
    Args:
        errors_ms (np.array): Error values in milliseconds
        mae_ms (float): Mean absolute error in milliseconds
        dataset_name (str): Name of the dataset
    """
    plt.figure(figsize=(10, 5))
    plt.hist(errors_ms, bins=50, alpha=0.7, color='skyblue', edgecolor='black', linewidth=0.5, label='Error Distribution')
    plt.axvline(x=mae_ms, color='red', linestyle='dashed', linewidth=2, label=f'MAE: {mae_ms:.2f} ms')
    plt.xlabel('Absolute Error (ms)')
    plt.ylabel('Frequency')
    plt.title(f'Error Distribution - {dataset_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
