"""
ECG Upstroke Dataset class for PyTorch data loading.
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset


class ECGUpstrokeDataset(Dataset):
    """
    Loads ECG segments from disk and supervised labels from CSV.
    Label is the normalized upstroke position in the segment [0,1].
    """
    
    def __init__(self, segment_dir, csv_path, standardize='zscore'):
        """
        Initialize the dataset.
        
        Args:
            segment_dir (str): Directory containing ECG segment files
            csv_path (str): Path to CSV file with annotations
            standardize (str): Standardization method ('zscore' or None)
        """
        self.segment_dir = segment_dir
        self.meta = pd.read_csv(csv_path)
        self.standardize = standardize

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        seg = np.load(os.path.join(self.segment_dir, row["file"])).astype(np.float32)

        # Standardize the segment
        if self.standardize == 'zscore':
            mean = seg.mean()
            std = seg.std() + 1e-7
            seg = (seg - mean) / std

        seg = torch.from_numpy(seg).float().unsqueeze(0)  # (1, L)
        y = torch.tensor(row["up_rel"], dtype=torch.float32)  # scalar in [0,1]
        return seg, y
