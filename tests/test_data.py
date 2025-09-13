"""
Unit tests for data processing components.
"""

import pytest
import pandas as pd
import numpy as np
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data import ECGUpstrokeDataset


class TestECGUpstrokeDataset:
    """Test cases for ECGUpstrokeDataset."""
    
    def setup_method(self):
        """Set up test data."""
        # Create temporary test data
        self.test_dir = "test_segments"
        os.makedirs(self.test_dir, exist_ok=True)
        
        # Create dummy segment files
        self.segment_files = []
        for i in range(5):
            filename = f"seg_test_{i}.npy"
            segment = np.random.randn(144).astype(np.float32)  # 400ms at 360Hz
            np.save(os.path.join(self.test_dir, filename), segment)
            self.segment_files.append(filename)
        
        # Create dummy CSV
        self.csv_data = pd.DataFrame({
            'record': ['test'] * 5,
            'file': self.segment_files,
            'fs': [360] * 5,
            'seg_len': [144] * 5,
            'r_in_seg': [36] * 5,  # R-peak at 1/4 of segment
            'up_idx': [72] * 5,    # Upstroke at 1/2 of segment
            'up_rel': [0.5] * 5,   # Normalized position
            'global_r': [1000, 2000, 3000, 4000, 5000],
            'seg_start': [964, 1964, 2964, 3964, 4964],
            'seg_end': [1108, 2108, 3108, 4108, 5108]
        })
        self.csv_path = os.path.join(self.test_dir, "test_annotations.csv")
        self.csv_data.to_csv(self.csv_path, index=False)
    
    def teardown_method(self):
        """Clean up test data."""
        import shutil
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
    
    def test_dataset_initialization(self):
        """Test dataset initialization."""
        dataset = ECGUpstrokeDataset(self.test_dir, self.csv_path)
        assert len(dataset) == 5
    
    def test_dataset_getitem(self):
        """Test dataset item access."""
        dataset = ECGUpstrokeDataset(self.test_dir, self.csv_path)
        
        # Test first item
        segment, label = dataset[0]
        
        # Check segment
        assert isinstance(segment, torch.Tensor)
        assert segment.shape == (1, 144)  # (channels, length)
        assert segment.dtype == torch.float32
        
        # Check label
        assert isinstance(label, torch.Tensor)
        assert label.shape == ()
        assert label.dtype == torch.float32
        assert 0 <= label.item() <= 1
    
    def test_dataset_standardization(self):
        """Test dataset standardization."""
        dataset = ECGUpstrokeDataset(self.test_dir, self.csv_path, standardize='zscore')
        segment, _ = dataset[0]
        
        # Check that segment is standardized (mean ~0, std ~1)
        segment_np = segment.squeeze().numpy()
        assert abs(segment_np.mean()) < 0.1
        assert abs(segment_np.std() - 1.0) < 0.1
    
    def test_dataset_no_standardization(self):
        """Test dataset without standardization."""
        dataset = ECGUpstrokeDataset(self.test_dir, self.csv_path, standardize=None)
        segment, _ = dataset[0]
        
        # Check that segment is not standardized
        segment_np = segment.squeeze().numpy()
        # Original data should have different mean/std
        assert not (abs(segment_np.mean()) < 0.1 and abs(segment_np.std() - 1.0) < 0.1)


if __name__ == "__main__":
    pytest.main([__file__])
