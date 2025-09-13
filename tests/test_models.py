"""
Unit tests for model components.
"""

import pytest
import torch
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models import UpstrokeNet


class TestUpstrokeNet:
    """Test cases for UpstrokeNet model."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = UpstrokeNet()
        assert isinstance(model, UpstrokeNet)
    
    def test_model_forward_pass(self):
        """Test model forward pass."""
        model = UpstrokeNet()
        batch_size = 4
        seq_length = 144  # 400ms at 360Hz
        
        # Create dummy input
        x = torch.randn(batch_size, 1, seq_length)
        
        # Forward pass
        output = model(x)
        
        # Check output shape
        assert output.shape == (batch_size,)
        assert torch.all(output >= 0) and torch.all(output <= 1)  # Sigmoid output
    
    def test_model_parameters(self):
        """Test model parameter count."""
        model = UpstrokeNet()
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0
        assert total_params < 50000  # Should be lightweight
    
    def test_model_gradient_flow(self):
        """Test that gradients flow properly."""
        model = UpstrokeNet()
        x = torch.randn(2, 1, 144, requires_grad=True)
        output = model(x)
        loss = output.sum()
        loss.backward()
        
        # Check that gradients exist
        assert x.grad is not None
        for param in model.parameters():
            assert param.grad is not None


if __name__ == "__main__":
    pytest.main([__file__])
