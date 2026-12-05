"""
Unit tests for Toy CNN Architecture and Parameter Precision.
Verifies exact 44,400 parameter budget, forward pass, backward pass, and vector serialization.
"""

import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.tv2_config import ModelConfig
from src.ml.models.toy_cnn import ToyCNN, PrunedLinear


class TestToyCNNArchitecture:
    """Test suite for ToyCNN architecture specifications."""

    def test_pruned_linear_params(self):
        """Test PrunedLinear connection buffer parameter count."""
        layer = PrunedLinear(in_features=1568, out_features=64, target_params=39470)
        assert layer.total_parameters == 39470
        assert layer.weight_active.numel() == 39406
        assert layer.bias.numel() == 64

    def test_pruned_linear_forward_backward(self):
        """Test forward pass and backpropagation gradient flow through PrunedLinear."""
        layer = PrunedLinear(in_features=1568, out_features=64, target_params=39470)
        x = torch.randn(8, 1568)
        out = layer(x)
        assert out.shape == (8, 64)
        
        loss = out.sum()
        loss.backward()
        assert layer.weight_active.grad is not None
        assert layer.weight_active.grad.shape == (39406,)
        assert layer.bias.grad is not None
        assert layer.bias.grad.shape == (64,)

    def test_exact_total_parameters(self):
        """
        Verify model parameter count is EXACTLY 44,400 float32 parameters.
        Corresponds to the 177,600 bytes (~173.44 KB) SecAgg+ payload specification.
        """
        model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES)
        total_params = model.get_total_params()
        assert total_params == 44400, f"Expected 44,400 params, got {total_params}"

    def test_layer_breakdown(self):
        """Verify layer-by-layer parameter breakdown."""
        model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES)
        breakdown = model.get_param_breakdown()
        
        assert breakdown["conv1"] == 160, f"Conv1 expected 160, got {breakdown['conv1']}"
        assert breakdown["conv2"] == 4640, f"Conv2 expected 4640, got {breakdown['conv2']}"
        assert breakdown["fc1"] == 39470, f"FC1 expected 39470, got {breakdown['fc1']}"
        assert breakdown["fc2"] == 130, f"FC2 expected 130, got {breakdown['fc2']}"
        assert breakdown["total"] == 44400

    def test_forward_pass_shape(self):
        """Test forward propagation with batch of 28x28 grayscale chest X-rays."""
        model = ToyCNN()
        batch_size = 16
        dummy_input = torch.randn(batch_size, 1, 28, 28)
        output = model(dummy_input)
        
        assert output.shape == (batch_size, 2)
        assert not torch.isnan(output).any()

    def test_flattened_parameter_vector(self):
        """
        Test vector serialization:
        1D flattened parameter vector must have length 44,400 and byte size 177,600 bytes.
        """
        model = ToyCNN()
        flat_params = model.get_flattened_parameters()
        
        assert flat_params.numel() == 44400
        assert flat_params.dtype == torch.float32
        assert flat_params.element_size() * flat_params.numel() == 177600

    def test_round_trip_parameter_loading(self):
        """Test that setting flattened parameters restores exact numerical weights."""
        model1 = ToyCNN()
        model2 = ToyCNN()
        
        # Randomize model1
        with torch.no_grad():
            for p in model1.parameters():
                p.add_(torch.randn_like(p))
                
        flat_vec = model1.get_flattened_parameters()
        model2.set_flattened_parameters(flat_vec)
        
        # Verify model2 outputs match model1 exactly
        x = torch.randn(4, 1, 28, 28)
        model1.eval()
        model2.eval()
        with torch.no_grad():
            y1 = model1(x)
            y2 = model2(x)
            assert torch.allclose(y1, y2, atol=1e-6)

    def test_flattened_gradients(self):
        """Test gradient extraction for DLG attack compatibility."""
        model = ToyCNN()
        x = torch.randn(1, 1, 28, 28)
        target = torch.tensor([1], dtype=torch.long)
        
        criterion = nn.CrossEntropyLoss()
        logits = model(x)
        loss = criterion(logits, target)
        loss.backward()
        
        flat_grads = model.get_flattened_gradients()
        assert flat_grads.shape == (44400,)
        assert not torch.all(flat_grads == 0)
