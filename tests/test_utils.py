"""
Unit tests for utility functions.
"""

import pytest
import numpy as np
from src.utils.metrics import calculate_metrics


class TestMetrics:
    """Test suite for metric calculation functions."""
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        y_true = [0, 1, 1, 2, 2]
        y_pred = [0, 1, 2, 2, 2]
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        
        for value in metrics.values():
            assert 0 <= value <= 1
    
    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = [0, 1, 2, 0, 1]
        y_pred = y_true.copy()
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert metrics['accuracy'] == 1.0
        assert metrics['precision'] == 1.0
        assert metrics['recall'] == 1.0
        assert metrics['f1'] == 1.0
