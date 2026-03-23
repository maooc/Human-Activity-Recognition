"""
Model training and ensemble module for Human Activity Recognition.

This module provides:
1. Model factory for creating base estimators (ensemble_model.py)
2. Hyperparameter optimizer with pipeline preservation (ensemble_model.py)
3. Ensemble model with VotingClassifier (ensemble_model.py)
4. Unified HARClassifier interface (har_classifier.py)

Key improvement: Complete pipeline preservation to ensure
training/prediction consistency (no train/serving skew).
"""
from src.models.ensemble_model import (
    ModelFactory,
    HyperparameterOptimizer,
    EnsembleModel
)
from src.models.har_classifier import (
    HARClassifier,
    create_har_pipeline,
    HARClassifierCV
)

__all__ = [
    'ModelFactory',
    'HyperparameterOptimizer',
    'EnsembleModel',
    'HARClassifier',
    'create_har_pipeline',
    'HARClassifierCV'
]
