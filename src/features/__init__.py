"""
Feature selection and transformation module for Human Activity Recognition.

This module provides:
1. Sklearn-compatible feature transformers (feature_transformers.py)
2. Feature selection pipeline wrapper (feature_selector.py)

All components follow sklearn API conventions to ensure consistency
in training/prediction pipelines and proper serialization.
"""
from src.features.feature_selector import FeatureSelectionPipeline
from src.features.feature_transformers import (
    CorrelationThreshold,
    VarianceThresholdDF,
    RFEFeatureSelector,
    create_feature_selection_pipeline
)

__all__ = [
    'FeatureSelectionPipeline',
    'CorrelationThreshold',
    'VarianceThresholdDF', 
    'RFEFeatureSelector',
    'create_feature_selection_pipeline'
]
