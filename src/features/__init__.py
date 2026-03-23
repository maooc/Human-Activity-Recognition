"""
Feature selection modules for Human Activity Recognition.
"""

from .feature_selector import (
    FeatureSelector,
    CorrelationSelector as OriginalCorrelationSelector,
    VarianceSelector as OriginalVarianceSelector,
    RFESelector as OriginalRFESelector,
    FeatureSelectionPipeline as OriginalFeatureSelectionPipeline
)

__all__ = [
    'FeatureSelector',
    'OriginalCorrelationSelector',
    'OriginalVarianceSelector',
    'OriginalRFESelector',
    'OriginalFeatureSelectionPipeline',
]
