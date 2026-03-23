"""
Unit tests for the unified sklearn-compatible pipeline in main.py

These tests verify that the new implementation:
1. Uses sklearn-compatible feature selectors
2. Properly handles scalers in model pipelines
3. Maintains consistency between training and prediction
4. Can be serialized and deserialized correctly
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
import pickle
import tempfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import (
    CorrelationSelector,
    VarianceSelector,
    RFESelector,
    SklearnCompatibleEnsemble,
    HARPipeline
)
from config.config import ModelConfig


def generate_test_data(n_samples=200, n_features=100, n_classes=6, random_state=42):
    """Generate synthetic test data similar to HAR dataset."""
    n_informative = min(20, n_features // 3)
    n_redundant = min(30, n_features // 3)
    
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0,
        n_classes=n_classes,
        random_state=random_state
    )
    
    feature_names = [f"feature_{i}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    return X_df, y


def test_correlation_selector():
    """Test CorrelationSelector is sklearn compatible."""
    print("\n" + "-" * 50)
    print("Testing CorrelationSelector (sklearn compatible)")
    print("-" * 50)
    
    X, y = generate_test_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    selector = CorrelationSelector(threshold=0.8)
    
    # Test sklearn interface
    assert hasattr(selector, 'fit'), "Should have fit method"
    assert hasattr(selector, 'transform'), "Should have transform method"
    
    selector.fit(X_train)
    assert selector.features_to_drop_ is not None
    
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    assert list(X_train_selected.columns) == list(X_test_selected.columns)
    print(f"  Shape: {X_train.shape} -> {X_train_selected.shape}")
    print("  ✓ CorrelationSelector is sklearn compatible")


def test_variance_selector():
    """Test VarianceSelector is sklearn compatible."""
    print("\n" + "-" * 50)
    print("Testing VarianceSelector (sklearn compatible)")
    print("-" * 50)
    
    X, y = generate_test_data()
    X['low_var'] = np.ones(len(X))
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    selector = VarianceSelector(threshold=0.01)
    
    assert hasattr(selector, 'fit'), "Should have fit method"
    assert hasattr(selector, 'transform'), "Should have transform method"
    
    selector.fit(X_train)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    assert 'low_var' not in X_train_selected.columns
    assert list(X_train_selected.columns) == list(X_test_selected.columns)
    print(f"  Shape: {X_train.shape} -> {X_train_selected.shape}")
    print("  ✓ VarianceSelector is sklearn compatible")


def test_rfe_selector():
    """Test RFESelector is sklearn compatible."""
    print("\n" + "-" * 50)
    print("Testing RFESelector (sklearn compatible)")
    print("-" * 50)
    
    X, y = generate_test_data(n_samples=100, n_features=30)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    selector = RFESelector(n_features=10, random_state=42)
    
    assert hasattr(selector, 'fit'), "Should have fit method"
    assert hasattr(selector, 'transform'), "Should have transform method"
    
    selector.fit(X_train, y_train)
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    
    assert X_train_selected.shape[1] == 10
    assert list(X_train_selected.columns) == list(X_test_selected.columns)
    print(f"  Shape: {X_train.shape} -> {X_train_selected.shape}")
    print("  ✓ RFESelector is sklearn compatible")


def test_feature_selection_pipeline():
    """Test that feature selectors work in sklearn Pipeline."""
    print("\n" + "-" * 50)
    print("Testing Feature Selection in sklearn Pipeline")
    print("-" * 50)
    
    X, y = generate_test_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create sklearn Pipeline
    pipeline = Pipeline([
        ('correlation', CorrelationSelector(threshold=0.8)),
        ('variance', VarianceSelector(threshold=0.01)),
        ('rfe', RFESelector(n_features=15, random_state=42))
    ])
    
    # Fit and transform
    X_train_selected = pipeline.fit_transform(X_train, y_train)
    X_test_selected = pipeline.transform(X_test)
    
    assert X_train_selected.shape[1] == 15
    assert list(X_train_selected.columns) == list(X_test_selected.columns)
    print(f"  Train shape: {X_train.shape} -> {X_train_selected.shape}")
    print(f"  Test shape: {X_test.shape} -> {X_test_selected.shape}")
    print("  ✓ Feature selectors work in sklearn Pipeline")


def test_ensemble_scaler_handling():
    """Test that ensemble properly handles scalers."""
    print("\n" + "-" * 50)
    print("Testing Ensemble Scaler Handling")
    print("-" * 50)
    
    X, y = generate_test_data(n_samples=150, n_features=30)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    config = ModelConfig()
    config.n_iter = 2
    config.cv_folds = 2
    config.verbose = 0
    
    ensemble = SklearnCompatibleEnsemble(config, verbose=False)
    ensemble.fit(X_train, y_train)
    
    # Check that each base model has proper pipeline
    for name, estimator in ensemble.voting_classifier_.estimators:
        assert isinstance(estimator, Pipeline), f"{name} should be a Pipeline"
        steps = [s[0] for s in estimator.steps]
        
        if name in ['svc', 'lr']:
            assert 'scaler' in steps, f"{name} should have scaler"
            assert 'classifier' in steps, f"{name} should have classifier"
            print(f"  {name.upper()}: {' -> '.join(steps)} ✓")
        else:
            print(f"  {name.upper()}: {' -> '.join(steps)} ✓")
    
    # Test predictions
    predictions = ensemble.predict(X_test)
    assert len(predictions) == len(y_test)
    print(f"  Predictions work correctly")
    print("  ✓ Ensemble properly handles scalers")


def test_serialization_consistency():
    """Test that pipeline can be serialized and produces same predictions."""
    print("\n" + "-" * 50)
    print("Testing Serialization Consistency")
    print("-" * 50)
    
    X, y = generate_test_data(n_samples=100, n_features=30)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Create and fit feature pipeline
    feature_pipeline = Pipeline([
        ('correlation', CorrelationSelector(threshold=0.8)),
        ('variance', VarianceSelector(threshold=0.01)),
        ('rfe', RFESelector(n_features=10, random_state=42))
    ])
    
    X_train_selected = feature_pipeline.fit_transform(X_train, y_train)
    
    # Create and fit ensemble
    config = ModelConfig()
    config.n_iter = 2
    config.cv_folds = 2
    config.verbose = 0
    
    ensemble = SklearnCompatibleEnsemble(config, verbose=False)
    ensemble.fit(X_train_selected, y_train)
    
    # Get predictions before saving
    X_test_selected = feature_pipeline.transform(X_test)
    predictions_before = ensemble.predict(X_test_selected)
    
    # Serialize
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
        temp_path = f.name
        pickle.dump({
            'feature_pipeline': feature_pipeline,
            'ensemble_model': ensemble
        }, f)
    
    try:
        # Deserialize
        with open(temp_path, 'rb') as f:
            saved_data = pickle.load(f)
        
        loaded_feature_pipeline = saved_data['feature_pipeline']
        loaded_ensemble = saved_data['ensemble_model']
        
        # Get predictions after loading
        X_test_selected_loaded = loaded_feature_pipeline.transform(X_test)
        predictions_after = loaded_ensemble.predict(X_test_selected_loaded)
        
        # Verify predictions match
        assert np.array_equal(predictions_before, predictions_after), "Predictions should match"
        print(f"  Predictions match: {np.array_equal(predictions_before, predictions_after)}")
        print("  ✓ Serialization works correctly")
        
    finally:
        os.unlink(temp_path)


def test_cross_validation_compatibility():
    """Test that ensemble works with sklearn cross-validation."""
    print("\n" + "-" * 50)
    print("Testing Cross-Validation Compatibility")
    print("-" * 50)
    
    X, y = generate_test_data(n_samples=100, n_features=30)
    
    # Create feature pipeline
    feature_pipeline = Pipeline([
        ('correlation', CorrelationSelector(threshold=0.8)),
        ('variance', VarianceSelector(threshold=0.01)),
        ('rfe', RFESelector(n_features=10, random_state=42))
    ])
    
    X_selected = feature_pipeline.fit_transform(X, y)
    
    # Create ensemble
    config = ModelConfig()
    config.n_iter = 2
    config.cv_folds = 2
    config.verbose = 0
    
    ensemble = SklearnCompatibleEnsemble(config, verbose=False)
    
    # Test cross-validation
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = cross_val_score(ensemble, X_selected, y, cv=cv, scoring='accuracy')
    
    assert len(scores) == 3
    assert all(0 <= s <= 1 for s in scores)
    print(f"  CV scores: {scores}")
    print(f"  Mean accuracy: {scores.mean():.4f}")
    print("  ✓ Cross-validation compatibility works")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Unified Pipeline Component Tests")
    print("=" * 60)
    
    tests = [
        test_correlation_selector,
        test_variance_selector,
        test_rfe_selector,
        test_feature_selection_pipeline,
        test_ensemble_scaler_handling,
        test_serialization_consistency,
        test_cross_validation_compatibility,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n  ✗ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
