#!/usr/bin/env python
"""
Test script to verify sklearn pipeline consistency.

This script validates that:
1. Feature selection pipeline behaves consistently between fit/transform
2. Model pipelines preserve preprocessing steps (like StandardScaler)
3. Serialization/deserialization works correctly
4. Training/prediction behavior is consistent
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.utils.estimator_checks import check_estimator

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config.config import get_config, Config, FeatureSelectionConfig
from src.data.data_loader import DataLoader
from src.features.feature_transformers import (
    CorrelationThreshold,
    VarianceThresholdDF,
    RFEFeatureSelector,
    create_feature_selection_pipeline
)
from src.features.feature_selector import FeatureSelectionPipeline
from src.models.ensemble_model import ModelFactory, HyperparameterOptimizer
from src.models.har_classifier import HARClassifier


def test_feature_transformer_consistency():
    """Test that feature transformers follow sklearn API conventions."""
    print("=" * 60)
    print("TEST 1: Feature Transformer Consistency Checks")
    print("=" * 60)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame({
        'feat1': np.random.randn(100),
        'feat2': np.random.randn(100) * 2,
        'feat3': np.random.randn(100) + np.random.randn(100) * 0.1,  # Correlated with feat1
        'feat4': np.random.randn(100),
        'feat5': np.zeros(100) + 0.001,  # Low variance
    })
    y = np.random.randint(0, 2, 100)
    
    # Test CorrelationThreshold
    print("\nTesting CorrelationThreshold...")
    ct = CorrelationThreshold(threshold=0.8)
    ct.fit(X, y)
    X_transformed = ct.transform(X)
    assert hasattr(ct, 'correlated_features_'), "Missing trailing underscore for fitted attribute!"
    assert X_transformed.shape[1] <= X.shape[1], "Transformer should remove features!"
    print(f"  CorrelationThreshold passed! Removed {len(ct.correlated_features_)} features")
    
    # Test VarianceThresholdDF
    print("\nTesting VarianceThresholdDF...")
    vt = VarianceThresholdDF(threshold=0.01)
    vt.fit(X, y)
    X_transformed = vt.transform(X)
    assert hasattr(vt, 'feature_names_out_'), "Missing trailing underscore for fitted attribute!"
    print(f"  VarianceThresholdDF passed! Selected {len(vt.feature_names_out_)} features")
    
    # Test RFEFeatureSelector
    print("\nTesting RFEFeatureSelector...")
    rfe = RFEFeatureSelector(n_features=2, random_state=42)
    rfe.fit(X, y)
    X_transformed = rfe.transform(X)
    assert hasattr(rfe, 'feature_names_out_'), "Missing trailing underscore for fitted attribute!"
    assert X_transformed.shape[1] == 2, "RFE should select exactly 2 features!"
    print(f"  RFEFeatureSelector passed! Selected {len(rfe.feature_names_out_)} features")
    
    # Test full pipeline
    print("\nTesting Feature Selection Pipeline...")
    config = FeatureSelectionConfig(
        correlation_threshold=0.8,
        variance_threshold=0.01,
        rfe_n_features=2,
        rfe_random_state=42
    )
    pipeline = create_feature_selection_pipeline(config)
    pipeline.fit(X, y)
    X_pipeline_transformed = pipeline.transform(X)
    
    # Verify pipeline can be serialized
    import joblib
    import io
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    buffer.seek(0)
    pipeline_loaded = joblib.load(buffer)
    X_loaded_transformed = pipeline_loaded.transform(X)
    
    # Check consistency
    np.testing.assert_array_almost_equal(
        X_pipeline_transformed.values if isinstance(X_pipeline_transformed, pd.DataFrame) else X_pipeline_transformed,
        X_loaded_transformed.values if isinstance(X_loaded_transformed, pd.DataFrame) else X_loaded_transformed,
        err_msg="Pipeline serialization changed behavior!"
    )
    print("  Full Feature Selection Pipeline passed (serialization consistent)!")
    
    print("\n✓ All feature transformer tests PASSED!")


def test_model_pipeline_consistency():
    """Test that model pipelines preserve preprocessing steps."""
    print("\n" + "=" * 60)
    print("TEST 2: Model Pipeline Consistency Checks")
    print("=" * 60)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(50, 10), columns=[f'feat{i}' for i in range(10)])
    y = np.random.randint(0, 3, 50)
    
    print("\nTesting ModelFactory.create_pipeline with scaling...")
    
    # Create SVC pipeline (needs scaling)
    svc_pipeline, needs_scaling = ModelFactory.create_base_estimator('svc', random_state=42)
    assert needs_scaling == True, "SVC should need scaling!"
    assert 'scaler' in svc_pipeline.named_steps, "Pipeline should have a scaler step!"
    
    # Fit and predict
    svc_pipeline.fit(X, y)
    y_pred1 = svc_pipeline.predict(X)
    
    # Verify that scaler is actually being used by checking if manual scaling gives same result
    scaler = svc_pipeline.named_steps['scaler']
    X_scaled = scaler.transform(X)
    y_pred_manual = svc_pipeline.named_steps['classifier'].predict(X_scaled)
    
    np.testing.assert_array_equal(
        y_pred1,
        y_pred_manual,
        "Pipeline prediction differs from manual scaled prediction!"
    )
    print("  SVC Pipeline with StandardScaler passed (consistent scaling)!")
    
    # Test serialization of pipeline
    import joblib
    import io
    buffer = io.BytesIO()
    joblib.dump(svc_pipeline, buffer)
    buffer.seek(0)
    loaded_pipeline = joblib.load(buffer)
    y_pred_loaded = loaded_pipeline.predict(X)
    
    np.testing.assert_array_equal(
        y_pred1,
        y_pred_loaded,
        "Serialized pipeline prediction differs!"
    )
    print("  Pipeline serialization/deserialization passed!")
    
    print("\n✓ All model pipeline tests PASSED!")


def test_hyperparameter_optimizer_consistency():
    """Test that HyperparameterOptimizer preserves complete pipelines."""
    print("\n" + "=" * 60)
    print("TEST 3: Hyperparameter Optimizer Consistency")
    print("=" * 60)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(30, 10), columns=[f'feat{i}' for i in range(10)])
    y = np.random.randint(0, 3, 30)
    
    from config.config import ModelConfig
    config = ModelConfig(
        n_iter=2,
        cv_folds=2,
        verbose=0,
        svc_param_grid={'classifier__C': [0.1, 1]}
    )
    
    optimizer = HyperparameterOptimizer(config)
    
    # Optimize only SVC for quick test
    svc_pipeline, _ = ModelFactory.create_base_estimator('svc')
    search = optimizer.optimize_model('svc', svc_pipeline, config.svc_param_grid)
    search.fit(X, y)
    
    best_pipeline = search.best_estimator_
    
    # Verify pipeline structure is preserved
    assert 'scaler' in best_pipeline.named_steps, "Best pipeline should have scaler!"
    assert 'classifier' in best_pipeline.named_steps, "Best pipeline should have classifier!"
    
    # Predict with best pipeline
    y_pred = best_pipeline.predict(X)
    assert len(y_pred) == len(X), "Prediction length mismatch!"
    
    print("\n✓ Hyperparameter Optimizer tests PASSED!")


def test_har_classifier():
    """Test the unified HARClassifier interface."""
    print("\n" + "=" * 60)
    print("TEST 4: HARClassifier Interface")
    print("=" * 60)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(40, 15), columns=[f'feat{i}' for i in range(15)])
    y = np.random.randint(0, 3, 40)
    
    config = get_config()
    config.feature_selection.rfe_n_features = 5
    config.model.n_iter = 2
    config.model.cv_folds = 2
    config.model.verbose = 0
    
    classifier = HARClassifier(config)
    
    # Test fit
    print("\nFitting HARClassifier (this may take a minute)...")
    classifier.fit(X, y)
    
    assert classifier.is_fitted, "Classifier should be fitted!"
    assert classifier.classes_ is not None, "classes_ attribute should be set!"
    
    # Test predict
    y_pred = classifier.predict(X)
    assert len(y_pred) == len(X), "Prediction length mismatch!"
    
    # Test predict_proba
    y_proba = classifier.predict_proba(X)
    assert y_proba.shape == (len(X), len(classifier.classes_)), "Probability shape mismatch!"
    
    # Test serialization
    print("\nTesting HARClassifier serialization...")
    model_data = {
        'classifier': classifier,
        'feature_pipeline': classifier.feature_pipeline
    }
    
    serialized = pickle.dumps(model_data)
    loaded_data = pickle.loads(serialized)
    loaded_classifier = loaded_data['classifier']
    
    y_pred_loaded = loaded_classifier.predict(X)
    np.testing.assert_array_equal(
        y_pred,
        y_pred_loaded,
        "Serialized classifier prediction differs!"
    )
    print("  HARClassifier serialization passed!")
    
    print("\n✓ HARClassifier tests PASSED!")


def test_complete_flow_consistency():
    """Test complete flow for consistency."""
    print("\n" + "=" * 60)
    print("TEST 5: Complete Flow Consistency")
    print("=" * 60)
    
    # Check if data exists
    data_path = 'data/train.csv'
    if not os.path.exists(data_path):
        print(f"  Data file {data_path} not found. Skipping complete flow test.")
        print("  To run full test, place train.csv and test.csv in data/ directory")
        return
    
    print("\nLoading sample data for consistency check...")
    config = get_config()
    config.data.train_data_path = data_path
    
    loader = DataLoader(config.data)
    data = pd.read_csv(data_path, nrows=100)
    
    # Use fewer features for quick test
    X = data.drop([config.data.target_column, config.data.subject_column], axis=1).iloc[:, :30]
    y = data[config.data.target_column]
    
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    print(f"  Loaded data shape: {X.shape}")
    
    # Test FeatureSelectionPipeline (wrapper vs native sklearn)
    print("\nComparing FeatureSelectionPipeline wrapper with native sklearn pipeline...")
    config.feature_selection.correlation_threshold = 0.9
    config.feature_selection.rfe_n_features = 10
    
    # Wrapper
    wrapper_pipeline = FeatureSelectionPipeline(config.feature_selection)
    X_wrapper = wrapper_pipeline.fit_transform(X, y_encoded)
    
    # Native
    native_pipeline = create_feature_selection_pipeline(config.feature_selection)
    X_native = native_pipeline.fit_transform(X, y_encoded)
    
    # Convert to same format for comparison
    if isinstance(X_wrapper, pd.DataFrame):
        X_wrapper = X_wrapper.values
    if isinstance(X_native, pd.DataFrame):
        X_native = X_native.values
    
    # Check feature count
    print(f"  Wrapper selected features: {X_wrapper.shape[1]}")
    print(f"  Native selected features: {X_native.shape[1]}")
    
    # The selected feature order might differ but should be same count
    assert X_wrapper.shape[1] == X_native.shape[1], "Feature count mismatch between pipelines!"
    print("  FeatureSelectionPipeline wrapper consistency passed!")
    
    print("\n✓ Complete Flow tests PASSED!")


def main():
    """Run all consistency tests."""
    print("\n" + "#" * 70)
    print("SKLEARN PIPELINE CONSISTENCY TEST SUITE")
    print("#" * 70)
    
    try:
        test_feature_transformer_consistency()
        test_model_pipeline_consistency()
        test_hyperparameter_optimizer_consistency()
        test_har_classifier()
        test_complete_flow_consistency()
        
        print("\n" + "#" * 70)
        print("ALL TESTS PASSED! ✓")
        print("#" * 70)
        return 0
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
