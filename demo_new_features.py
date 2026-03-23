#!/usr/bin/env python
"""
Demo script showcasing the sklearn consistency improvements.

This script demonstrates the key enhancements made during this iteration:
1. Sklearn-compatible feature transformers
2. Pipeline preservation (no train/serving skew)
3. Unified HARClassifier interface
4. Proper serialization support
"""
import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import cross_val_score

# Import new features
from config.config import get_config
from src.features import (
    CorrelationThreshold,
    VarianceThresholdDF,
    RFEFeatureSelector,
    create_feature_selection_pipeline
)
from src.models import HARClassifier, ModelFactory


def demo_sklearn_compatible_transformers():
    """Demo showing sklearn-compatible feature transformers."""
    print("=" * 70)
    print("DEMO 1: Sklearn Compatible Feature Transformers")
    print("=" * 70)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame({
        'feat1': np.random.randn(50),
        'feat2': np.random.randn(50) * 2,
        'feat3': np.random.randn(50) + np.random.randn(50) * 0.05,  # Highly correlated with feat1
        'feat4': np.random.randn(50),
        'feat5': np.zeros(50) + 0.001,  # Low variance
    })
    y = np.random.randint(0, 3, 50)
    
    # Each transformer follows sklearn API (fit/transform/get_feature_names_out)
    ct = CorrelationThreshold(threshold=0.9)
    X_ct = ct.fit_transform(X, y)
    print(f"CorrelationThreshold identified {len(ct.correlated_features_)} correlated features")
    print(f"Output features: {ct.get_feature_names_out(X.columns)}")
    print()
    
    # Can be used in GridSearchCV/RandomizedSearchCV!
    from sklearn.model_selection import GridSearchCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    
    pipeline = Pipeline([
        ('correlation', CorrelationThreshold()),
        ('variance', VarianceThresholdDF()),
        ('classifier', LogisticRegression())
    ])
    
    params = {
        'correlation__threshold': [0.7, 0.8, 0.9],
        'variance__threshold': [0.01, 0.05]
    }
    
    print("Feature transformers support hyperparameter tuning via GridSearchCV!")
    print(f"Pipeline parameter keys: {list(pipeline.get_params().keys())[:8]}...")
    print("✓ Sklearn API compatible feature transformers")


def demo_pipeline_preservation():
    """Demo showing complete pipeline preservation (critical for consistency)."""
    print("\n" + "=" * 70)
    print("DEMO 2: Pipeline Preservation (No Train/Serving Skew)")
    print("=" * 70)
    
    # Create sample data with different scales
    np.random.seed(42)
    X = pd.DataFrame({
        'feat1': np.random.randn(50) * 100,  # Large scale
        'feat2': np.random.randn(50),         # Normal scale
        'feat3': np.random.randn(50) * 0.01,  # Small scale
    })
    y = np.random.randint(0, 3, 50)
    
    # Create SVC pipeline (includes StandardScaler!)
    svc_pipeline, needs_scaling = ModelFactory.create_base_estimator('svc')
    print(f"SVC needs scaling: {needs_scaling}")
    print(f"Pipeline steps: {list(svc_pipeline.named_steps.keys())}")
    
    # Fit and predict - scaling happens AUTOMATICALLY and CONSISTENTLY
    svc_pipeline.fit(X, y)
    y_pred = svc_pipeline.predict(X)
    
    # The pipeline preserves ALL steps including preprocessing
    # When serialized and deployed, scaling works exactly the same
    import io
    import joblib
    buffer = io.BytesIO()
    joblib.dump(svc_pipeline, buffer)
    buffer.seek(0)
    loaded_pipeline = joblib.load(buffer)
    
    y_pred_loaded = loaded_pipeline.predict(X)
    assert np.array_equal(y_pred, y_pred_loaded), "Pipeline serialization changed behavior!"
    
    print("✓ Complete pipeline preservation (scaling included!)")
    print("✓ Consistent preprocessing at training AND prediction")
    print("✓ Safe serialization for deployment")


def demo_unified_har_classifier():
    """Demo showing unified HARClassifier interface."""
    print("\n" + "=" * 70)
    print("DEMO 3: Unified HARClassifier Interface")
    print("=" * 70)
    
    # Create sample data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(40, 20), columns=[f'feat{i}' for i in range(20)])
    y = np.random.randint(0, 3, 40)
    
    config = get_config()
    config.feature_selection.rfe_n_features = 5
    config.model.n_iter = 2
    config.model.cv_folds = 2
    config.model.verbose = 0
    
    # Unified interface - single fit/predict
    classifier = HARClassifier(config)
    classifier.fit(X, y)
    
    # Simple prediction interface
    y_pred = classifier.predict(X)
    y_proba = classifier.predict_proba(X)
    
    print(f"✓ HARClassifier fit/predict interface")
    print(f"✓ Predictions shape: {y_pred.shape}")
    print(f"✓ Probabilities shape: {y_proba.shape}")
    
    # Access selected features
    selected_features = classifier.get_feature_names_out()
    print(f"✓ Selected features: {selected_features[:5]}...")
    
    # Access individual model scores
    model_scores = classifier.get_model_scores()
    print("\nModel cross-validation scores:")
    for name, score in model_scores.items():
        print(f"  {name.upper()}: {score:.4f}")
    
    # Full serialization support
    model_data = pickle.dumps(classifier)
    loaded_classifier = pickle.loads(model_data)
    y_pred_loaded = loaded_classifier.predict(X)
    
    assert np.array_equal(y_pred, y_pred_loaded), "Classifier serialization changed behavior!"
    print("\n✓ Full end-to-end serialization support")


def main():
    """Run all demos."""
    print("\n" + "#" * 70)
    print("SKLEARN CONSISTENCY ENHANCEMENTS - DEMO")
    print("#" * 70)
    print("\nThis demo showcases the key improvements made in this iteration:")
    print("1. Sklearn-compatible feature transformers")
    print("2. Pipeline preservation - eliminating train/serving skew")
    print("3. Unified HARClassifier interface")
    
    demo_sklearn_compatible_transformers()
    demo_pipeline_preservation()
    demo_unified_har_classifier()
    
    print("\n" + "#" * 70)
    print("ALL DEMOS COMPLETED SUCCESSFULLY!")
    print("#" * 70)
    
    print("\nSummary of sklearn consistency improvements:")
    print("-" * 50)
    print("✓ FeatureSelectionPipeline now uses native sklearn Pipeline internally")
    print("✓ Model pipelines preserve ALL steps (including StandardScaler)")
    print("✓ No parameter prefix stripping - sklearn's native behavior preserved")
    print("✓ VotingClassifier uses complete pipelines as estimators")
    print("✓ Unified HARClassifier with sklearn BaseEstimator interface")
    print("✓ Full serialization support for safe deployment")
    print("✓ Training and prediction now use the EXACT same pipeline")


if __name__ == "__main__":
    main()
