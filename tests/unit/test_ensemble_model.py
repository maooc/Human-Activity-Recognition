"""
Unit tests for model training and prediction module.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.ensemble_model import ModelFactory, HyperparameterOptimizer, EnsembleModel
from config.config import ModelConfig
from tests.fixtures.dummy_data import create_synthetic_features_and_labels


class TestModelFactory:
    """Test cases for ModelFactory."""
    
    def test_create_xgboost(self):
        """Test XGBoost model creation."""
        model = ModelFactory.create_xgboost(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
        assert model.random_state == 42
    
    def test_create_svc(self):
        """Test SVM classifier creation."""
        model = ModelFactory.create_svc(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
        assert model.probability == True
    
    def test_create_logistic_regression(self):
        """Test Logistic Regression creation."""
        model = ModelFactory.create_logistic_regression(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_random_forest(self):
        """Test Random Forest creation."""
        model = ModelFactory.create_random_forest(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_pipeline_without_scaling(self):
        """Test pipeline creation without scaling."""
        model = ModelFactory.create_logistic_regression()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=False)
        
        assert pipeline is not None
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')
        # Should have classifier step
        assert 'classifier' in pipeline.named_steps
    
    def test_create_pipeline_with_scaling(self):
        """Test pipeline creation with scaling."""
        model = ModelFactory.create_svc()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=True)
        
        assert pipeline is not None
        assert 'scaler' in pipeline.named_steps
        assert 'classifier' in pipeline.named_steps


class TestHyperparameterOptimizer:
    """Test cases for HyperparameterOptimizer."""
    
    @pytest.fixture
    def optimizer(self):
        """Create a HyperparameterOptimizer instance with minimal config."""
        config = ModelConfig(
            n_iter=2,  # Minimal iterations for fast testing
            cv_folds=2,  # Minimal CV for fast testing
            scoring='accuracy',
            n_jobs=1,
            verbose=0,
            search_random_state=42,
            xgb_param_grid={'classifier__n_estimators': [10, 20]},
            svc_param_grid={'classifier__C': [0.1, 1]},
            lr_param_grid={'classifier__C': [0.1, 1]},
            rf_param_grid={'classifier__n_estimators': [10, 20]},
        )
        return HyperparameterOptimizer(config)
    
    def test_optimizer_initialization(self, optimizer):
        """Test optimizer initialization."""
        assert optimizer.best_models == {}
        assert optimizer.best_params == {}
        assert optimizer.best_scores == {}
    
    def test_optimize_model_returns_search_object(self, optimizer):
        """Test that optimize_model returns a RandomizedSearchCV object."""
        from sklearn.model_selection import RandomizedSearchCV
        
        X, y = create_synthetic_features_and_labels(n_samples=50, n_features=20, n_classes=3)
        model = ModelFactory.create_random_forest(random_state=42)
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=False)
        param_grid = {'classifier__n_estimators': [10, 20]}
        
        search = optimizer.optimize_model('rf', pipeline, param_grid)
        
        assert isinstance(search, RandomizedSearchCV)
    
    def test_optimize_all_models(self, optimizer):
        """Test optimization of all models."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=20, n_classes=3)
        
        optimized_searches = optimizer.optimize_all_models(X, y)
        
        # Should have results for all 4 models
        assert 'xgb' in optimized_searches
        assert 'svc' in optimized_searches
        assert 'lr' in optimized_searches
        assert 'rf' in optimized_searches
        
        # Should have best scores
        assert len(optimizer.best_scores) == 4
        assert len(optimizer.best_params) == 4
    
    def test_get_best_models(self, optimizer):
        """Test getting best models after optimization."""
        X, y = create_synthetic_features_and_labels(n_samples=100, n_features=20, n_classes=3)
        
        optimizer.optimize_all_models(X, y)
        best_models = optimizer.get_best_models()
        
        assert 'xgb' in best_models
        assert 'svc' in best_models
        assert 'lr' in best_models
        assert 'rf' in best_models
        
        # All models should be fitted (have best params set)
        for name, model in best_models.items():
            assert model is not None


class TestEnsembleModel:
    """Test cases for EnsembleModel."""
    
    @pytest.fixture
    def ensemble_config(self):
        """Create a ModelConfig for testing."""
        return ModelConfig(
            n_iter=2,
            cv_folds=2,
            scoring='accuracy',
            n_jobs=1,
            verbose=0,
            search_random_state=42,
            xgb_param_grid={'classifier__n_estimators': [10]},
            svc_param_grid={'classifier__C': [0.1]},
            lr_param_grid={'classifier__C': [0.1]},
            rf_param_grid={'classifier__n_estimators': [10]},
            voting_weights=[1, 1, 1, 1],
            voting_type='soft'
        )
    
    @pytest.fixture
    def ensemble(self, ensemble_config):
        """Create an EnsembleModel instance."""
        return EnsembleModel(ensemble_config)
    
    @pytest.fixture
    def small_dataset(self):
        """Create a small synthetic dataset for testing."""
        return create_synthetic_features_and_labels(n_samples=100, n_features=20, n_classes=3, random_state=42)
    
    def test_ensemble_initialization(self, ensemble):
        """Test ensemble model initialization."""
        assert ensemble.voting_classifier is None
        assert not ensemble.is_fitted
        assert ensemble.optimizer is not None
    
    def test_train_returns_ensemble(self, ensemble, small_dataset):
        """Test that train returns the ensemble model."""
        X, y = small_dataset
        
        result = ensemble.train(X, y)
        
        assert result is ensemble
        assert ensemble.is_fitted
        assert ensemble.voting_classifier is not None
    
    def test_train_creates_voting_classifier(self, ensemble, small_dataset):
        """Test that train creates a voting classifier."""
        from sklearn.ensemble import VotingClassifier
        
        X, y = small_dataset
        ensemble.train(X, y)
        
        assert isinstance(ensemble.voting_classifier, VotingClassifier)
        # Should have 4 estimators
        assert len(ensemble.voting_classifier.estimators) == 4
    
    def test_predict_before_train_raises_error(self, ensemble, small_dataset):
        """Test that predict raises error if model not trained."""
        X, _ = small_dataset
        
        with pytest.raises(ValueError, match="trained"):
            ensemble.predict(X)
    
    def test_predict_returns_correct_shape(self, ensemble, small_dataset):
        """Test that predict returns array with correct shape."""
        X_train, y_train = small_dataset
        X_test, _ = create_synthetic_features_and_labels(n_samples=30, n_features=20, n_classes=3, random_state=999)
        
        ensemble.train(X_train, y_train)
        predictions = ensemble.predict(X_test)
        
        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (30,)
    
    def test_predict_returns_valid_labels(self, ensemble, small_dataset):
        """Test that predict returns valid class labels."""
        X_train, y_train = small_dataset
        X_test, _ = create_synthetic_features_and_labels(n_samples=30, n_features=20, n_classes=3, random_state=999)
        
        ensemble.train(X_train, y_train)
        predictions = ensemble.predict(X_test)
        
        # All predictions should be valid class indices (0, 1, or 2)
        assert np.all(predictions >= 0)
        assert np.all(predictions < 3)
        assert predictions.dtype in [np.int32, np.int64]
    
    def test_evaluate_returns_results_dict(self, ensemble, small_dataset):
        """Test that evaluate returns a results dictionary."""
        X_train, y_train = small_dataset
        X_test, y_test = create_synthetic_features_and_labels(n_samples=30, n_features=20, n_classes=3, random_state=999)
        
        ensemble.train(X_train, y_train)
        results = ensemble.evaluate(X_test, y_test)
        
        assert isinstance(results, dict)
        assert 'accuracy' in results
        assert 'predictions' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results
    
    def test_evaluate_accuracy_in_valid_range(self, ensemble, small_dataset):
        """Test that accuracy is in valid range [0, 1]."""
        X_train, y_train = small_dataset
        X_test, y_test = create_synthetic_features_and_labels(n_samples=30, n_features=20, n_classes=3, random_state=999)
        
        ensemble.train(X_train, y_train)
        results = ensemble.evaluate(X_test, y_test)
        
        assert 0 <= results['accuracy'] <= 1
    
    def test_get_model_scores_after_training(self, ensemble, small_dataset):
        """Test getting model scores after training."""
        X, y = small_dataset
        
        ensemble.train(X, y)
        scores = ensemble.get_model_scores()
        
        assert isinstance(scores, dict)
        assert 'xgb' in scores
        assert 'svc' in scores
        assert 'lr' in scores
        assert 'rf' in scores
        
        # All scores should be between 0 and 1
        for score in scores.values():
            assert 0 <= score <= 1
    
    def test_get_model_params_after_training(self, ensemble, small_dataset):
        """Test getting model params after training."""
        X, y = small_dataset
        
        ensemble.train(X, y)
        params = ensemble.get_model_params()
        
        assert isinstance(params, dict)
        assert 'xgb' in params
        assert 'svc' in params
        assert 'lr' in params
        assert 'rf' in params
        
        # Each model should have some parameters
        for model_params in params.values():
            assert isinstance(model_params, dict)
    
    def test_ensemble_consistency(self, ensemble_config, small_dataset):
        """Test that ensemble produces consistent results with same random state."""
        X_train, y_train = small_dataset
        X_test, _ = create_synthetic_features_and_labels(n_samples=20, n_features=20, n_classes=3, random_state=999)
        
        # Train two ensembles with same config
        ensemble1 = EnsembleModel(ensemble_config)
        ensemble1.train(X_train, y_train)
        preds1 = ensemble1.predict(X_test)
        
        ensemble2 = EnsembleModel(ensemble_config)
        ensemble2.train(X_train, y_train)
        preds2 = ensemble2.predict(X_test)
        
        # Predictions should be identical
        np.testing.assert_array_equal(preds1, preds2)
    
    def test_small_batch_prediction(self, ensemble, small_dataset):
        """Test prediction on small batch sizes."""
        X_train, y_train = small_dataset
        
        ensemble.train(X_train, y_train)
        
        # Test with single sample
        X_single = X_train.iloc[:1]
        pred_single = ensemble.predict(X_single)
        assert pred_single.shape == (1,)
        
        # Test with small batch
        X_small = X_train.iloc[:5]
        pred_small = ensemble.predict(X_small)
        assert pred_small.shape == (5,)
