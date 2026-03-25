"""
Unit tests for ensemble_model module.
"""
import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import VotingClassifier

from src.models.ensemble_model import ModelFactory, HyperparameterOptimizer, EnsembleModel
from config.config import ModelConfig


class TestModelFactory:
    """Test suite for ModelFactory class."""
    
    def test_create_xgboost(self):
        """Test XGBoost model creation."""
        model = ModelFactory.create_xgboost(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_svc(self):
        """Test SVC model creation."""
        model = ModelFactory.create_svc(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_logistic_regression(self):
        """Test Logistic Regression model creation."""
        model = ModelFactory.create_logistic_regression(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_random_forest(self):
        """Test Random Forest model creation."""
        model = ModelFactory.create_random_forest(random_state=42)
        
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
    
    def test_create_pipeline_with_scaling(self):
        """Test pipeline creation with scaling."""
        model = ModelFactory.create_logistic_regression()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=True)
        
        assert pipeline is not None
        assert len(pipeline.steps) == 2
        assert pipeline.steps[0][0] == 'scaler'
    
    def test_create_pipeline_without_scaling(self):
        """Test pipeline creation without scaling."""
        model = ModelFactory.create_random_forest()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=False)
        
        assert pipeline is not None
        assert len(pipeline.steps) == 1


class TestHyperparameterOptimizer:
    """Test suite for HyperparameterOptimizer class."""
    
    def test_initialization(self, minimal_model_config):
        """Test optimizer initialization."""
        optimizer = HyperparameterOptimizer(minimal_model_config)
        
        assert optimizer.config == minimal_model_config
        assert optimizer.best_models == {}
        assert optimizer.best_params == {}
        assert optimizer.best_scores == {}
    
    def test_optimize_all_models(self, synthetic_features_labels, minimal_model_config):
        """Test optimization of all models."""
        X, y = synthetic_features_labels
        
        optimizer = HyperparameterOptimizer(minimal_model_config)
        optimized_searches = optimizer.optimize_all_models(X, y)
        
        assert 'xgb' in optimized_searches
        assert 'svc' in optimized_searches
        assert 'lr' in optimized_searches
        assert 'rf' in optimized_searches
    
    def test_get_best_models(self, synthetic_features_labels, minimal_model_config):
        """Test getting best models after optimization."""
        X, y = synthetic_features_labels
        
        optimizer = HyperparameterOptimizer(minimal_model_config)
        optimizer.optimize_all_models(X, y)
        
        best_models = optimizer.get_best_models()
        
        assert 'xgb' in best_models
        assert 'svc' in best_models
        assert 'lr' in best_models
        assert 'rf' in best_models
    
    def test_best_scores_populated(self, synthetic_features_labels, minimal_model_config):
        """Test that best scores are populated after optimization."""
        X, y = synthetic_features_labels
        
        optimizer = HyperparameterOptimizer(minimal_model_config)
        optimizer.optimize_all_models(X, y)
        
        assert len(optimizer.best_scores) == 4
        assert all(score > 0 for score in optimizer.best_scores.values())
    
    def test_best_params_populated(self, synthetic_features_labels, minimal_model_config):
        """Test that best params are populated after optimization."""
        X, y = synthetic_features_labels
        
        optimizer = HyperparameterOptimizer(minimal_model_config)
        optimizer.optimize_all_models(X, y)
        
        assert len(optimizer.best_params) == 4


class TestEnsembleModel:
    """Test suite for EnsembleModel class."""
    
    def test_initialization(self, minimal_model_config):
        """Test ensemble model initialization."""
        model = EnsembleModel(minimal_model_config)
        
        assert model.config == minimal_model_config
        assert model.optimizer is not None
        assert model.voting_classifier is None
        assert not model.is_fitted
    
    def test_train_returns_model(self, synthetic_features_labels, minimal_model_config):
        """Test that train returns the model instance."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        result = model.train(X, y)
        
        assert result is model
        assert model.is_fitted
    
    def test_train_creates_voting_classifier(self, synthetic_features_labels, minimal_model_config):
        """Test that train creates a voting classifier."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        assert model.voting_classifier is not None
        assert isinstance(model.voting_classifier, VotingClassifier)
    
    def test_predict_returns_correct_shape(self, synthetic_features_labels, minimal_model_config):
        """Test that predict returns correct shape."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        predictions = model.predict(X)
        
        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (X.shape[0],)
    
    def test_predict_without_training_raises_error(self, minimal_model_config):
        """Test that predict without training raises error."""
        model = EnsembleModel(minimal_model_config)
        X = pd.DataFrame(np.random.randn(10, 5))
        
        with pytest.raises(ValueError, match="must be trained"):
            model.predict(X)
    
    def test_evaluate_returns_dict(self, synthetic_features_labels, minimal_model_config):
        """Test that evaluate returns a dictionary."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        results = model.evaluate(X, y)
        
        assert isinstance(results, dict)
        assert 'accuracy' in results
        assert 'predictions' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results
    
    def test_evaluate_accuracy_in_valid_range(self, synthetic_features_labels, minimal_model_config):
        """Test that accuracy is in valid range [0, 1]."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        results = model.evaluate(X, y)
        
        assert 0 <= results['accuracy'] <= 1
    
    def test_get_model_scores(self, synthetic_features_labels, minimal_model_config):
        """Test getting model scores after training."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        scores = model.get_model_scores()
        
        assert isinstance(scores, dict)
        assert len(scores) == 4
    
    def test_get_model_params(self, synthetic_features_labels, minimal_model_config):
        """Test getting model params after training."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        params = model.get_model_params()
        
        assert isinstance(params, dict)
        assert len(params) == 4
    
    def test_predict_on_small_batch(self, synthetic_features_labels, minimal_model_config):
        """Test prediction on a small batch of data."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        small_batch = X.iloc[:5]
        predictions = model.predict(small_batch)
        
        assert predictions.shape == (5,)
        assert all(pred in range(6) for pred in predictions)
    
    def test_model_with_different_voting_types(self, synthetic_features_labels):
        """Test model with different voting types."""
        X, y = synthetic_features_labels
        
        config_soft = ModelConfig(
            n_iter=1,
            cv_folds=2,
            n_jobs=1,
            verbose=0,
            voting_type='soft'
        )
        
        config_hard = ModelConfig(
            n_iter=1,
            cv_folds=2,
            n_jobs=1,
            verbose=0,
            voting_type='hard'
        )
        
        model_soft = EnsembleModel(config_soft)
        model_hard = EnsembleModel(config_hard)
        
        model_soft.train(X, y)
        model_hard.train(X, y)
        
        pred_soft = model_soft.predict(X)
        pred_hard = model_hard.predict(X)
        
        assert pred_soft.shape == pred_hard.shape
    
    def test_model_reproducibility(self, synthetic_features_labels):
        """Test that model produces reproducible results."""
        X, y = synthetic_features_labels
        
        config = ModelConfig(
            n_iter=1,
            cv_folds=2,
            n_jobs=1,
            verbose=0,
            search_random_state=42
        )
        
        model1 = EnsembleModel(config)
        model2 = EnsembleModel(config)
        
        model1.train(X, y)
        model2.train(X, y)
        
        pred1 = model1.predict(X)
        pred2 = model2.predict(X)
        
        np.testing.assert_array_equal(pred1, pred2)
    
    def test_evaluate_predictions_match(self, synthetic_features_labels, minimal_model_config):
        """Test that evaluate predictions match direct predictions."""
        X, y = synthetic_features_labels
        
        model = EnsembleModel(minimal_model_config)
        model.train(X, y)
        
        direct_pred = model.predict(X)
        eval_pred = model.evaluate(X, y)['predictions']
        
        np.testing.assert_array_equal(direct_pred, eval_pred)
