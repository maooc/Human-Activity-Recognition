"""
Unit tests for the ensemble_model module.

This module contains tests for the model classes, covering:
- Model factory creation
- Hyperparameter optimization
- Ensemble model training
- Prediction functionality
- Model evaluation
"""
import pytest
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any

from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

from src.models.ensemble_model import (
    ModelFactory,
    HyperparameterOptimizer,
    EnsembleModel,
)


class TestModelFactory:
    """Test suite for ModelFactory class."""

    def test_create_xgboost(self):
        """
        Test creation of XGBoost classifier.

        Ensures XGBoost model is created with correct parameters.
        """
        model = ModelFactory.create_xgboost(random_state=42)

        assert isinstance(model, xgb.XGBClassifier)
        # Check parameters are set correctly (note: XGBoost API varies by version)
        assert model.random_state == 42

    def test_create_svc(self):
        """
        Test creation of SVM classifier.

        Ensures SVM model is created with probability enabled.
        """
        model = ModelFactory.create_svc(random_state=42)

        assert isinstance(model, SVC)
        assert model.probability is True
        assert model.random_state == 42

    def test_create_logistic_regression(self):
        """
        Test creation of Logistic Regression classifier.

        Ensures Logistic Regression model is created with correct parameters.
        """
        model = ModelFactory.create_logistic_regression(random_state=42)

        assert isinstance(model, LogisticRegression)
        assert model.multi_class == 'auto'
        assert model.random_state == 42

    def test_create_random_forest(self):
        """
        Test creation of Random Forest classifier.

        Ensures Random Forest model is created correctly.
        """
        model = ModelFactory.create_random_forest(random_state=42)

        assert isinstance(model, RandomForestClassifier)
        assert model.random_state == 42

    def test_create_pipeline_without_scaling(self):
        """
        Test pipeline creation without scaling.

        Ensures pipeline is created without StandardScaler when requested.
        """
        model = ModelFactory.create_xgboost()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=False)

        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) == 1
        assert pipeline.steps[0][0] == 'classifier'

    def test_create_pipeline_with_scaling(self):
        """
        Test pipeline creation with scaling.

        Ensures pipeline is created with StandardScaler when requested.
        """
        model = ModelFactory.create_svc()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=True)

        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) == 2
        assert pipeline.steps[0][0] == 'scaler'
        assert pipeline.steps[1][0] == 'classifier'


class TestHyperparameterOptimizer:
    """Test suite for HyperparameterOptimizer class."""

    def test_initialization(self, test_config):
        """
        Test HyperparameterOptimizer initialization.

        Ensures optimizer is properly initialized with configuration.
        """
        optimizer = HyperparameterOptimizer(test_config.model)

        assert optimizer.config is not None
        assert optimizer.best_models == {}
        assert optimizer.best_params == {}
        assert optimizer.best_scores == {}

    def test_optimize_model_returns_search_object(
        self,
        test_config,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that optimize_model returns a RandomizedSearchCV object.

        Ensures model optimization creates the correct search object
        that can be fitted to data.
        """
        X_train, _, y_train, _ = sample_features_labels

        optimizer = HyperparameterOptimizer(test_config.model)

        # Create a simple model and parameter grid
        model = ModelFactory.create_xgboost()
        pipeline = ModelFactory.create_pipeline(model, needs_scaling=False)
        param_grid = {'classifier__n_estimators': [10, 20]}

        search = optimizer.optimize_model('xgb', pipeline, param_grid)

        # Should be able to fit the search object
        search.fit(X_train.iloc[:20], y_train[:20])  # Use small subset for speed

        assert hasattr(search, 'best_score_')
        assert hasattr(search, 'best_params_')

    def test_get_best_models(
        self,
        test_config,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test retrieval of best models after optimization.

        Ensures optimized models can be retrieved with the
        best parameters found during search.
        """
        X_train, _, y_train, _ = sample_features_labels

        optimizer = HyperparameterOptimizer(test_config.model)
        optimizer.optimize_all_models(X_train.iloc[:20], y_train[:20])

        best_models = optimizer.get_best_models()

        assert isinstance(best_models, dict)
        # Should have at least some models (depending on optimization success)
        assert len(best_models) > 0
        # Models should be sklearn estimators
        for model in best_models.values():
            assert isinstance(model, BaseEstimator)

    def test_remove_classifier_prefix(self, test_config):
        """
        Test removal of 'classifier__' prefix from parameter names.

        Ensures parameter names from pipeline steps are properly
        cleaned for direct model initialization.
        """
        optimizer = HyperparameterOptimizer(test_config.model)

        params_with_prefix = {
            'classifier__learning_rate': 0.1,
            'classifier__n_estimators': 100,
            'classifier__max_depth': 3,
        }

        cleaned_params = optimizer._remove_classifier_prefix(params_with_prefix)

        assert 'learning_rate' in cleaned_params
        assert 'n_estimators' in cleaned_params
        assert 'max_depth' in cleaned_params
        assert 'classifier__learning_rate' not in cleaned_params
        assert cleaned_params['learning_rate'] == 0.1
        assert cleaned_params['n_estimators'] == 100


class TestEnsembleModel:
    """Test suite for EnsembleModel class."""

    def test_initialization(self, ensemble_model: EnsembleModel):
        """
        Test EnsembleModel initialization.

        Ensures ensemble model is properly initialized with components.
        """
        assert ensemble_model.config is not None
        assert ensemble_model.optimizer is not None
        assert ensemble_model.voting_classifier is None
        assert not ensemble_model.is_fitted

    def test_train_with_synthetic_data(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test training the ensemble model with synthetic data.

        Ensures the model can be trained on synthetic data and
        properly marks itself as fitted.
        """
        X_train, _, y_train, _ = sample_features_labels

        # Use a small subset for faster testing
        X_small = X_train.iloc[:30]
        y_small = y_train[:30]

        ensemble_model.train(X_small, y_small)

        assert ensemble_model.is_fitted
        assert ensemble_model.voting_classifier is not None
        assert isinstance(ensemble_model.voting_classifier, VotingClassifier)

    def test_predict_requires_trained_model(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that predict raises error if model not trained.

        Ensures proper error handling when predict is called
        before training.
        """
        X_train, _, _, _ = sample_features_labels

        with pytest.raises(ValueError, match="Model must be trained before making predictions"):
            ensemble_model.predict(X_train)

    def test_predict_returns_correct_shape(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that predictions have correct shape and type.

        Ensures predict returns a numpy array with the expected
        number of samples.
        """
        X_train, X_test, y_train, _ = sample_features_labels

        # Train on small subset
        ensemble_model.train(X_train.iloc[:30], y_train[:30])

        # Predict on test data
        y_pred = ensemble_model.predict(X_test)

        assert isinstance(y_pred, np.ndarray)
        assert y_pred.shape[0] == X_test.shape[0]
        # Should be 1D array of predictions
        assert len(y_pred.shape) == 1

    def test_evaluate_returns_metrics(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test that evaluate returns comprehensive evaluation metrics.

        Ensures evaluation returns all expected metrics including
        accuracy, confusion matrix, and classification report.
        """
        X_train, X_test, y_train, y_test = sample_features_labels

        # Train on small subset
        ensemble_model.train(X_train.iloc[:30], y_train[:30])

        # Evaluate
        results = ensemble_model.evaluate(X_test, y_test)

        assert isinstance(results, dict)
        assert 'accuracy' in results
        assert 'predictions' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results

        # Accuracy should be between 0 and 1
        assert 0 <= results['accuracy'] <= 1
        # Predictions should have correct shape
        assert results['predictions'].shape[0] == X_test.shape[0]
        # Confusion matrix should be square (n_classes x n_classes)
        assert len(results['confusion_matrix'].shape) == 2
        assert results['confusion_matrix'].shape[0] == results['confusion_matrix'].shape[1]

    def test_get_model_scores(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test retrieval of model scores.

        Ensures cross-validation scores are available after
        model training.
        """
        X_train, _, y_train, _ = sample_features_labels

        ensemble_model.train(X_train.iloc[:30], y_train[:30])
        scores = ensemble_model.get_model_scores()

        assert isinstance(scores, dict)
        # Should have scores for at least some models
        assert len(scores) > 0
        # Scores should be between 0 and 1
        for score in scores.values():
            assert 0 <= score <= 1

    def test_get_model_params(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]
    ):
        """
        Test retrieval of model parameters.

        Ensures best parameters found during optimization are
        available after training.
        """
        X_train, _, y_train, _ = sample_features_labels

        ensemble_model.train(X_train.iloc[:30], y_train[:30])
        params = ensemble_model.get_model_params()

        assert isinstance(params, dict)
        # Each model's params should be a dictionary
        for model_params in params.values():
            assert isinstance(model_params, dict)

    def test_prediction_on_small_batch(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray],
        small_synthetic_batch: pd.DataFrame
    ):
        """
        Test predictions on a small batch of data.

        Ensures model can make predictions on small batches
        with correct shape and valid output.
        """
        X_train, _, y_train, _ = sample_features_labels

        # First train the model
        ensemble_model.train(X_train.iloc[:30], y_train[:30])

        # Make sure synthetic batch has same features as training data
        small_batch = small_synthetic_batch.rename(
            columns=dict(zip(small_synthetic_batch.columns, X_train.columns[:len(small_synthetic_batch.columns)]))
        )

        # Add any missing columns with zeros
        for col in X_train.columns:
            if col not in small_batch.columns:
                small_batch[col] = 0

        # Reorder columns to match training data
        small_batch = small_batch[X_train.columns]

        # Predict on small batch
        y_pred = ensemble_model.predict(small_batch)

        assert isinstance(y_pred, np.ndarray)
        assert y_pred.shape[0] == small_batch.shape[0]
        # Predictions should be valid class indices
        assert all(0 <= pred <= 5 for pred in y_pred)

    def test_model_serialization(
        self,
        ensemble_model: EnsembleModel,
        sample_features_labels: Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray],
        tmp_path
    ):
        """
        Test model can be pickled and loaded.

        Ensures the trained model can be serialized to disk and
        loaded back with full functionality.
        """
        import pickle
        X_train, X_test, y_train, y_test = sample_features_labels

        # Train model
        ensemble_model.train(X_train.iloc[:30], y_train[:30])
        original_predictions = ensemble_model.predict(X_test)

        # Save model
        model_path = tmp_path / 'ensemble_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(ensemble_model, f)

        # Load model
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)

        # Verify loaded model works
        loaded_predictions = loaded_model.predict(X_test)
        np.testing.assert_array_equal(original_predictions, loaded_predictions)
        assert loaded_model.is_fitted