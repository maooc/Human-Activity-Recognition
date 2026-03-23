import xgboost as xgb
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Union
from scipy.sparse import issparse, csr_matrix

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.validation import check_is_fitted
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y, check_array

from config.config import ModelConfig


def _is_sparse(X) -> bool:
    """Check if input is a sparse matrix."""
    return issparse(X)


def _to_array(X):
    """Convert input to numpy array, handling sparse matrices."""
    if issparse(X):
        return X.toarray()
    elif hasattr(X, 'values'):
        return X.values
    return np.asarray(X)


class SparseCompatibleScaler:
    """
    A scaler wrapper that automatically selects the appropriate scaler
    based on input sparsity.
    
    - For dense data: uses StandardScaler
    - For sparse data: uses StandardScaler(with_mean=False) to preserve sparsity
    """
    
    def __init__(self, with_mean: bool = True):
        """
        Initialize sparse-compatible scaler.
        
        Args:
            with_mean: For StandardScaler, whether to center data (must be False for sparse)
        """
        self.with_mean = with_mean
        self._scaler = None
        self._is_sparse = False
    
    def fit(self, X, y=None):
        """Fit the appropriate scaler based on input sparsity."""
        self._is_sparse = _is_sparse(X)
        
        if self._is_sparse:
            self._scaler = StandardScaler(with_mean=False)
            X_csr = X.tocsr() if hasattr(X, 'tocsr') else csr_matrix(X).tocsr()
            self._scaler.fit(X_csr, y)
        else:
            self._scaler = StandardScaler(with_mean=self.with_mean)
            if hasattr(X, 'values'):
                self._scaler.fit(X.values, y)
            else:
                self._scaler.fit(X, y)
        
        return self
    
    def transform(self, X):
        """Transform data using the fitted scaler."""
        if self._is_sparse:
            X_csr = X.tocsr() if hasattr(X, 'tocsr') else csr_matrix(X).tocsr()
            return self._scaler.transform(X_csr)
        if hasattr(X, 'values'):
            return self._scaler.transform(X.values)
        return self._scaler.transform(X)
    
    def fit_transform(self, X, y=None):
        """Fit and transform in one step."""
        return self.fit(X, y).transform(X)
    
    def inverse_transform(self, X):
        """Inverse transform."""
        if self._is_sparse:
            X_csr = X.tocsr() if hasattr(X, 'tocsr') else csr_matrix(X).tocsr()
            return self._scaler.inverse_transform(X_csr)
        if hasattr(X, 'values'):
            return self._scaler.inverse_transform(X.values)
        return self._scaler.inverse_transform(X)


class ModelFactory:
    """
    Factory class for creating and configuring machine learning models.
    
    Implements Factory Pattern: centralizes model creation logic.
    All models are created as sklearn Pipelines to ensure consistency
    between hyperparameter search and final training.
    
    Key improvements for sparse matrix support:
    - Uses SparseCompatibleScaler for automatic sparse/dense handling
    - SVC uses LinearSVC for sparse data (more efficient)
    - All models preserve sparsity where possible
    """
    
    NEEDS_SCALING = {
        'svc': True,
        'lr': True,
        'xgb': False,
        'rf': False
    }
    
    SUPPORTS_SPARSE = {
        'xgb': True,
        'svc': False,  # SVC doesn't support sparse well, use LinearSVC
        'linear_svc': True,
        'lr': True,
        'rf': True
    }
    
    @staticmethod
    def create_xgboost(random_state: int = 42) -> xgb.XGBClassifier:
        """Create XGBoost classifier (natively supports sparse)."""
        return xgb.XGBClassifier(
            objective='multi:softmax', 
            num_class=6, 
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='mlogloss',
            tree_method='hist'  # More efficient for sparse data
        )
    
    @staticmethod
    def create_svc(random_state: int = 42, use_linear: bool = False) -> Union[SVC, LinearSVC]:
        """
        Create SVM classifier.
        
        Args:
            random_state: Random state for reproducibility
            use_linear: If True, use LinearSVC (supports sparse, faster for high-dim)
            
        Returns:
            SVC or LinearSVC
        """
        if use_linear:
            return LinearSVC(
                random_state=random_state,
                dual='auto',
                max_iter=10000
            )
        return SVC(probability=True, random_state=random_state)
    
    @staticmethod
    def create_logistic_regression(random_state: int = 42) -> LogisticRegression:
        """Create Logistic Regression classifier (supports sparse)."""
        return LogisticRegression(
            multi_class='auto', 
            random_state=random_state, 
            max_iter=1000,
            solver='saga'  # Supports both sparse and L1/L2 regularization
        )
    
    @staticmethod
    def create_random_forest(random_state: int = 42) -> RandomForestClassifier:
        """Create Random Forest classifier (supports sparse)."""
        return RandomForestClassifier(random_state=random_state, n_jobs=-1)
    
    @classmethod
    def create_model(cls, model_type: str, random_state: int = 42, sparse_mode: bool = False) -> Any:
        """
        Create a model by type name.
        
        Args:
            model_type (str): Type of model ('xgb', 'svc', 'lr', 'rf')
            random_state (int): Random state for reproducibility
            sparse_mode (bool): If True, optimize for sparse data
            
        Returns:
            Model instance
        """
        if model_type == 'svc' and sparse_mode:
            return cls.create_svc(random_state, use_linear=True)
        
        creators = {
            'xgb': cls.create_xgboost,
            'svc': cls.create_svc,
            'lr': cls.create_logistic_regression,
            'rf': cls.create_random_forest
        }
        
        if model_type not in creators:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return creators[model_type](random_state=random_state)
    
    @classmethod
    def create_pipeline(cls, model_type: str, random_state: int = 42, 
                       sparse_mode: bool = False) -> Pipeline:
        """
        Create a sklearn Pipeline for a model.
        
        This ensures that models requiring feature scaling have it embedded,
        making the pipeline consistent between hyperparameter search and final training.
        
        For sparse data:
        - Uses StandardScaler(with_mean=False) to preserve sparsity
        - Uses LinearSVC instead of SVC (better sparse support)
        
        Args:
            model_type (str): Type of model ('xgb', 'svc', 'lr', 'rf')
            random_state (int): Random state for reproducibility
            sparse_mode (bool): If True, optimize for sparse data
            
        Returns:
            Pipeline: Configured pipeline with appropriate scaler
        """
        model = cls.create_model(model_type, random_state, sparse_mode)
        
        if cls.NEEDS_SCALING.get(model_type, False):
            if sparse_mode:
                return Pipeline([
                    ('scaler', StandardScaler(with_mean=False)),
                    ('classifier', model)
                ])
            else:
                return Pipeline([
                    ('scaler', StandardScaler()),
                    ('classifier', model)
                ])
        else:
            return Pipeline([
                ('classifier', model)
            ])


class HyperparameterOptimizer:
    """
    Handles hyperparameter optimization for multiple models.
    
    Follows Single Responsibility Principle: only responsible for hyperparameter tuning.
    Returns fitted RandomizedSearchCV objects and best parameters.
    
    Supports sparse matrices throughout the optimization process.
    """
    
    def __init__(self, config: ModelConfig, sparse_mode: bool = False):
        """
        Initialize optimizer with configuration.
        
        Args:
            config (ModelConfig): Model configuration with parameter grids
            sparse_mode (bool): If True, optimize for sparse data
        """
        self.config = config
        self.sparse_mode = sparse_mode
        self.best_models_: Dict[str, RandomizedSearchCV] = {}
        self.best_params_: Dict[str, Dict[str, Any]] = {}
        self.best_scores_: Dict[str, float] = {}
    
    def optimize_model(self, model_type: str, param_grid: Dict) -> RandomizedSearchCV:
        """
        Create a RandomizedSearchCV for a single model.
        
        Args:
            model_type (str): Type of model to optimize
            param_grid (Dict): Parameter grid for search
            
        Returns:
            RandomizedSearchCV: Configured search object (not fitted)
        """
        pipeline = ModelFactory.create_pipeline(
            model_type, 
            self.config.search_random_state,
            sparse_mode=self.sparse_mode
        )
        
        random_search = RandomizedSearchCV(
            pipeline, 
            param_grid,
            n_iter=self.config.n_iter,
            cv=self.config.cv_folds,
            scoring=self.config.scoring,
            n_jobs=self.config.n_jobs,
            verbose=self.config.verbose,
            random_state=self.config.search_random_state,
            refit=True
        )
        
        return random_search
    
    def optimize_all_models(self, X, y: np.ndarray) -> Dict[str, RandomizedSearchCV]:
        """
        Optimize hyperparameters for all models.
        
        Args:
            X: Training features (DataFrame, ndarray, or sparse matrix)
            y (np.ndarray): Training labels
            
        Returns:
            Dict[str, RandomizedSearchCV]: Dictionary of fitted search objects
        """
        model_configs = {
            'xgb': self.config.xgb_param_grid,
            'svc': self.config.svc_param_grid,
            'lr': self.config.lr_param_grid,
            'rf': self.config.rf_param_grid
        }
        
        for model_type, param_grid in model_configs.items():
            print(f"Optimizing {model_type.upper()}...")
            
            search = self.optimize_model(model_type, param_grid)
            
            if _is_sparse(X):
                search.fit(X, y)
            elif hasattr(X, 'values'):
                search.fit(X.values, y)
            else:
                search.fit(X, y)
            
            self.best_models_[model_type] = search
            self.best_scores_[model_type] = search.best_score_
            self.best_params_[model_type] = self._extract_best_params(search, model_type)
            
            print(f"{model_type.upper()} Best CV Score: {search.best_score_:.4f}")
        
        return self.best_models_
    
    def _extract_best_params(self, search: RandomizedSearchCV, model_type: str) -> Dict[str, Any]:
        """
        Extract best parameters, removing pipeline prefix.
        
        Args:
            search (RandomizedSearchCV): Fitted search object
            model_type (str): Type of model
            
        Returns:
            Dict: Best parameters without pipeline prefix
        """
        params = {}
        for key, value in search.best_params_.items():
            if key.startswith('classifier__'):
                params[key.replace('classifier__', '')] = value
            else:
                params[key] = value
        return params
    
    def get_best_pipelines(self) -> Dict[str, Pipeline]:
        """
        Get the best fitted pipelines from optimization.
        
        Returns:
            Dict[str, Pipeline]: Dictionary of best fitted pipelines
        """
        return {name: search.best_estimator_ for name, search in self.best_models_.items()}
    
    def get_model_scores(self) -> Dict[str, float]:
        """Get the best cross-validation scores for each model."""
        return self.best_scores_.copy()
    
    def get_model_params(self) -> Dict[str, Dict[str, Any]]:
        """Get the best parameters for each model."""
        return self.best_params_.copy()


class EnsembleClassifier(BaseEstimator, ClassifierMixin):
    """
    sklearn-compatible Ensemble classifier using VotingClassifier.
    
    This class ensures complete sklearn compatibility:
    - Inherits from BaseEstimator and ClassifierMixin
    - Implements fit/predict/predict_proba interface
    - Can be used with cross_val_score, clone, and other sklearn utilities
    - Maintains consistency between hyperparameter search and final training
    - Supports sparse matrices throughout
    
    Key improvements for sparse matrix support:
    - Automatically detects sparse input and optimizes accordingly
    - Uses appropriate scalers for sparse data (MaxAbsScaler)
    - All transformations preserve sparsity
    """
    
    def __init__(self,
                 voting: str = 'soft',
                 weights: Optional[List[float]] = None,
                 random_state: int = 42,
                 n_iter: int = 30,
                 cv_folds: int = 5,
                 scoring: str = 'accuracy',
                 n_jobs: int = -1,
                 verbose: int = 2,
                 xgb_param_grid: Optional[Dict] = None,
                 svc_param_grid: Optional[Dict] = None,
                 lr_param_grid: Optional[Dict] = None,
                 rf_param_grid: Optional[Dict] = None,
                 sparse_mode: bool = False):
        """
        Initialize the ensemble classifier.
        
        Args:
            voting (str): 'soft' or 'hard' voting
            weights (List[float], optional): Weights for each model
            random_state (int): Random state for reproducibility
            n_iter (int): Number of iterations for RandomizedSearchCV
            cv_folds (int): Number of cross-validation folds
            scoring (str): Scoring metric for optimization
            n_jobs (int): Number of parallel jobs
            verbose (int): Verbosity level
            xgb_param_grid, svc_param_grid, lr_param_grid, rf_param_grid:
                Parameter grids for each model
            sparse_mode (bool): If True, optimize for sparse data
        """
        self.voting = voting
        self.weights = weights
        self.random_state = random_state
        self.n_iter = n_iter
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.xgb_param_grid = xgb_param_grid
        self.svc_param_grid = svc_param_grid
        self.lr_param_grid = lr_param_grid
        self.rf_param_grid = rf_param_grid
        self.sparse_mode = sparse_mode
        
        self.optimizer_: Optional[HyperparameterOptimizer] = None
        self.voting_classifier_: Optional[VotingClassifier] = None
        self.classes_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self._is_sparse: bool = False
    
    @classmethod
    def from_config(cls, config: ModelConfig, sparse_mode: bool = False) -> 'EnsembleClassifier':
        """
        Create ensemble classifier from configuration.
        
        Args:
            config (ModelConfig): Model configuration
            sparse_mode (bool): If True, optimize for sparse data
            
        Returns:
            EnsembleClassifier: Configured classifier
        """
        return cls(
            voting=config.voting_type,
            weights=config.voting_weights,
            random_state=config.search_random_state,
            n_iter=config.n_iter,
            cv_folds=config.cv_folds,
            scoring=config.scoring,
            n_jobs=config.n_jobs,
            verbose=config.verbose,
            xgb_param_grid=config.xgb_param_grid,
            svc_param_grid=config.svc_param_grid,
            lr_param_grid=config.lr_param_grid,
            rf_param_grid=config.rf_param_grid,
            sparse_mode=sparse_mode
        )
    
    def fit(self, X, y: np.ndarray) -> 'EnsembleClassifier':
        """
        Fit the ensemble model.
        
        This method:
        1. Detects input sparsity and configures accordingly
        2. Optimizes hyperparameters for each base model
        3. Uses the best fitted pipelines directly in VotingClassifier
        4. Ensures preprocessing is consistent between tuning and ensemble
        
        Args:
            X: Training features (DataFrame, ndarray, or sparse matrix)
            y (np.ndarray): Training labels
            
        Returns:
            EnsembleClassifier: Fitted classifier
        """
        print("Starting ensemble model training...")
        
        self._is_sparse = _is_sparse(X)
        if self._is_sparse:
            print("Detected sparse input - using sparse-optimized settings")
        
        if _is_sparse(X):
            X_checked, y = check_X_y(X, y, accept_sparse=True)
        elif hasattr(X, 'values'):
            X_checked, y = check_X_y(X.values, y)
        else:
            X_checked, y = check_X_y(X, y)
        
        check_classification_targets(y)
        
        self.classes_ = np.unique(y)
        self.n_features_in_ = X_checked.shape[1]
        
        config = ModelConfig(
            xgb_param_grid=self.xgb_param_grid,
            svc_param_grid=self.svc_param_grid,
            lr_param_grid=self.lr_param_grid,
            rf_param_grid=self.rf_param_grid,
            n_iter=self.n_iter,
            cv_folds=self.cv_folds,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            search_random_state=self.random_state
        )
        
        self.optimizer_ = HyperparameterOptimizer(config, sparse_mode=self._is_sparse or self.sparse_mode)
        self.optimizer_.optimize_all_models(X_checked, y)
        
        best_pipelines = self.optimizer_.get_best_pipelines()
        
        estimators = [
            ('xgb', best_pipelines['xgb']),
            ('svc', best_pipelines['svc']),
            ('lr', best_pipelines['lr']),
            ('rf', best_pipelines['rf'])
        ]
        
        self.voting_classifier_ = VotingClassifier(
            estimators=estimators,
            voting=self.voting,
            weights=self.weights
        )
        
        print("Training voting classifier...")
        self.voting_classifier_.fit(X_checked, y)
        
        print("Ensemble model training completed!")
        return self
    
    def predict(self, X) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Predictions
        """
        check_is_fitted(self, 'voting_classifier_')
        
        if _is_sparse(X):
            X = check_array(X, accept_sparse=True)
        elif hasattr(X, 'values'):
            X = check_array(X.values)
        else:
            X = check_array(X)
        
        return self.voting_classifier_.predict(X)
    
    def predict_proba(self, X) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Class probabilities
        """
        check_is_fitted(self, 'voting_classifier_')
        
        if _is_sparse(X):
            X = check_array(X, accept_sparse=True)
        elif hasattr(X, 'values'):
            X = check_array(X.values)
        else:
            X = check_array(X)
        
        return self.voting_classifier_.predict_proba(X)
    
    def score(self, X, y: np.ndarray) -> float:
        """
        Compute accuracy score.
        
        Args:
            X: Features
            y (np.ndarray): True labels
            
        Returns:
            float: Accuracy score
        """
        return accuracy_score(y, self.predict(X))
    
    def get_model_scores(self) -> Dict[str, float]:
        """Get the best cross-validation scores for each model."""
        check_is_fitted(self, 'optimizer_')
        return self.optimizer_.get_model_scores()
    
    def get_model_params(self) -> Dict[str, Dict[str, Any]]:
        """Get the best parameters for each model."""
        check_is_fitted(self, 'optimizer_')
        return self.optimizer_.get_model_params()
    
    def get_feature_importances(self) -> Dict[str, Any]:
        """
        Get feature importances from applicable models.
        
        Returns:
            Dict: Feature importances from XGBoost and Random Forest
        """
        check_is_fitted(self, 'voting_classifier_')
        
        importances = {}
        
        for name, pipeline in self.voting_classifier_.estimators_:
            if hasattr(pipeline, 'named_steps'):
                classifier = pipeline.named_steps.get('classifier', pipeline)
            else:
                classifier = pipeline
            
            if hasattr(classifier, 'feature_importances_'):
                importances[name] = classifier.feature_importances_
            elif hasattr(classifier, 'coef_'):
                importances[name] = np.abs(classifier.coef_).mean(axis=0)
        
        return importances


class EnsembleModel:
    """
    Wrapper class for backward compatibility.
    
    This class wraps EnsembleClassifier to maintain the existing API
    while providing the improved sklearn-compatible implementation.
    """
    
    def __init__(self, config: ModelConfig, sparse_mode: bool = False):
        """
        Initialize ensemble model.
        
        Args:
            config (ModelConfig): Model configuration
            sparse_mode (bool): If True, optimize for sparse data
        """
        self.config = config
        self.classifier = EnsembleClassifier.from_config(config, sparse_mode)
        self.is_fitted = False
    
    def train(self, X_train, y_train: np.ndarray) -> 'EnsembleModel':
        """
        Train the ensemble model.
        
        Args:
            X_train: Training features (DataFrame, ndarray, or sparse matrix)
            y_train (np.ndarray): Training labels
            
        Returns:
            EnsembleModel: Fitted ensemble model
        """
        self.classifier.fit(X_train, y_train)
        self.is_fitted = True
        return self
    
    def predict(self, X) -> np.ndarray:
        """
        Make predictions using the ensemble model.
        
        Args:
            X: Features to predict
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.classifier.predict(X)
    
    def evaluate(self, X_test, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the ensemble model.
        
        Args:
            X_test: Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            Dict: Evaluation results
        """
        y_pred = self.predict(X_test)
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'predictions': y_pred,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred)
        }
        
        return results
    
    def get_model_scores(self) -> Dict[str, float]:
        """Get the best cross-validation scores for each model."""
        return self.classifier.get_model_scores()
    
    def get_model_params(self) -> Dict[str, Dict[str, Any]]:
        """Get the best parameters for each model."""
        return self.classifier.get_model_params()
    
    def __sklearn_clone__(self) -> 'EnsembleModel':
        """Support for sklearn.clone."""
        return EnsembleModel(self.config)
