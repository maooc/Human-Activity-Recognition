"""
Human Activity Recognition Pipeline

This module provides a unified sklearn-compatible HAR pipeline that ensures:
- Feature processing consistency between training and prediction phases
- Unified hyperparameter search and model training with proper scaler handling
- Serializable and reproducible pipeline state
- No leakage or inconsistency between training and inference phases
"""
import argparse
import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict, Any, Union
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from config.config import get_config, Config, ModelConfig
from src.data.data_loader import DataLoader


# =============================================================================
# Sklearn-compatible Feature Selectors
# =============================================================================

class CorrelationSelector(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible selector that removes highly correlated features.
    Ensures the same features are removed in both training and prediction phases.
    """
    
    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
        self.features_to_drop_: Optional[list] = None
        self.feature_names_in_: Optional[list] = None
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None):
        """Identify highly correlated features to remove."""
        if isinstance(X, pd.DataFrame):
            X_df = X
            self.feature_names_in_ = X.columns.tolist()
        else:
            X_df = pd.DataFrame(X)
            self.feature_names_in_ = [f"feature_{i}" for i in range(X.shape[1])]
        
        correlation_matrix = X_df.corr().abs()
        upper_triangle = correlation_matrix.where(
            np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
        )
        
        self.features_to_drop_ = [
            column for column in upper_triangle.columns
            if any(upper_triangle[column] > self.threshold)
        ]
        
        print(f"CorrelationSelector: Will drop {len(self.features_to_drop_)} highly correlated features")
        return self
    
    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Remove highly correlated features."""
        if self.features_to_drop_ is None:
            raise ValueError("Selector must be fitted before transform")
        
        if isinstance(X, pd.DataFrame):
            X_df = X.copy()
        else:
            X_df = pd.DataFrame(X, columns=self.feature_names_in_)
        
        X_transformed = X_df.drop(columns=self.features_to_drop_, errors='ignore')
        print(f"CorrelationSelector: Shape {X_df.shape} -> {X_transformed.shape}")
        return X_transformed


class VarianceSelector(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible wrapper around VarianceThreshold.
    Maintains feature names and provides consistent transform behavior.
    """
    
    def __init__(self, threshold: float = 0.04):
        self.threshold = threshold
        self.selector_ = None
        self.feature_names_in_: Optional[list] = None
        self.feature_names_out_: Optional[list] = None
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y=None):
        """Fit variance selector."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = X.columns.tolist()
        else:
            self.feature_names_in_ = [f"feature_{i}" for i in range(X.shape[1])]
        
        self.selector_ = VarianceThreshold(threshold=self.threshold)
        self.selector_.fit(X)
        
        mask = self.selector_.get_support()
        self.feature_names_out_ = [
            name for name, selected in zip(self.feature_names_in_, mask)
            if selected
        ]
        
        print(f"VarianceSelector: Selected {len(self.feature_names_out_)}/{len(self.feature_names_in_)} features")
        return self
    
    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Remove low-variance features."""
        if self.selector_ is None:
            raise ValueError("Selector must be fitted before transform")
        
        X_transformed = self.selector_.transform(X)
        X_df = pd.DataFrame(X_transformed, columns=self.feature_names_out_, 
                           index=getattr(X, 'index', None))
        print(f"VarianceSelector: Shape after transform: {X_df.shape}")
        return X_df


class RFESelector(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible RFE selector with RandomForest estimator.
    Ensures consistent feature selection across training and prediction.
    """
    
    def __init__(self, n_features: int = 50, random_state: int = 42, n_jobs: int = -1):
        self.n_features = n_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.selector_ = None
        self.feature_names_in_: Optional[list] = None
        self.feature_names_out_: Optional[list] = None
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray):
        """Fit RFE selector."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = X.columns.tolist()
        else:
            self.feature_names_in_ = [f"feature_{i}" for i in range(X.shape[1])]
        
        estimator = RandomForestClassifier(
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        self.selector_ = RFE(
            estimator=estimator,
            n_features_to_select=self.n_features
        )
        self.selector_.fit(X, y)
        
        mask = self.selector_.get_support()
        self.feature_names_out_ = [
            name for name, selected in zip(self.feature_names_in_, mask)
            if selected
        ]
        
        print(f"RFESelector: Selected {len(self.feature_names_out_)} features using RFE")
        return self
    
    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Apply RFE selection."""
        if self.selector_ is None:
            raise ValueError("Selector must be fitted before transform")
        
        X_transformed = self.selector_.transform(X)
        X_df = pd.DataFrame(X_transformed, columns=self.feature_names_out_,
                           index=getattr(X, 'index', None))
        print(f"RFESelector: Shape after transform: {X_df.shape}")
        return X_df


# =============================================================================
# Unified Ensemble Model with Proper Scaler Handling
# =============================================================================

class SklearnCompatibleEnsemble(BaseEstimator):
    """
    Sklearn-compatible ensemble model with unified pipeline.
    
    Key improvement: Each base model maintains its own Pipeline including
    StandardScaler where needed, ensuring consistent preprocessing during
    hyperparameter search, training, and prediction.
    """
    
    def __init__(self, config: ModelConfig = None, verbose: bool = True):
        self.config = config or ModelConfig()
        self.verbose = verbose
        self.best_pipelines_: Dict[str, Pipeline] = {}
        self.best_params_: Dict[str, Dict] = {}
        self.cv_scores_: Dict[str, float] = {}
        self.voting_classifier_ = None
        self.is_fitted_ = False
        self.classes_ = None
    
    def _create_model_pipeline(self, model_type: str) -> Pipeline:
        """Create a model pipeline with appropriate scaler."""
        if model_type == 'xgb':
            return Pipeline([
                ('classifier', xgb.XGBClassifier(
                    objective='multi:softmax',
                    num_class=6,
                    random_state=42
                ))
            ])
        elif model_type == 'svc':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', SVC(probability=True, random_state=42))
            ])
        elif model_type == 'lr':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', LogisticRegression(multi_class='auto', random_state=42, max_iter=1000))
            ])
        elif model_type == 'rf':
            return Pipeline([
                ('classifier', RandomForestClassifier(random_state=42))
            ])
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray):
        """
        Fit the ensemble model.
        
        This method:
        1. Performs hyperparameter search for each base model
        2. Stores the complete fitted pipelines (including scalers)
        3. Creates a VotingClassifier with these fitted pipelines
        4. Fits the VotingClassifier on the same data
        """
        if self.verbose:
            print("=" * 50)
            print("Ensemble Model Training")
            print("=" * 50)
        
        self.classes_ = np.unique(y)
        
        # Define model configurations
        model_configs = [
            ('xgb', self._create_model_pipeline('xgb'), self.config.xgb_param_grid),
            ('svc', self._create_model_pipeline('svc'), self.config.svc_param_grid),
            ('lr', self._create_model_pipeline('lr'), self.config.lr_param_grid),
            ('rf', self._create_model_pipeline('rf'), self.config.rf_param_grid)
        ]
        
        # Optimize each model
        for name, pipeline, param_grid in model_configs:
            if self.verbose:
                print(f"\nOptimizing {name.upper()}...")
            
            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                n_iter=self.config.n_iter,
                cv=self.config.cv_folds,
                scoring=self.config.scoring,
                n_jobs=self.config.n_jobs,
                verbose=self.config.verbose,
                random_state=self.config.search_random_state
            )
            
            search.fit(X, y)
            
            # Store the complete fitted pipeline (with scaler if applicable)
            self.best_pipelines_[name] = search.best_estimator_
            self.best_params_[name] = search.best_params_
            self.cv_scores_[name] = search.best_score_
            
            if self.verbose:
                print(f"  Best CV Score: {search.best_score_:.4f}")
                print(f"  Pipeline steps: {[s[0] for s in search.best_estimator_.steps]}")
        
        # Create VotingClassifier with the fitted pipelines
        estimators = [
            (name, pipeline) for name, pipeline in self.best_pipelines_.items()
        ]
        
        self.voting_classifier_ = VotingClassifier(
            estimators=estimators,
            voting=self.config.voting_type,
            weights=self.config.voting_weights,
            n_jobs=-1
        )
        
        # Fit the voting classifier
        if self.verbose:
            print("\nTraining VotingClassifier...")
        
        self.voting_classifier_.fit(X, y)
        self.is_fitted_ = True
        
        if self.verbose:
            print("Ensemble training completed!")
        
        return self
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Make predictions."""
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before prediction")
        return self.voting_classifier_.predict(X)
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_fitted_:
            raise ValueError("Model must be fitted before prediction")
        return self.voting_classifier_.predict_proba(X)
    
    def evaluate(self, X: Union[pd.DataFrame, np.ndarray], y: np.ndarray) -> Dict[str, Any]:
        """Evaluate the ensemble model."""
        y_pred = self.predict(X)
        
        results = {
            'accuracy': accuracy_score(y, y_pred),
            'predictions': y_pred,
            'confusion_matrix': confusion_matrix(y, y_pred),
            'classification_report': classification_report(y, y_pred)
        }
        
        return results
    
    def get_model_scores(self) -> Dict[str, float]:
        """Get cross-validation scores for each base model."""
        return self.cv_scores_.copy()


# =============================================================================
# Complete HAR Pipeline
# =============================================================================

class HARPipeline:
    """
    Main Human Activity Recognition Pipeline with sklearn-compatible components.
    
    This pipeline ensures:
    1. Feature selection is done using standard sklearn Transformers
    2. Model training uses consistent scalers in Pipelines
    3. The complete pipeline can be serialized and deserialized
    4. Training and prediction phases are fully aligned
    """
    
    def __init__(self, config: Config, output_dir: str = "results"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.data_loader = DataLoader(config.data)
        
        # Create sklearn Pipeline for feature selection
        self.feature_pipeline = Pipeline([
            ('correlation', CorrelationSelector(config.feature_selection.correlation_threshold)),
            ('variance', VarianceSelector(config.feature_selection.variance_threshold)),
            ('rfe', RFESelector(config.feature_selection.rfe_n_features, 
                               config.feature_selection.rfe_random_state))
        ])
        
        self.ensemble_model = SklearnCompatibleEnsemble(config.model, verbose=True)
        
        # Data storage
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_selected = None
        self.X_test_selected = None
    
    def load_data(self) -> None:
        """Load and prepare data."""
        print("=" * 50)
        print("STEP 1: Loading Data")
        print("=" * 50)
        
        self.X_train, self.X_test, self.y_train, self.y_test = self.data_loader.load_training_data()
        self._plot_activity_distribution()
    
    def select_features(self) -> None:
        """Apply feature selection pipeline using sklearn Pipeline."""
        print("=" * 50)
        print("STEP 2: Feature Selection")
        print("=" * 50)
        print(f"Initial feature shape: {self.X_train.shape}")
        
        # Use sklearn Pipeline for consistent fit/transform
        self.X_train_selected = self.feature_pipeline.fit_transform(self.X_train, self.y_train)
        self.X_test_selected = self.feature_pipeline.transform(self.X_test)
        
        self._plot_feature_selection_summary()
    
    def train_model(self) -> None:
        """Train the ensemble model with proper scaler handling."""
        print("=" * 50)
        print("STEP 3: Model Training")
        print("=" * 50)
        
        # The ensemble model now handles scalers internally through Pipelines
        self.ensemble_model.fit(self.X_train_selected, self.y_train)
        
        self._save_model()
    
    def evaluate_model(self) -> dict:
        """Evaluate the model and generate reports."""
        print("=" * 50)
        print("STEP 4: Model Evaluation")
        print("=" * 50)
        
        results = self.ensemble_model.evaluate(self.X_test_selected, self.y_test)
        
        print(f"Test Accuracy: {results['accuracy']:.4f}")
        print("\nIndividual Model CV Scores:")
        for model_name, score in self.ensemble_model.get_model_scores().items():
            print(f"{model_name.upper()}: {score:.4f}")
        
        self._generate_evaluation_report(results)
        
        return results
    
    def evaluate_on_external_data(self) -> dict:
        """Evaluate on external test data using the unified pipeline."""
        print("=" * 50)
        print("STEP 5: External Data Evaluation")
        print("=" * 50)
        
        # Load external test data
        X_test_external, y_test_external = self.data_loader.load_test_data()
        
        # Apply feature selection using the fitted pipeline
        X_test_external_selected = self.feature_pipeline.transform(X_test_external)
        
        # Evaluate using the ensemble model
        results = self.ensemble_model.evaluate(X_test_external_selected, y_test_external)
        
        print(f"External Test Accuracy: {results['accuracy']:.4f}")
        
        self._generate_external_evaluation_report(results)
        
        return results
    
    def run_full_pipeline(self) -> dict:
        """Run the complete training and evaluation pipeline."""
        print("\nStarting Human Activity Recognition Pipeline...")
        
        self.load_data()
        self.select_features()
        self.train_model()
        results = self.evaluate_model()
        external_results = self.evaluate_on_external_data()
        
        print("=" * 50)
        print("Pipeline completed successfully!")
        print(f"Results saved to: {self.output_dir}")
        print("=" * 50)
        
        return {'internal_test': results, 'external_test': external_results}
    
    def load_pretrained_model(self, model_path: str) -> None:
        """Load a pretrained model for evaluation only."""
        print(f"Loading pretrained model from: {model_path}")
        
        with open(model_path, 'rb') as f:
            saved_data = pickle.load(f)
        
        # Load the complete components
        self.ensemble_model = saved_data['ensemble_model']
        self.feature_pipeline = saved_data['feature_pipeline']
        
        print("Pretrained model loaded successfully!")
    
    def _plot_activity_distribution(self) -> None:
        """Plot activity distribution for each subject."""
        data = pd.read_csv(self.config.data.train_data_path)
        
        plt.figure(figsize=self.config.plot.figure_size_large)
        sns.countplot(x='subject', hue='Activity', data=data)
        plt.title('Activity Count for Each Subject')
        plt.xlabel('Subject')
        plt.ylabel('Activity Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_path = self.output_dir / 'activity_distribution.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Activity distribution plot saved to: {plot_path}")
    
    def _plot_feature_selection_summary(self) -> None:
        """Plot feature selection summary."""
        # Get feature counts from each step
        correlation_selector = self.feature_pipeline.named_steps['correlation']
        variance_selector = self.feature_pipeline.named_steps['variance']
        rfe_selector = self.feature_pipeline.named_steps['rfe']
        
        stages = ['Original', 'After Correlation', 'After Variance', 'After RFE']
        counts = [
            self.X_train.shape[1],
            self.X_train.shape[1] - len(correlation_selector.features_to_drop_),
            len(variance_selector.feature_names_out_),
            len(rfe_selector.feature_names_out_)
        ]
        
        plt.figure(figsize=self.config.plot.figure_size_medium)
        plt.bar(stages, counts, color=['blue', 'orange', 'green', 'red'])
        plt.title('Feature Selection Pipeline Progress')
        plt.xlabel('Selection Stage')
        plt.ylabel('Number of Features')
        plt.xticks(rotation=45)
        
        for i, v in enumerate(counts):
            plt.text(i, v + 5, str(v), ha='center', va='bottom')
        
        plt.tight_layout()
        
        plot_path = self.output_dir / 'feature_selection_summary.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Feature selection summary saved to: {plot_path}")
    
    def _generate_evaluation_report(self, results: dict) -> None:
        """Generate comprehensive evaluation report."""
        plt.figure(figsize=self.config.plot.figure_size_medium)
        sns.heatmap(
            results['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.data_loader.label_encoder.classes_,
            yticklabels=self.data_loader.label_encoder.classes_
        )
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - Internal Test Set')
        plt.tight_layout()
        
        plot_path = self.output_dir / 'confusion_matrix_internal.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        report_path = self.output_dir / 'evaluation_report_internal.txt'
        with open(report_path, 'w') as f:
            f.write("Human Activity Recognition - Internal Test Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Test Accuracy: {results['accuracy']:.4f}\n\n")
            f.write("Individual Model CV Scores:\n")
            for model_name, score in self.ensemble_model.get_model_scores().items():
                f.write(f"{model_name.upper()}: {score:.4f}\n")
            f.write("\n" + "=" * 50 + "\n")
            f.write("Classification Report:\n")
            f.write(results['classification_report'])
        
        print(f"Internal evaluation report saved to: {report_path}")
    
    def _generate_external_evaluation_report(self, results: dict) -> None:
        """Generate external evaluation report."""
        plt.figure(figsize=self.config.plot.figure_size_medium)
        sns.heatmap(
            results['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Greens',
            xticklabels=self.data_loader.label_encoder.classes_,
            yticklabels=self.data_loader.label_encoder.classes_
        )
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - External Test Set')
        plt.tight_layout()
        
        plot_path = self.output_dir / 'confusion_matrix_external.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        report_path = self.output_dir / 'evaluation_report_external.txt'
        with open(report_path, 'w') as f:
            f.write("Human Activity Recognition - External Test Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"External Test Accuracy: {results['accuracy']:.4f}\n\n")
            f.write("=" * 50 + "\n")
            f.write("Classification Report:\n")
            f.write(results['classification_report'])
        
        print(f"External evaluation report saved to: {report_path}")
    
    def _save_model(self) -> None:
        """Save the trained model and feature pipeline."""
        model_data = {
            'ensemble_model': self.ensemble_model,
            'feature_pipeline': self.feature_pipeline,
            'config': self.config
        }
        
        model_path = self.output_dir / 'har_ensemble_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to: {model_path}")


def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description='Human Activity Recognition Pipeline')
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='data',
        help='Directory containing train.csv (default: data)'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results',
        help='Directory to save results (default: results)'
    )
    
    parser.add_argument(
        '--evaluate_only',
        action='store_true',
        help='Only evaluate using pretrained model'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        help='Path to pretrained model (required if --evaluate_only)'
    )
    
    parser.add_argument(
        '--correlation_threshold',
        type=float,
        default=0.8,
        help='Correlation threshold for feature selection (default: 0.8)'
    )
    
    parser.add_argument(
        '--variance_threshold',
        type=float,
        default=0.04,
        help='Variance threshold for feature selection (default: 0.04)'
    )
    
    parser.add_argument(
        '--rfe_features',
        type=int,
        default=50,
        help='Number of features to select with RFE (default: 50)'
    )
    
    args = parser.parse_args()
    
    if args.evaluate_only and not args.model_path:
        parser.error("--model_path is required when using --evaluate_only")
    
    # Load configuration
    config = get_config()
    
    # Override config with command line arguments
    config.data.train_data_path = os.path.join(args.data_dir, 'train.csv')
    config.data.test_data_path = os.path.join(args.data_dir, 'test.csv')
    config.feature_selection.correlation_threshold = args.correlation_threshold
    config.feature_selection.variance_threshold = args.variance_threshold
    config.feature_selection.rfe_n_features = args.rfe_features
    
    # Initialize pipeline
    pipeline = HARPipeline(config, args.output_dir)
    
    try:
        if args.evaluate_only:
            pipeline.load_pretrained_model(args.model_path)
            pipeline.load_data()
            pipeline.select_features()
            validation_results = pipeline.evaluate_model()
            external_results = pipeline.evaluate_on_external_data()
            
            print(f"\nEvaluation completed!")
            print(f"Validation Accuracy: {validation_results['accuracy']:.4f}")
            print(f"External Test Accuracy: {external_results['accuracy']:.4f}")
            
        else:
            results = pipeline.run_full_pipeline()
            
            print(f"\nTraining completed!")
            print(f"Internal Test Accuracy: {results['internal_test']['accuracy']:.4f}")
            print(f"External Test Accuracy: {results['external_test']['accuracy']:.4f}")
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
