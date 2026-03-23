import argparse
import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, Dict, Any, Union
from scipy.sparse import issparse, csr_matrix

from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

from config.config import get_config, Config
from src.data.data_loader import DataLoader, to_sparse, to_dense, is_sparse
from src.features.feature_selector import FeatureSelectionPipeline
from src.models.ensemble_model import EnsembleModel, EnsembleClassifier


class HARPipeline:
    """
    Main Human Activity Recognition Pipeline.
    
    Implements Facade Pattern: provides a simple interface to complex subsystems.
    Follows Single Responsibility: orchestrates the entire ML pipeline.
    
    Key improvement: Uses sklearn-compatible components throughout, ensuring
    consistency between training and prediction phases.
    
    Supports sparse matrix mode for memory efficiency in high-dimensional
    feature scenarios.
    """
    
    def __init__(self, config: Config, output_dir: str = "results", sparse_mode: bool = False):
        """
        Initialize the HAR pipeline.
        
        Args:
            config (Config): Configuration object
            output_dir (str): Directory to save results
            sparse_mode (bool): If True, use sparse matrices throughout
        """
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.sparse_mode = sparse_mode
        
        self.data_loader = DataLoader(config.data, sparse_output=sparse_mode)
        self.feature_pipeline = FeatureSelectionPipeline.from_config(
            config.feature_selection, 
            sparse_mode=sparse_mode
        )
        self.ensemble_model = EnsembleModel(config.model, sparse_mode=sparse_mode)
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_selected = None
        self.X_test_selected = None
        
        self._full_pipeline: Optional[SklearnPipeline] = None
    
    def load_data(self) -> None:
        """Load and prepare data."""
        print("=" * 50)
        print("STEP 1: Loading Data")
        print("=" * 50)
        
        if self.sparse_mode:
            print("Running in SPARSE mode for memory efficiency")
        
        self.X_train, self.X_test, self.y_train, self.y_test = self.data_loader.load_training_data()
        
        self._plot_activity_distribution()
    
    def select_features(self) -> None:
        """Apply feature selection pipeline."""
        print("=" * 50)
        print("STEP 2: Feature Selection")
        print("=" * 50)
        
        self.X_train_selected = self.feature_pipeline.fit_transform(self.X_train, self.y_train)
        self.X_test_selected = self.feature_pipeline.transform(self.X_test)
        
        if is_sparse(self.X_train_selected):
            print(f"Selected features shape: {self.X_train_selected.shape} (sparse, nnz: {self.X_train_selected.nnz})")
        else:
            print(f"Selected features shape: {self.X_train_selected.shape}")
        
        self._plot_feature_selection_summary()
    
    def train_model(self) -> None:
        """Train the ensemble model."""
        print("=" * 50)
        print("STEP 3: Model Training")
        print("=" * 50)
        
        self.ensemble_model.train(self.X_train_selected, self.y_train)
        
        self._save_model()
    
    def evaluate_model(self) -> dict:
        """Evaluate the model and generate reports."""
        print("=" * 50)
        print("STEP 4: Model Evaluation")
        print("=" * 50)
        
        results = self.ensemble_model.evaluate(self.X_test_selected, self.y_test)
        
        print(f"Test Accuracy: {results['accuracy']:.4f}")
        print("\nIndividual Model Scores:")
        for model_name, score in self.ensemble_model.get_model_scores().items():
            print(f"{model_name.upper()}: {score:.4f}")
        
        self._generate_evaluation_report(results)
        
        return results
    
    def evaluate_on_external_data(self) -> dict:
        """Evaluate on external test data."""
        print("=" * 50)
        print("STEP 5: External Data Evaluation")
        print("=" * 50)
        
        X_test_external, y_test_external = self.data_loader.load_test_data()
        
        X_test_external_selected = self.feature_pipeline.transform(X_test_external)
        
        y_pred_external = self.ensemble_model.predict(X_test_external_selected)
        
        external_results = {
            'accuracy': accuracy_score(y_test_external, y_pred_external),
            'predictions': y_pred_external,
            'confusion_matrix': confusion_matrix(y_test_external, y_pred_external),
            'classification_report': classification_report(y_test_external, y_pred_external)
        }
        
        print(f"External Test Accuracy: {external_results['accuracy']:.4f}")
        
        self._generate_external_evaluation_report(external_results)
        
        return external_results
    
    def run_full_pipeline(self) -> dict:
        """Run the complete training and evaluation pipeline."""
        print("Starting Human Activity Recognition Pipeline...")
        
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
        
        self.ensemble_model = saved_data['model']
        self.feature_pipeline = saved_data['feature_pipeline']
        
        if 'sparse_mode' in saved_data:
            self.sparse_mode = saved_data['sparse_mode']
        
        print("Pretrained model loaded successfully!")
    
    def get_full_pipeline(self) -> SklearnPipeline:
        """
        Get a complete sklearn Pipeline combining feature selection and model.
        
        This is useful for:
        - Cross-validation with proper feature selection
        - Deployment scenarios
        - Ensuring consistency between training and prediction
        
        Returns:
            SklearnPipeline: Complete pipeline from raw features to predictions
        """
        if self._full_pipeline is None:
            self._full_pipeline = SklearnPipeline([
                ('feature_selection', self.feature_pipeline),
                ('ensemble', self.ensemble_model.classifier)
            ])
        return self._full_pipeline
    
    def cross_validate(self, cv: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation using the complete pipeline.
        
        This ensures feature selection is performed within each fold,
        preventing data leakage.
        
        Args:
            cv (int): Number of cross-validation folds
            
        Returns:
            Dict: Cross-validation results
        """
        print("=" * 50)
        print("Cross-Validation")
        print("=" * 50)
        
        if is_sparse(self.X_train):
            X = csr_matrix(np.vstack([self.X_train.toarray(), self.X_test.toarray()]))
        else:
            if hasattr(self.X_train, 'values'):
                X = pd.concat([self.X_train, self.X_test])
            else:
                X = np.vstack([self.X_train, self.X_test])
        
        y = np.concatenate([self.y_train, self.y_test])
        
        pipeline = SklearnPipeline([
            ('feature_selection', FeatureSelectionPipeline.from_config(
                self.config.feature_selection, 
                sparse_mode=self.sparse_mode
            )),
            ('ensemble', EnsembleClassifier.from_config(
                self.config.model, 
                sparse_mode=self.sparse_mode
            ))
        ])
        
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
        
        results = {
            'mean_accuracy': scores.mean(),
            'std_accuracy': scores.std(),
            'fold_scores': scores.tolist()
        }
        
        print(f"Cross-validation accuracy: {results['mean_accuracy']:.4f} (+/- {results['std_accuracy']:.4f})")
        
        return results
    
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
        feature_counts = self.feature_pipeline.get_feature_counts()
        
        stages = ['Original', 'After Correlation', 'After Variance', 'After RFE']
        counts = [
            self.X_train.shape[1],
            self.X_train.shape[1] - feature_counts['correlated_features_removed'],
            feature_counts['variance_features_selected'],
            feature_counts['rfe_features_selected']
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
            f.write("Individual Model Scores:\n")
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
            'model': self.ensemble_model,
            'feature_pipeline': self.feature_pipeline,
            'config': self.config,
            'selected_features': self.feature_pipeline.get_selected_features(),
            'sparse_mode': self.sparse_mode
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
        '--cross_validate',
        action='store_true',
        help='Perform cross-validation with proper feature selection'
    )
    
    parser.add_argument(
        '--sparse',
        action='store_true',
        help='Use sparse matrices for memory efficiency in high-dimensional feature scenarios'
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
    
    config = get_config()
    
    config.data.train_data_path = os.path.join(args.data_dir, 'train.csv')
    config.data.test_data_path = os.path.join(args.data_dir, 'test.csv')  
    config.feature_selection.correlation_threshold = args.correlation_threshold
    config.feature_selection.variance_threshold = args.variance_threshold
    config.feature_selection.rfe_n_features = args.rfe_features
    
    pipeline = HARPipeline(config, args.output_dir, sparse_mode=args.sparse)
    
    try:
        if args.evaluate_only:
            pipeline.load_pretrained_model(args.model_path)
            pipeline.load_data()
            pipeline.select_features()
            validation_results = pipeline.evaluate_model()
            holdout_results = pipeline.evaluate_on_external_data()
            
            print(f"\nEvaluation completed!")
            print(f"Validation Accuracy: {validation_results['accuracy']:.4f}")
            print(f"Holdout Test Accuracy: {holdout_results['accuracy']:.4f}")
            
        else:
            results = pipeline.run_full_pipeline()
            
            if args.cross_validate:
                cv_results = pipeline.cross_validate()
                results['cross_validation'] = cv_results
            
            print(f"\nTraining completed!")
            print(f"Internal Test Accuracy: {results['internal_test']['accuracy']:.4f}")
            print(f"External Test Accuracy: {results['external_test']['accuracy']:.4f}")
    
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
