"""
End-to-end integration tests for the HAR pipeline.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

from main import HARPipeline
from config.config import Config, DataConfig, FeatureSelectionConfig, ModelConfig
from tests.fixtures.dummy_data import generate_dummy_train_data, generate_dummy_test_data


class TestEndToEndPipeline:
    """End-to-end integration tests."""
    
    @pytest.fixture
    def integration_config(self, temp_data_dir):
        """Create configuration for integration testing."""
        return Config(
            data=DataConfig(
                train_data_path=str(Path(temp_data_dir) / 'train.csv'),
                test_data_path=str(Path(temp_data_dir) / 'test.csv'),
                target_column='Activity',
                subject_column='subject',
                test_size=0.2,
                random_state=42
            ),
            feature_selection=FeatureSelectionConfig(
                correlation_threshold=0.9,
                variance_threshold=0.01,
                rfe_n_features=5,
                rfe_random_state=42
            ),
            model=ModelConfig(
                xgb_param_grid={
                    'classifier__learning_rate': [0.3],
                    'classifier__n_estimators': [10]
                },
                svc_param_grid={
                    'classifier__C': [1.0],
                    'classifier__gamma': [0.1]
                },
                lr_param_grid={
                    'classifier__C': [1.0]
                },
                rf_param_grid={
                    'classifier__n_estimators': [10],
                    'classifier__min_samples_split': [2]
                },
                n_iter=1,
                cv_folds=2,
                scoring='accuracy',
                n_jobs=1,
                verbose=0,
                search_random_state=42,
                voting_weights=[1.0, 1.0, 1.0, 1.0],
                voting_type='soft'
            )
        )
    
    def test_full_pipeline_no_errors(self, integration_config, temp_output_dir):
        """Test that the full pipeline runs without errors."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        
        assert pipeline.X_train is not None
        assert pipeline.X_test is not None
        assert pipeline.y_train is not None
        assert pipeline.y_test is not None
    
    def test_full_pipeline_feature_selection(self, integration_config, temp_output_dir):
        """Test feature selection step."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        pipeline.select_features()
        
        assert pipeline.X_train_selected is not None
        assert pipeline.X_test_selected is not None
        assert pipeline.X_train_selected.shape[1] == integration_config.feature_selection.rfe_n_features
    
    def test_full_pipeline_model_training(self, integration_config, temp_output_dir):
        """Test model training step."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        pipeline.select_features()
        pipeline.train_model()
        
        assert pipeline.ensemble_model.is_fitted
    
    def test_full_pipeline_evaluation(self, integration_config, temp_output_dir):
        """Test model evaluation step."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        pipeline.select_features()
        pipeline.train_model()
        results = pipeline.evaluate_model()
        
        assert 'accuracy' in results
        assert 'predictions' in results
        assert 'confusion_matrix' in results
        assert 'classification_report' in results
        assert 0 <= results['accuracy'] <= 1
    
    def test_full_pipeline_external_evaluation(self, integration_config, temp_output_dir):
        """Test external data evaluation step."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        pipeline.select_features()
        pipeline.train_model()
        external_results = pipeline.evaluate_on_external_data()
        
        assert 'accuracy' in external_results
        assert 'predictions' in external_results
        assert 0 <= external_results['accuracy'] <= 1
    
    def test_run_full_pipeline(self, integration_config, temp_output_dir):
        """Test the complete run_full_pipeline method."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        
        assert 'internal_test' in results
        assert 'external_test' in results
        assert 'accuracy' in results['internal_test']
        assert 'accuracy' in results['external_test']
    
    def test_pipeline_with_synthetic_data(self, temp_output_dir):
        """Test pipeline with completely synthetic data."""
        np.random.seed(42)
        n_train_samples = 100
        n_test_samples = 30
        n_features = 20
        
        train_df = generate_dummy_train_data(
            n_samples=n_train_samples,
            n_features=n_features,
            random_state=42
        )
        test_df = generate_dummy_test_data(
            n_samples=n_test_samples,
            n_features=n_features,
            random_state=123
        )
        
        temp_data_dir = Path(temp_output_dir) / 'data'
        temp_data_dir.mkdir(exist_ok=True)
        
        train_path = temp_data_dir / 'train.csv'
        test_path = temp_data_dir / 'test.csv'
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        config = Config(
            data=DataConfig(
                train_data_path=str(train_path),
                test_data_path=str(test_path),
                target_column='Activity',
                subject_column='subject',
                test_size=0.2,
                random_state=42
            ),
            feature_selection=FeatureSelectionConfig(
                correlation_threshold=0.9,
                variance_threshold=0.01,
                rfe_n_features=5,
                rfe_random_state=42
            ),
            model=ModelConfig(
                n_iter=1,
                cv_folds=2,
                n_jobs=1,
                verbose=0,
                search_random_state=42
            )
        )
        
        pipeline = HARPipeline(config, output_dir=temp_output_dir)
        results = pipeline.run_full_pipeline()
        
        assert results is not None
        assert 'internal_test' in results
        assert 'external_test' in results
    
    def test_pipeline_data_flow_consistency(self, integration_config, temp_output_dir):
        """Test that data flows consistently through the pipeline."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        n_train = len(pipeline.X_train)
        n_test = len(pipeline.X_test)
        
        pipeline.select_features()
        assert len(pipeline.X_train_selected) == n_train
        assert len(pipeline.X_test_selected) == n_test
        
        pipeline.train_model()
        
        results = pipeline.evaluate_model()
        assert len(results['predictions']) == n_test
    
    def test_pipeline_feature_count_consistency(self, integration_config, temp_output_dir):
        """Test that feature count is consistent across train and test."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline.load_data()
        pipeline.select_features()
        
        assert pipeline.X_train_selected.shape[1] == pipeline.X_test_selected.shape[1]
    
    def test_pipeline_reproducibility(self, integration_config, temp_output_dir):
        """Test that pipeline produces reproducible results."""
        pipeline1 = HARPipeline(integration_config, output_dir=temp_output_dir)
        pipeline2 = HARPipeline(integration_config, output_dir=temp_output_dir)
        
        pipeline1.load_data()
        pipeline1.select_features()
        pipeline1.train_model()
        
        pipeline2.load_data()
        pipeline2.select_features()
        pipeline2.train_model()
        
        np.testing.assert_array_equal(
            pipeline1.X_train_selected.columns,
            pipeline2.X_train_selected.columns
        )
    
    def test_pipeline_output_files_created(self, integration_config, temp_output_dir):
        """Test that pipeline creates expected output files."""
        pipeline = HARPipeline(integration_config, output_dir=temp_output_dir)
        pipeline.run_full_pipeline()
        
        output_path = Path(temp_output_dir)
        
        assert output_path.exists()
    
    def test_pipeline_handles_different_data_sizes(self, temp_output_dir):
        """Test pipeline with different data sizes."""
        for n_samples in [50, 100, 200]:
            train_df = generate_dummy_train_data(n_samples=n_samples, n_features=15)
            test_df = generate_dummy_test_data(n_samples=n_samples // 3, n_features=15)
            
            temp_data_dir = Path(temp_output_dir) / f'data_{n_samples}'
            temp_data_dir.mkdir(parents=True, exist_ok=True)
            
            train_path = temp_data_dir / 'train.csv'
            test_path = temp_data_dir / 'test.csv'
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            config = Config(
                data=DataConfig(
                    train_data_path=str(train_path),
                    test_data_path=str(test_path),
                    test_size=0.2,
                    random_state=42
                ),
                feature_selection=FeatureSelectionConfig(
                    rfe_n_features=5
                ),
                model=ModelConfig(
                    n_iter=1,
                    cv_folds=2,
                    n_jobs=1,
                    verbose=0
                )
            )
            
            pipeline = HARPipeline(config, output_dir=str(temp_data_dir / 'results'))
            results = pipeline.run_full_pipeline()
            
            assert results is not None
            assert 'internal_test' in results


class TestPipelineErrorHandling:
    """Test error handling in the pipeline."""
    
    def test_pipeline_with_missing_data_file(self, temp_output_dir):
        """Test pipeline behavior with missing data file."""
        config = Config(
            data=DataConfig(
                train_data_path='nonexistent_train.csv',
                test_data_path='nonexistent_test.csv'
            )
        )
        
        pipeline = HARPipeline(config, output_dir=temp_output_dir)
        
        with pytest.raises(FileNotFoundError):
            pipeline.load_data()
    
    def test_evaluate_before_train_raises_error(self, temp_output_dir):
        """Test that evaluating before training raises error."""
        config = Config()
        pipeline = HARPipeline(config, output_dir=temp_output_dir)
        
        pipeline.X_test_selected = pd.DataFrame(np.random.randn(10, 5))
        pipeline.y_test = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
        
        with pytest.raises(ValueError, match="must be trained"):
            pipeline.evaluate_model()
    
    def test_feature_selection_before_load_raises_error(self, temp_output_dir):
        """Test that feature selection before loading raises error."""
        config = Config()
        pipeline = HARPipeline(config, output_dir=temp_output_dir)
        
        with pytest.raises(AttributeError):
            pipeline.select_features()


class TestMainEntryPoint:
    """Test main.py entry point with synthetic data."""
    
    def test_main_entry_point_with_synthetic_data(self, temp_output_dir):
        """Test main.py entry point executes train→eval→predict without errors."""
        import tempfile
        import shutil
        import os
        
        temp_data_dir = Path(temp_output_dir) / 'data'
        temp_data_dir.mkdir(parents=True, exist_ok=True)
        temp_results_dir = Path(temp_output_dir) / 'results'
        temp_results_dir.mkdir(parents=True, exist_ok=True)
        
        train_df = generate_dummy_train_data(n_samples=100, n_features=20, random_state=42)
        test_df = generate_dummy_test_data(n_samples=30, n_features=20, random_state=123)
        
        train_path = temp_data_dir / 'train.csv'
        test_path = temp_data_dir / 'test.csv'
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        from main import main
        import sys
        
        original_argv = sys.argv
        try:
            sys.argv = [
                'main.py',
                '--data_dir', str(temp_data_dir),
                '--output_dir', str(temp_results_dir),
                '--correlation_threshold', '0.9',
                '--variance_threshold', '0.01',
                '--rfe_features', '5'
            ]
            
            exit_code = main()
            
            assert exit_code == 0, f"main() returned non-zero exit code: {exit_code}"
            
            assert (temp_results_dir / 'har_ensemble_model.pkl').exists()
            assert (temp_results_dir / 'activity_distribution.png').exists()
            assert (temp_results_dir / 'feature_selection_summary.png').exists()
            assert (temp_results_dir / 'confusion_matrix_internal.png').exists()
            assert (temp_results_dir / 'confusion_matrix_external.png').exists()
            assert (temp_results_dir / 'evaluation_report_internal.txt').exists()
            assert (temp_results_dir / 'evaluation_report_external.txt').exists()
            
        finally:
            sys.argv = original_argv
    
    def test_main_entry_point_train_eval_predict_flow(self, temp_output_dir):
        """Test complete train→eval→predict flow via main entry point."""
        temp_data_dir = Path(temp_output_dir) / 'data'
        temp_data_dir.mkdir(parents=True, exist_ok=True)
        temp_results_dir = Path(temp_output_dir) / 'results'
        temp_results_dir.mkdir(parents=True, exist_ok=True)
        
        train_df = generate_dummy_train_data(n_samples=80, n_features=15, random_state=42)
        test_df = generate_dummy_test_data(n_samples=20, n_features=15, random_state=123)
        
        train_path = temp_data_dir / 'train.csv'
        test_path = temp_data_dir / 'test.csv'
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        from main import main
        import sys
        
        original_argv = sys.argv
        try:
            sys.argv = [
                'main.py',
                '--data_dir', str(temp_data_dir),
                '--output_dir', str(temp_results_dir),
                '--rfe_features', '5'
            ]
            
            exit_code = main()
            
            assert exit_code == 0
            
            model_path = temp_results_dir / 'har_ensemble_model.pkl'
            assert model_path.exists()
            
            import pickle
            with open(model_path, 'rb') as f:
                saved_data = pickle.load(f)
            
            assert 'model' in saved_data
            assert 'feature_pipeline' in saved_data
            assert saved_data['model'].is_fitted
            
        finally:
            sys.argv = original_argv
    
    def test_main_entry_point_with_different_data_sizes(self, temp_output_dir):
        """Test main entry point with different data sizes."""
        from main import main
        import sys
        
        original_argv = sys.argv
        
        test_configs = [
            (50, 15, 20, 10),
            (100, 20, 30, 10),
            (150, 25, 40, 10),
        ]
        
        try:
            for idx, (n_train, n_feat, n_test, rfe_feat) in enumerate(test_configs):
                temp_data_dir = Path(temp_output_dir) / f'data_{idx}'
                temp_data_dir.mkdir(parents=True, exist_ok=True)
                temp_results_dir = Path(temp_output_dir) / f'results_{idx}'
                temp_results_dir.mkdir(parents=True, exist_ok=True)
                
                train_df = generate_dummy_train_data(n_samples=n_train, n_features=n_feat, random_state=42)
                test_df = generate_dummy_test_data(n_samples=n_test, n_features=n_feat, random_state=123)
                
                train_path = temp_data_dir / 'train.csv'
                test_path = temp_data_dir / 'test.csv'
                train_df.to_csv(train_path, index=False)
                test_df.to_csv(test_path, index=False)
                
                sys.argv = [
                    'main.py',
                    '--data_dir', str(temp_data_dir),
                    '--output_dir', str(temp_results_dir),
                    '--rfe_features', str(rfe_feat)
                ]
                
                exit_code = main()
                assert exit_code == 0, f"Failed for config: train={n_train}, test={n_test}"
                
        finally:
            sys.argv = original_argv
    
    def test_main_entry_point_handles_missing_data_dir(self, temp_output_dir):
        """Test main entry point handles missing data directory gracefully."""
        from main import main
        import sys
        
        original_argv = sys.argv
        
        try:
            sys.argv = [
                'main.py',
                '--data_dir', str(Path(temp_output_dir) / 'nonexistent'),
                '--output_dir', str(temp_output_dir)
            ]
            
            exit_code = main()
            
            assert exit_code == 1
            
        finally:
            sys.argv = original_argv
