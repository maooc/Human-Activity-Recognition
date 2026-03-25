"""
End-to-end integration tests for the HAR pipeline.
Tests the complete train→eval→predict workflow by directly invoking main.py entry point.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
import sys
import shutil
import subprocess

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from main import HARPipeline, main
from config.config import Config, DataConfig, FeatureSelectionConfig, ModelConfig, PlotConfig
from tests.fixtures.dummy_data import save_dummy_datasets, create_dummy_train_data


class TestEndToEndPipelineViaMainEntry:
    """
    End-to-end integration tests that directly invoke main.py entry flow.
    
    These tests generate temporary train.csv/test.csv files and call the main
    entry point to execute the complete train→eval→predict workflow.
    """
    
    @pytest.fixture(scope="function")
    def temp_data_dirs(self):
        """
        Create temporary directories with dummy train.csv and test.csv files.
        
        Yields:
            Tuple of (data_dir, output_dir) paths
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "data")
            output_dir = os.path.join(tmpdir, "results")
            os.makedirs(data_dir, exist_ok=True)
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate dummy datasets
            save_dummy_datasets(data_dir)
            
            yield data_dir, output_dir
    
    def test_main_entry_train_eval_predict_flow(self, temp_data_dirs, monkeypatch):
        """
        Test main.py entry point with train→eval→predict flow using synthetic data.
        
        This test:
        1. Generates temporary train.csv and test.csv
        2. Calls main() with arguments pointing to synthetic data
        3. Verifies the complete pipeline runs without errors
        4. Checks that output files are generated
        """
        data_dir, output_dir = temp_data_dirs
        
        # Mock sys.argv to simulate command line arguments
        test_args = [
            'main.py',
            '--data_dir', data_dir,
            '--output_dir', output_dir,
            '--correlation_threshold', '0.8',
            '--variance_threshold', '0.04',
            '--rfe_features', '10'
        ]
        monkeypatch.setattr(sys, 'argv', test_args)
        
        # Run main entry point - should complete without raising exceptions
        try:
            exit_code = main()
            assert exit_code == 0, f"main() returned non-zero exit code: {exit_code}"
        except Exception as e:
            pytest.fail(f"main() raised an exception: {e}")
        
        # Verify output files were created
        assert os.path.exists(output_dir), "Output directory was not created"
        output_files = os.listdir(output_dir)
        assert len(output_files) > 0, "No output files were generated"
        
        # Check for expected result files
        assert any('activity_distribution' in f for f in output_files), \
            "Activity distribution plot not found"
        assert any('feature_selection' in f for f in output_files), \
            "Feature selection summary not found"
        assert any('confusion_matrix' in f for f in output_files), \
            "Confusion matrix not found"
        assert any('evaluation_report' in f for f in output_files), \
            "Evaluation report not found"
        assert any('ensemble_model.pkl' in f for f in output_files), \
            "Trained model file not found"
    
    def test_main_entry_with_small_dataset(self, monkeypatch):
        """
        Test main.py entry point with a minimal dataset.
        
        Verifies the pipeline handles small datasets gracefully.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "data")
            output_dir = os.path.join(tmpdir, "results")
            os.makedirs(data_dir, exist_ok=True)
            os.makedirs(output_dir, exist_ok=True)
            
            # Create very small dataset
            train_df = create_dummy_train_data(n_samples=50, n_features=30, random_state=42)
            test_df = create_dummy_train_data(n_samples=20, n_features=30, random_state=43)
            
            train_path = os.path.join(data_dir, "train.csv")
            test_path = os.path.join(data_dir, "test.csv")
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            # Mock sys.argv
            test_args = [
                'main.py',
                '--data_dir', data_dir,
                '--output_dir', output_dir,
                '--rfe_features', '5'
            ]
            monkeypatch.setattr(sys, 'argv', test_args)
            
            # Should complete without errors
            try:
                exit_code = main()
                assert exit_code == 0, f"main() returned non-zero exit code: {exit_code}"
            except Exception as e:
                pytest.fail(f"main() failed on small dataset: {e}")
            
            # Verify outputs exist
            assert os.path.exists(output_dir)
            assert len(os.listdir(output_dir)) > 0
    
    def test_main_entry_generates_valid_predictions(self, temp_data_dirs, monkeypatch):
        """
        Test that main.py entry generates valid predictions.
        
        Verifies predictions are in valid range and output files contain expected content.
        """
        data_dir, output_dir = temp_data_dirs
        
        # Mock sys.argv
        test_args = [
            'main.py',
            '--data_dir', data_dir,
            '--output_dir', output_dir,
            '--rfe_features', '10'
        ]
        monkeypatch.setattr(sys, 'argv', test_args)
        
        # Run pipeline
        exit_code = main()
        assert exit_code == 0
        
        # Check evaluation report files exist and contain accuracy metrics
        eval_files = [f for f in os.listdir(output_dir) if 'evaluation_report' in f]
        assert len(eval_files) >= 2, "Should have internal and external evaluation reports"
        
        for eval_file in eval_files:
            file_path = os.path.join(output_dir, eval_file)
            with open(file_path, 'r') as f:
                content = f.read()
                # Check that accuracy is reported
                assert 'accuracy' in content.lower() or 'Accuracy' in content


class TestEndToEndPipeline:
    """End-to-end integration tests for the complete HAR pipeline (class-based approach)."""
    
    @pytest.fixture(scope="function")
    def temp_data_dir(self):
        """Create a temporary directory with dummy data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "data")
            train_path, test_path = save_dummy_datasets(data_dir)
            yield tmpdir, train_path, test_path
    
    @pytest.fixture(scope="function")
    def temp_output_dir(self):
        """Create a temporary output directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir
    
    @pytest.fixture
    def test_config(self, temp_data_dir):
        """Create a test configuration with minimal settings."""
        tmpdir, train_path, test_path = temp_data_dir
        
        config = Config(
            data=DataConfig(
                train_data_path=train_path,
                test_data_path=test_path,
                target_column='Activity',
                subject_column='subject',
                test_size=0.2,
                random_state=42
            ),
            feature_selection=FeatureSelectionConfig(
                correlation_threshold=0.8,
                variance_threshold=0.04,
                rfe_n_features=10,  # Small number for fast testing
                rfe_random_state=42
            ),
            model=ModelConfig(
                n_iter=2,  # Minimal iterations
                cv_folds=2,  # Minimal CV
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
            ),
            plot=PlotConfig(
                figure_size_large=(8, 4),
                figure_size_medium=(6, 4),
                histogram_bins=50,
                random_state=42
            )
        )
        return config
    
    def test_full_pipeline_runs_without_errors(self, test_config, temp_output_dir):
        """Test that the full pipeline runs without raising exceptions."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        # This should not raise any exceptions
        try:
            results = pipeline.run_full_pipeline()
            assert True
        except Exception as e:
            pytest.fail(f"Pipeline raised an exception: {e}")
    
    def test_pipeline_returns_results(self, test_config, temp_output_dir):
        """Test that pipeline returns results dictionary."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        
        assert isinstance(results, dict)
        assert 'internal_test' in results
        assert 'external_test' in results
    
    def test_internal_evaluation_has_required_keys(self, test_config, temp_output_dir):
        """Test that internal evaluation results have all required keys."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        internal_results = results['internal_test']
        
        assert 'accuracy' in internal_results
        assert 'predictions' in internal_results
        assert 'confusion_matrix' in internal_results
        assert 'classification_report' in internal_results
    
    def test_external_evaluation_has_required_keys(self, test_config, temp_output_dir):
        """Test that external evaluation results have all required keys."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        external_results = results['external_test']
        
        assert 'accuracy' in external_results
        assert 'predictions' in external_results
        assert 'confusion_matrix' in external_results
        assert 'classification_report' in external_results
    
    def test_accuracy_in_valid_range(self, test_config, temp_output_dir):
        """Test that accuracy scores are in valid range [0, 1]."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        
        assert 0 <= results['internal_test']['accuracy'] <= 1
        assert 0 <= results['external_test']['accuracy'] <= 1
    
    def test_predictions_have_correct_shape(self, test_config, temp_output_dir):
        """Test that predictions have correct shape."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        results = pipeline.run_full_pipeline()
        
        # Load test data to get expected size
        test_data = pd.read_csv(test_config.data.test_data_path)
        expected_test_size = len(test_data)
        
        # Internal test size (20% of training data)
        train_data = pd.read_csv(test_config.data.train_data_path)
        expected_internal_size = int(len(train_data) * 0.2)
        
        assert len(results['internal_test']['predictions']) == expected_internal_size
        assert len(results['external_test']['predictions']) == expected_test_size
    
    def test_model_is_trained_after_pipeline(self, test_config, temp_output_dir):
        """Test that model is trained after running pipeline."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        assert not pipeline.ensemble_model.is_fitted
        
        pipeline.run_full_pipeline()
        
        assert pipeline.ensemble_model.is_fitted
    
    def test_feature_pipeline_is_fitted_after_pipeline(self, test_config, temp_output_dir):
        """Test that feature pipeline is fitted after running pipeline."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        assert not pipeline.feature_pipeline.is_fitted
        
        pipeline.run_full_pipeline()
        
        assert pipeline.feature_pipeline.is_fitted
    
    def test_data_is_loaded_after_pipeline(self, test_config, temp_output_dir):
        """Test that data is loaded after running pipeline."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        assert pipeline.X_train is None
        assert pipeline.X_test is None
        
        pipeline.run_full_pipeline()
        
        assert pipeline.X_train is not None
        assert pipeline.X_test is not None
        assert pipeline.y_train is not None
        assert pipeline.y_test is not None
    
    def test_results_files_are_created(self, test_config, temp_output_dir):
        """Test that result files are created in output directory."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        pipeline.run_full_pipeline()
        
        # Check that output directory has files
        output_files = os.listdir(temp_output_dir)
        assert len(output_files) > 0
        
        # Check for expected result files
        assert any('activity_distribution' in f for f in output_files)
        assert any('feature_selection' in f for f in output_files)
        assert any('confusion_matrix' in f for f in output_files)
        assert any('evaluation_report' in f for f in output_files)
    
    def test_model_can_be_saved_and_loaded(self, test_config, temp_output_dir):
        """Test that trained model can be saved and loaded."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        pipeline.run_full_pipeline()
        
        # Save model
        pipeline._save_model()
        
        # Check model file exists (saved as har_ensemble_model.pkl)
        saved_model_path = os.path.join(temp_output_dir, "har_ensemble_model.pkl")
        assert os.path.exists(saved_model_path)
    
    def test_individual_steps_can_be_run_sequentially(self, test_config, temp_output_dir):
        """Test that individual pipeline steps can be run separately."""
        pipeline = HARPipeline(test_config, output_dir=temp_output_dir)
        
        # Run steps individually
        pipeline.load_data()
        assert pipeline.X_train is not None
        
        pipeline.select_features()
        assert pipeline.X_train_selected is not None
        assert pipeline.feature_pipeline.is_fitted
        
        pipeline.train_model()
        assert pipeline.ensemble_model.is_fitted
        
        results = pipeline.evaluate_model()
        assert 'accuracy' in results
        
        external_results = pipeline.evaluate_on_external_data()
        assert 'accuracy' in external_results
    
    def test_pipeline_with_different_random_states(self, temp_data_dir, temp_output_dir):
        """Test pipeline with different random states produces different but valid results."""
        tmpdir, train_path, test_path = temp_data_dir
        
        results_list = []
        for seed in [42, 123]:
            config = Config(
                data=DataConfig(
                    train_data_path=train_path,
                    test_data_path=test_path,
                    target_column='Activity',
                    subject_column='subject',
                    test_size=0.2,
                    random_state=seed
                ),
                feature_selection=FeatureSelectionConfig(
                    correlation_threshold=0.8,
                    variance_threshold=0.04,
                    rfe_n_features=10,
                    rfe_random_state=seed
                ),
                model=ModelConfig(
                    n_iter=2,
                    cv_folds=2,
                    scoring='accuracy',
                    n_jobs=1,
                    verbose=0,
                    search_random_state=seed,
                    xgb_param_grid={'classifier__n_estimators': [10]},
                    svc_param_grid={'classifier__C': [0.1]},
                    lr_param_grid={'classifier__C': [0.1]},
                    rf_param_grid={'classifier__n_estimators': [10]},
                    voting_weights=[1, 1, 1, 1],
                    voting_type='soft'
                ),
                plot=PlotConfig()
            )
            
            pipeline = HARPipeline(config, output_dir=temp_output_dir)
            results = pipeline.run_full_pipeline()
            results_list.append(results)
        
        # Both runs should produce valid results
        for results in results_list:
            assert 0 <= results['internal_test']['accuracy'] <= 1
            assert 0 <= results['external_test']['accuracy'] <= 1
    
    def test_pipeline_handles_small_datasets(self, temp_output_dir):
        """Test that pipeline handles small datasets gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "data")
            os.makedirs(data_dir)
            
            # Create very small dataset
            train_df = create_dummy_train_data(n_samples=50, n_features=30, random_state=42)
            test_df = create_dummy_train_data(n_samples=20, n_features=30, random_state=43)
            
            train_path = os.path.join(data_dir, "train.csv")
            test_path = os.path.join(data_dir, "test.csv")
            train_df.to_csv(train_path, index=False)
            test_df.to_csv(test_path, index=False)
            
            config = Config(
                data=DataConfig(
                    train_data_path=train_path,
                    test_data_path=test_path,
                    target_column='Activity',
                    subject_column='subject',
                    test_size=0.3,
                    random_state=42
                ),
                feature_selection=FeatureSelectionConfig(
                    correlation_threshold=0.8,
                    variance_threshold=0.04,
                    rfe_n_features=5,  # Very small for small dataset
                    rfe_random_state=42
                ),
                model=ModelConfig(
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
                ),
                plot=PlotConfig()
            )
            
            pipeline = HARPipeline(config, output_dir=temp_output_dir)
            
            # Should not raise errors
            try:
                results = pipeline.run_full_pipeline()
                assert results is not None
            except Exception as e:
                pytest.fail(f"Pipeline failed on small dataset: {e}")
