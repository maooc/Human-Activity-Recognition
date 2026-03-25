# Human Activity Recognition Pipeline

A production-ready machine learning pipeline for classifying human activities using smartphone sensor data. This project demonstrates clean architecture principles, SOLID design patterns, and modern software engineering practices applied to a machine learning workflow.

## 🎯 Project Overview

This pipeline recognizes 6 different human activities:
- **LAYING**
- **SITTING** 
- **STANDING**
- **WALKING**
- **WALKING_DOWNSTAIRS**
- **WALKING_UPSTAIRS**

**Key Achievement:** 95.15% accuracy on holdout test data using an ensemble of XGBoost, SVM, Random Forest, and Logistic Regression models.

## 🏗️ Architecture

The project follows clean architecture principles with clear separation of concerns:

```
├── config/                 # Configuration Management
│   ├── __init__.py
│   └── config.py          # Centralized configuration using dataclasses
├── src/
│   ├── data/              # Data Loading & Preprocessing
│   │   ├── __init__.py
│   │   └── data_loader.py # Data loading, validation, train/test splits
│   ├── features/          # Feature Engineering
│   │   ├── __init__.py
│   │   └── feature_selector.py # Feature selection strategies
│   └── models/            # Machine Learning Models
│       ├── __init__.py
│       └── ensemble_model.py # Ensemble model with hyperparameter tuning
├── main.py               # CLI interface and pipeline orchestration
├── requirements.txt      # Project dependencies
└── README.md            # This file
```

## 📊 Machine Learning Pipeline

### 1. Data Processing
- **Data Loading:** Handles train.csv (7,352 samples) and test.csv (2,947 samples)
- **Data Validation:** Checks for missing values, duplicates, data quality
- **Train/Validation Split:** 80/20 split for model development

### 2. Feature Engineering
Three-stage feature selection pipeline:
- **Correlation Filter:** Removes highly correlated features (threshold: 0.8)
- **Variance Filter:** Removes low-variance features (threshold: 0.04)
- **Recursive Feature Elimination:** Selects top 50 features using Random Forest

**Feature Reduction:** 540 → 142 → 102 → 50 features

### 3. Model Ensemble
- **XGBoost Classifier:** Best individual performer (97.91% CV score)
- **Support Vector Machine:** 96.97% CV score
- **Random Forest:** 96.26% CV score  
- **Logistic Regression:** 94.76% CV score
- **Voting Classifier:** Combines all models with optimized weights [2.2, 2.0, 1.6, 1.8]

### 4. Hyperparameter Optimization
- **RandomizedSearchCV:** 30 iterations, 5-fold cross-validation
- **Automated:** Parameter grids defined in configuration
- **Efficient:** Parallel processing with n_jobs=-1

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd human-activity-recognition

# Install dependencies
pip install -r requirements.txt
```

### Data Setup
Place your data files in the `raw_data/` directory:
```
raw_data/
├── train.csv    # Training dataset (7,352 samples)
└── test.csv     # Holdout test set (2,947 samples)
```

### Basic Usage

#### Full Training Pipeline
```bash
python main.py \
    --data_dir "raw_data" \
    --output_dir "results/experiment_1"
```

#### Evaluation Only (with pretrained model)
```bash
python main.py \
    --data_dir "raw_data" \
    --evaluate_only \
    --model_path "results/experiment_1/har_ensemble_model.pkl" \
    --output_dir "results/evaluation_test"
```

#### Custom Hyperparameters
```bash
python main.py \
    --data_dir "raw_data" \
    --output_dir "results/experiment_2" \
    --correlation_threshold 0.75 \
    --variance_threshold 0.06 \
    --rfe_features 60
```

## 📈 Results & Performance

### Model Performance
- **Validation Accuracy:** 97.28% (20% of train.csv)
- **Holdout Test Accuracy:** 95.15% (test.csv)

### Individual Model Cross-Validation Scores
| Model | CV Score |
|-------|----------|
| XGBoost | 97.91% |
| SVM | 96.97% |
| Random Forest | 96.26% |
| Logistic Regression | 94.76% |

### Output Files
The pipeline generates comprehensive results:
```
results/
├── har_ensemble_model.pkl           # Trained model + feature pipeline
├── activity_distribution.png        # Activity distribution by subject
├── feature_selection_summary.png    # Feature selection progress
├── confusion_matrix_validation.png  # Validation confusion matrix
├── confusion_matrix_holdout.png     # Holdout test confusion matrix
├── evaluation_report_validation.txt # Detailed validation metrics
└── evaluation_report_holdout.txt    # Detailed holdout test metrics
```

## 🧪 Testing

This project includes comprehensive unit and integration tests using the pytest framework.

### Test Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures and pytest configuration
├── fixtures/
│   ├── __init__.py
│   └── dummy_data.py        # Synthetic data generators for testing
├── test_data_loader.py      # Unit tests for data loading module
├── test_feature_selector.py # Unit tests for feature engineering module
├── test_ensemble_model.py   # Unit tests for model training & prediction
└── test_integration.py      # End-to-end integration tests
```

### Running Tests

#### Prerequisites
Install the test dependencies:
```bash
pip install pytest pytest-cov
```

#### Run All Tests
```bash
pytest
```

#### Run with Verbose Output
```bash
pytest -v
```

#### Run Specific Test File
```bash
# Run data loader tests
pytest tests/test_data_loader.py

# Run feature selector tests
pytest tests/test_feature_selector.py

# Run model tests
pytest tests/test_ensemble_model.py

# Run integration tests
pytest tests/test_integration.py
```

#### Run Specific Test Class
```bash
pytest tests/test_data_loader.py::TestDataLoader
```

#### Run Specific Test
```bash
pytest tests/test_data_loader.py::TestDataLoader::test_load_and_clean_data_success
```

#### Run with Coverage Report
```bash
pytest --cov=src --cov-report=html
```

#### Run Tests by Marker
```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration

# Skip slow tests
pytest -m "not slow"
```

### Test Coverage

The test suite covers:

1. **Data Loading Module** (`test_data_loader.py`)
   - Correct loading of sample files
   - Missing value detection and handling
   - Duplicate row detection
   - Feature and label separation
   - Data splitting functionality
   - Label encoding/decoding

2. **Feature Engineering Module** (`test_feature_selector.py`)
   - Correlation-based feature selection
   - Variance-based feature selection
   - Recursive Feature Elimination (RFE)
   - Pipeline integration
   - Output validation (no NaN, correct shapes)

3. **Model Training & Prediction** (`test_ensemble_model.py`)
   - Model factory creation
   - Hyperparameter optimization
   - Ensemble model training
   - Prediction shape validation
   - Evaluation metrics
   - Reproducibility

4. **Integration Tests** (`test_integration.py`)
   - End-to-end pipeline execution
   - Data flow consistency
   - Feature count consistency
   - Output file generation
   - Error handling

### Test Fixtures

The test suite uses synthetic data fixtures located in `tests/fixtures/dummy_data.py`:

- `generate_dummy_train_data()`: Creates minimal training datasets
- `generate_dummy_test_data()`: Creates minimal test datasets
- `generate_data_with_missing_values()`: Creates data with NaN values
- `generate_data_with_duplicates()`: Creates data with duplicate rows
- `generate_data_with_correlated_features()`: Creates data with correlated features
- `generate_data_with_low_variance_features()`: Creates data with low variance features

These fixtures allow tests to run independently without requiring actual data files.

