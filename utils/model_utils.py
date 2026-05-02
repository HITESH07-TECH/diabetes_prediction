# Model utilities for diabetes prediction project
import pandas as pd
import numpy as np
import joblib
import datetime
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")
import warnings
warnings.filterwarnings('ignore')

def train_model(model_type, X_train, y_train, hyperparameter_tuning=True, random_state=42):
    """
    Train a machine learning model with optional hyperparameter tuning
    
    Args:
        model_type (str): Type of model to train
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        hyperparameter_tuning (bool): Whether to perform hyperparameter tuning
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (trained_model, best_params) Trained model and best parameters
    """
    print(f"🔧 Training {model_type}...")
    
    # Define models and their parameter grids
    models_config = {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=1000, random_state=random_state),
            'params': {
                'C': [0.1, 1, 10],
                'solver': ['liblinear', 'lbfgs']
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=random_state),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'SVM': {
            'model': SVC(probability=True, random_state=random_state),
            'params': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
        },
        'K-Nearest Neighbors': {
            'model': KNeighborsClassifier(),
            'params': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance']
            }
        },
        'Naive Bayes': {
            'model': GaussianNB(),
            'params': {}  # No hyperparameters to tune
        }
    }

    if XGBOOST_AVAILABLE:
        models_config['XGBoost'] = {
            'model': XGBClassifier(random_state=random_state, eval_metric='logloss',
                                   use_label_encoder=False),
            'params': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.7, 0.8, 1.0],
                'colsample_bytree': [0.7, 0.8, 1.0],
            }
        }
    
    if model_type not in models_config:
        raise ValueError(f"Model type '{model_type}' not supported. Choose from: {list(models_config.keys())}")
    
    config = models_config[model_type]
    model = config['model']
    params = config['params']
    
    if hyperparameter_tuning and params:
        # Perform hyperparameter tuning
        search = RandomizedSearchCV(
            model, params, n_iter=50, cv=5,
            scoring='f1', random_state=random_state, n_jobs=-1
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
        print(f"   ✅ Best F1-Score: {search.best_score_:.4f}")
        print(f"   🔧 Best Parameters: {best_params}")
    else:
        # Train without tuning
        model.fit(X_train, y_train)
        best_model = model
        best_params = {}
        print(f"   ✅ Model trained successfully")
    
    return best_model, best_params

def evaluate_model(model, X_test, y_test, threshold=0.5):
    """
    Evaluate model performance using multiple metrics.

    Args:
        model: Trained model to evaluate
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test target
        threshold (float): Decision threshold (default 0.5)

    Returns:
        dict: Dictionary containing evaluation metrics
    """
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Apply custom threshold if probabilities are available, else use model's default
    if y_prob is not None and threshold != 0.5:
        y_pred = (y_prob >= threshold).astype(int)
    else:
        y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_prob) if y_prob is not None else None,
        'predictions': y_pred,
        'probabilities': y_prob,
        'threshold': threshold
    }

    print(f"   ✅ {type(model).__name__}: F1 = {metrics['f1']:.4f}, Accuracy = {metrics['accuracy']:.4f} (threshold={threshold})")
    return metrics

def save_model(model, filepath, metadata=None):
    """
    Save trained model to file with versioning metadata.

    Args:
        model: Trained model to save
        filepath (str): Path to save the model
        metadata (dict): Additional metadata to save
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    joblib.dump(model, filepath)
    print(f"   ✅ Model saved to {filepath}")

    # Build versioned metadata
    version_info = {
        'model_type': type(model).__name__,
        'saved_at': datetime.datetime.now().isoformat(),
        'filepath': filepath,
    }
    if metadata:
        version_info.update(metadata)

    metadata_path = filepath.replace('.pkl', '_metadata.pkl')
    joblib.dump(version_info, metadata_path)
    print(f"   ✅ Metadata saved to {metadata_path}")

def load_model(filepath):
    """
    Load trained model from file
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"✅ Model loaded from {filepath}")
    return model

def cross_validate_model(model, X, y, cv=5, scoring='accuracy'):
    """
    Perform cross-validation on model
    
    Args:
        model: Model to evaluate
        X (pd.DataFrame): Features
        y (pd.Series): Target
        cv (int): Number of cross-validation folds
        scoring (str): Scoring metric
        
    Returns:
        dict: Cross-validation results
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    
    results = {
        'scores': scores,
        'mean_score': scores.mean(),
        'std_score': scores.std(),
        'cv': cv,
        'scoring': scoring
    }
    
    print(f"🔄 Cross-validation results ({cv}-fold, {scoring}):")
    print(f"   Mean: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
    
    return results

def create_ensemble_models(models_dict, X_train, y_train, ensemble_types=['voting', 'stacking']):
    """
    Create ensemble models from base models
    
    Args:
        models_dict (dict): Dictionary of trained models
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        ensemble_types (list): Types of ensembles to create
        
    Returns:
        dict: Dictionary of ensemble models
    """
    ensemble_models = {}
    
    # Prepare estimators for ensembles
    estimators = [(name.lower().replace(' ', '_'), model) 
                  for name, model in models_dict.items()]
    
    print("🎭 Creating Ensemble Models:")
    
    if 'voting' in ensemble_types:
        # Voting Ensemble (Soft Voting)
        print("\n🗳️ Soft Voting Ensemble:")
        voting_ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft'
        )
        voting_ensemble.fit(X_train, y_train)
        ensemble_models['Voting Ensemble'] = voting_ensemble
        print(f"   ✅ Voting Ensemble created")
    
    if 'stacking' in ensemble_types:
        # Stacking Ensemble
        print("\n📚 Stacking Ensemble:")
        stacking_ensemble = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(random_state=42),
            cv=3
        )
        stacking_ensemble.fit(X_train, y_train)
        ensemble_models['Stacking Ensemble'] = stacking_ensemble
        print(f"   ✅ Stacking Ensemble created")

    return ensemble_models


def tune_xgboost_optuna(X_train, y_train, n_trials=100, random_state=42):
    """
    Tune XGBoost hyperparameters using Optuna Bayesian optimisation (TPE sampler).
    Optimises for F1-score via 5-fold stratified cross-validation.

    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training labels
        n_trials (int): Number of Optuna trials (default 100)
        random_state (int): Seed for reproducibility

    Returns:
        tuple: (best_model, best_params) — fitted XGBClassifier and its params dict
    """
    try:
        import optuna
        from xgboost import XGBClassifier
        from sklearn.model_selection import cross_val_score
    except ImportError as e:
        print(f"❌ Missing dependency: {e}. Run: pip install optuna xgboost")
        return None, {}

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            'n_estimators':     trial.suggest_int('n_estimators', 100, 500),
            'max_depth':        trial.suggest_int('max_depth', 3, 10),
            'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma':            trial.suggest_float('gamma', 0.0, 5.0),
            'random_state':     random_state,
            'eval_metric':      'logloss',
            'use_label_encoder': False,
        }
        model = XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params.copy()
    best_params.update({
        'random_state': random_state,
        'eval_metric': 'logloss',
        'use_label_encoder': False,
    })

    best_model = XGBClassifier(**best_params)
    best_model.fit(X_train, y_train)

    print(f"✅ Optuna best CV F1: {study.best_value:.4f}")
    print(f"🔧 Best params: {best_params}")
    return best_model, best_params
