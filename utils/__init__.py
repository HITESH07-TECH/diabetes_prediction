# Utility functions for diabetes prediction project

# This module contains:
# - Data loading and preprocessing helpers
# - Model training and evaluation utilities  
# - Visualization functions
# - XAI helper functions

# Import data utilities
from .data_utils import (
    load_data,
    validate_data,
    clean_data,
    engineer_features,
    apply_smote,
    preprocess_features,
    split_data
)

# Import model utilities
from .model_utils import (
    train_model,
    evaluate_model,
    save_model,
    load_model,
    cross_validate_model,
    create_ensemble_models,
    tune_xgboost_optuna
)

# Import visualization utilities
from .visualization_utils import (
    plot_correlation_matrix,
    plot_distribution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_multiple_roc_curves,
    create_dashboard,
    plot_feature_importance
)

# Import XAI utilities
from .xai_utils import (
    generate_shap_explanations,
    generate_lime_explanations,
    plot_feature_importance as xai_plot_importance,
    explain_prediction,
    create_partial_dependence_plots
)

__all__ = [
    # Data utilities
    'load_data', 'validate_data', 'clean_data', 'engineer_features',
    'apply_smote', 'preprocess_features', 'split_data',
    
    # Model utilities
    'train_model', 'evaluate_model', 'save_model', 'load_model',
    'cross_validate_model', 'create_ensemble_models', 'tune_xgboost_optuna',
    
    # Visualization utilities
    'plot_correlation_matrix', 'plot_distribution', 'plot_confusion_matrix',
    'plot_roc_curve', 'plot_multiple_roc_curves', 'create_dashboard',
    'plot_feature_importance',
    
    # XAI utilities
    'generate_shap_explanations', 'generate_lime_explanations', 
    'xai_plot_importance', 'explain_prediction', 'create_partial_dependence_plots'
]
