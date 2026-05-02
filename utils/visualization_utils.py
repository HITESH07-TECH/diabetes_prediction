# Visualization utilities for diabetes prediction project
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
try:
    plt.style.use('seaborn-v0_8')
except OSError:
    plt.style.use('seaborn-v0_8-whitegrid') if 'seaborn-v0_8-whitegrid' in plt.style.available else None
sns.set_palette("husl")

def plot_correlation_matrix(df, figsize=(12, 8), title='Feature Correlation Matrix'):
    """
    Plot correlation matrix heatmap
    
    Args:
        df (pd.DataFrame): Dataset to analyze
        figsize (tuple): Figure size
        title (str): Plot title
        
    Returns:
        matplotlib.figure.Figure: The correlation plot
    """
    # Calculate correlation matrix
    correlation_matrix = df.corr()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='both', which='major', labelsize=10)
    
    plt.tight_layout()
    return fig

def plot_distribution(df, features=None, hue='Outcome', figsize=(20, 15)):
    """
    Plot feature distributions with KDE
    
    Args:
        df (pd.DataFrame): Dataset to plot
        features (list): List of features to plot (None for all numeric)
        hue (str): Column to color by
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: The distribution plot
    """
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns.tolist()
        if hue in features:
            features.remove(hue)
    
    # Calculate subplot grid
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(features):
        if i < len(axes):
            # Create histogram with KDE
            sns.histplot(data=df, x=feature, kde=True, ax=axes[i], 
                        hue=hue, alpha=0.7)
            axes[i].set_title(f'{feature} Distribution', fontsize=12, fontweight='bold')
            axes[i].set_xlabel(feature, fontsize=10)
            axes[i].set_ylabel('Frequency', fontsize=10)
            axes[i].grid(alpha=0.3)
    
    # Remove empty subplots
    for i in range(n_features, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    return fig

def plot_confusion_matrix(y_true, y_pred, class_names=None, figsize=(8, 6)):
    """
    Plot confusion matrix heatmap
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        class_names (list): Names of classes
        figsize (tuple): Figure size
        
    Returns:
        tuple: (fig, ax) Figure and axis objects
    """
    if class_names is None:
        class_names = ['Class 0', 'Class 1']
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, 
               square=True, cbar_kws={'shrink': 0.8})
    ax.set_title('Confusion Matrix', fontweight='bold', fontsize=12)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    
    # Add interpretation
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp
    ax.text(0.5, -0.15, f'TP: {tp} ({tp/total:.1%}) | FN: {fn} ({fn/total:.1%})\nFP: {fp} ({fp/total:.1%}) | TN: {tn} ({tn/total:.1%})', 
            ha='center', va='top', transform=ax.transAxes, fontsize=10)
    
    plt.tight_layout()
    return fig, ax

def plot_roc_curve(y_true, y_prob, model_name='Model', figsize=(8, 6)):
    """
    Plot ROC curve with AUC score
    
    Args:
        y_true (array): True labels
        y_prob (array): Predicted probabilities
        model_name (str): Name of the model
        figsize (tuple): Figure size
        
    Returns:
        tuple: (fig, ax) Figure and axis objects
    """
    from sklearn.metrics import roc_auc_score
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)
    
    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'ROC Curve - {model_name}', fontweight='bold', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig, ax

def plot_multiple_roc_curves(models_data, figsize=(10, 8)):
    """
    Plot multiple ROC curves on same graph
    
    Args:
        models_data (dict): Dictionary with model names as keys and (y_true, y_prob) as values
        figsize (tuple): Figure size
        
    Returns:
        tuple: (fig, ax) Figure and axis objects
    """
    from sklearn.metrics import roc_curve, roc_auc_score
    fig, ax = plt.subplots(figsize=figsize)
    for model_name, (y_true, y_prob) in models_data.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_score = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc_score:.3f})')
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Model Comparison', fontweight='bold', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig, ax

def create_dashboard(metrics_df, figsize=(16, 10)):
    """
    Create comprehensive model performance dashboard
    
    Args:
        metrics_df (pd.DataFrame): DataFrame with model metrics
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: The dashboard figure
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Overall metrics comparison
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
    available_metrics = [m for m in metrics_to_plot if m in metrics_df.columns]
    
    if available_metrics:
        metrics_df[available_metrics].plot(kind='bar', ax=ax1, colormap='viridis')
        ax1.set_title('Model Performance Metrics Comparison', fontweight='bold', fontsize=12)
        ax1.set_ylabel('Score')
        ax1.set_xlabel('Model')
        ax1.legend(title='Metrics', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(axis='y', alpha=0.3)
    
    # 2. ROC-AUC comparison (if available)
    if 'roc_auc' in metrics_df.columns:
        roc_data = metrics_df['roc_auc'].dropna()
        models = roc_data.index
        scores = roc_data.values
        bars = ax2.bar(models, scores, color='gold', alpha=0.7)
        ax2.set_title('ROC-AUC Scores', fontweight='bold', fontsize=12)
        ax2.set_ylabel('ROC-AUC Score')
        ax2.set_xlabel('Model')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim(0, 1)
        
        # Add values on bars
        for bar, score in zip(bars, scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Precision vs Recall scatter plot
    if 'precision' in metrics_df.columns and 'recall' in metrics_df.columns:
        precision_data = metrics_df['precision']
        recall_data = metrics_df['recall']
        
        models = precision_data.index
        precisions = precision_data.values
        recalls = recall_data.values
        
        scatter = ax3.scatter(precisions, recalls, s=100, alpha=0.7, c=range(len(models)), cmap='rainbow')
        ax3.set_title('Precision vs Recall Trade-off', fontweight='bold', fontsize=12)
        ax3.set_xlabel('Precision')
        ax3.set_ylabel('Recall')
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        
        # Add model labels
        for i, model in enumerate(models):
            ax3.annotate(model, (precisions[i], recalls[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    # 4. F1-score ranking
    if 'f1' in metrics_df.columns:
        f1_data = metrics_df['f1'].sort_values(ascending=False)
        models_f1 = f1_data.index
        f1_scores = f1_data.values
        
        bars = ax4.barh(models_f1, f1_scores, color='lightcoral', alpha=0.7)
        ax4.set_title('F1-Score Ranking', fontweight='bold', fontsize=12)
        ax4.set_xlabel('F1-Score')
        ax4.set_ylabel('Model')
        ax4.grid(axis='x', alpha=0.3)
        ax4.set_xlim(0, 1)
        
        # Add values on bars
        for bar, score in zip(bars, f1_scores):
            ax4.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{score:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_feature_importance(importance_df, figsize=(12, 8), title='Feature Importance'):
    """
    Plot feature importance bar chart
    
    Args:
        importance_df (pd.DataFrame): DataFrame with 'Feature' and 'Importance' columns
        figsize (tuple): Figure size
        title (str): Plot title
        
    Returns:
        matplotlib.figure.Figure: The importance plot
    """
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(importance_df['Feature'], importance_df['Importance'], 
                   color='skyblue', alpha=0.7)
    ax.set_title(title, fontweight='bold', fontsize=14)
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Features')
    ax.grid(axis='x', alpha=0.3)
    
    # Add values on bars
    for bar, importance in zip(bars, importance_df['Importance']):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{importance:.3f}', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    return fig
