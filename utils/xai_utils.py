# XAI utilities for diabetes prediction project
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Try to import XAI libraries
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not available. Install with: pip install shap")

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("⚠️  LIME not available. Install with: pip install lime")

def generate_shap_explanations(model, X_train, X_test, feature_names=None, plot_type='summary'):
    """
    Generate SHAP explanations for model predictions
    
    Args:
        model: Trained model to explain
        X_train (pd.DataFrame): Training data for explainer
        X_test (pd.DataFrame): Test data for explanations
        feature_names (list): Names of features
        plot_type (str): Type of plot ('summary', 'bar', 'waterfall')
        
    Returns:
        dict: SHAP explanations and plots
    """
    if not SHAP_AVAILABLE:
        print("❌ SHAP not available - install with: pip install shap")
        return None
    
    print("🔬 SHAP Analysis:")
    print("=" * 25)
    
    try:
        # Create SHAP explainer
        if hasattr(model, 'feature_importances_'):
            # For tree-based models
            explainer = shap.TreeExplainer(model)
            print("✅ Using TreeExplainer for tree-based model")
        else:
            # For other models
            explainer = shap.KernelExplainer(model.predict_proba, 
                                           shap.sample(X_train, 100))
            print("✅ Using KernelExplainer for general model")
        
        # Calculate SHAP values
        print("🔄 Calculating SHAP values...")
        shap_values = explainer.shap_values(X_test)
        
        # Handle binary classification
        if isinstance(shap_values, list):
            # For binary classification, use the positive class
            shap_values_positive = shap_values[1]
        else:
            shap_values_positive = shap_values
        
        print("✅ SHAP values calculated successfully")
        
        explanations = {
            'explainer': explainer,
            'shap_values': shap_values_positive,
            'feature_names': feature_names or list(X_test.columns)
        }
        
        # Generate plots based on plot_type
        if plot_type == 'summary':
            # Global SHAP summary plot
            print("\n📊 Global Feature Importance (SHAP):")
            shap.summary_plot(shap_values_positive, X_test, plot_type="bar", 
                            class_names=["No Diabetes", "Diabetes"])
            
            # Detailed SHAP summary plot
            print("\n📈 SHAP Summary Plot (Feature Impact):")
            shap.summary_plot(shap_values_positive, X_test, 
                            class_names=["No Diabetes", "Diabetes"])
            
        elif plot_type == 'waterfall':
            # Waterfall plot for first instance
            print("\n💧 SHAP Waterfall Plot (First Instance):")
            shap.plots.waterfall(shap.Explanation(
                values=shap_values_positive[0],
                base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
                data=X_test.iloc[0],
                feature_names=explanations['feature_names']
            ))
        
        return explanations
        
    except Exception as e:
        print(f"❌ SHAP analysis failed: {e}")
        return None

def generate_lime_explanations(model, X_train, X_test, feature_names=None, num_features=5):
    """
    Generate LIME explanations for individual predictions
    
    Args:
        model: Trained model to explain
        X_train (pd.DataFrame): Training data for explainer
        X_test (pd.DataFrame): Test data for explanations
        feature_names (list): Names of features
        num_features (int): Number of features to show in explanations
        
    Returns:
        dict: LIME explanations
    """
    if not LIME_AVAILABLE:
        print("❌ LIME not available - install with: pip install lime")
        return None
    
    print("🍋 LIME Analysis:")
    print("=" * 25)
    
    try:
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=feature_names or list(X_train.columns),
            class_names=['No Diabetes', 'Diabetes'],
            mode='classification',
            discretize_continuous=True,
            random_state=42
        )
        
        print("✅ LIME explainer created successfully")
        
        explanations = {}
        
        # Generate explanations for a few test cases
        for i in range(min(3, len(X_test))):
            print(f"\n🔍 Case {i+1}: Patient {i}")
            
            # Generate explanation
            explanation = explainer.explain_instance(
                X_test.iloc[i].values,
                model.predict_proba,
                num_features=num_features,
                top_labels=1
            )
            
            explanations[f'case_{i}'] = explanation
            
            # Print key factors
            print(f"📝 Key Factors (LIME):")
            for feature, weight in explanation.as_list(label=1):
                direction = "increases" if weight > 0 else "decreases"
                print(f"   {feature}: {direction} diabetes risk (weight: {weight:.3f})")
        
        return explanations
        
    except Exception as e:
        print(f"❌ LIME analysis failed: {e}")
        return None

def plot_feature_importance(model, feature_names, figsize=(12, 8), title='Feature Importance'):
    """
    Plot feature importance from model
    
    Args:
        model: Trained model with feature importance
        feature_names (list): Names of features
        figsize (tuple): Figure size
        title (str): Plot title
        
    Returns:
        matplotlib.figure.Figure: The importance plot
    """
    # Get feature importance if model supports it
    if hasattr(model, 'feature_importances_'):
        # Tree-based models
        importances = model.feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        # Create plot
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
        
    elif hasattr(model, 'coef_'):
        # Linear models
        coefficients = model.coef_[0]
        
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': np.abs(coefficients)
        }).sort_values('Coefficient', ascending=False)
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        bars = ax.barh(coef_df['Feature'], coef_df['Coefficient'], 
                       color='lightcoral', alpha=0.7)
        ax.set_title(title, fontweight='bold', fontsize=14)
        ax.set_xlabel('Absolute Coefficient Value')
        ax.set_ylabel('Features')
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
        
    else:
        print("⚠️  Model doesn't provide built-in feature importance")
        print("💡 Use SHAP for model-agnostic explanations")
        return None

def explain_prediction(model, patient_data, feature_names, method='shap', patient_idx=0):
    """
    Explain individual patient prediction robustly (supports VotingClassifier, tree models, etc.)

    Args:
        model: Trained model
        patient_data (pd.DataFrame): Patient data to explain
        feature_names (list): Names of features
        method (str): Explanation method ('shap' or 'lime')
        patient_idx (int): Index of patient to explain

    Returns:
        dict: Explanation results
    """
    print(f"👤 Individual Patient Explanation ({method.upper()}):")
    print("=" * 50)

    # Get patient
    patient = patient_data.iloc[patient_idx:patient_idx+1]

    # Prediction & confidence
    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0, 1] if hasattr(model, 'predict_proba') else None

    print(f"Patient Index: {patient_idx}")
    print(f"Prediction: {'Diabetic' if prediction == 1 else 'Non-Diabetic'}")
    if probability is not None:
        print(f"Confidence: {probability:.3f}")

    # Key measurements
    print(f"\n📋 Patient Measurements:")
    for feature in ['Glucose', 'BMI', 'Age', 'BloodPressure']:
        if feature in patient.columns:
            value = patient[feature].values[0]
            print(f"   {feature}: {value:.2f}")

    # SHAP explanation
    if method == 'shap' and SHAP_AVAILABLE:
        try:
            # Determine explainer type
            if hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model)
            else:
                # For VotingClassifier or other complex models, use a callable
                def model_predict(x):
                    return model.predict_proba(x)[:, 1]

                # Use a small background sample
                background = shap.sample(patient_data, min(100, len(patient_data)))
                explainer = shap.Explainer(model_predict, background)

            # Compute SHAP values
            shap_values = explainer(patient)

            # For RF binary classification, SHAP returns (1, n_features, 2) — take positive class
            if len(shap_values.shape) == 3:
                shap_values = shap_values[:, :, 1]

            # shap.plots.waterfall manages its own figure
            shap.plots.waterfall(shap_values[0])

            return {'method': 'shap', 'explanation': 'waterfall_plot_created'}

        except Exception as e:
            print(f"❌ SHAP explanation failed: {e}")
            return None

    elif method == 'lime' and LIME_AVAILABLE:
        try:
            from lime.lime_tabular import LimeTabularExplainer

            # patient_data serves as background; use all rows except the target patient as training context
            background = patient_data.drop(index=patient_data.index[patient_idx], errors='ignore').values
            if len(background) == 0:
                background = patient_data.values  # fallback: use all rows

            explainer = LimeTabularExplainer(
                training_data=background,
                feature_names=list(feature_names),
                class_names=['Non-Diabetic', 'Diabetic'],
                mode='classification',
                discretize_continuous=True,
            )

            patient_row = patient_data.iloc[patient_idx].values

            def predict_fn(x):
                return model.predict_proba(x)

            explanation = explainer.explain_instance(
                data_row=patient_row,
                predict_fn=predict_fn,
                num_features=len(feature_names),
            )

            # Plot
            fig = explanation.as_pyplot_figure()
            fig.suptitle(f'LIME Explanation — Patient {patient_idx}', fontsize=13)
            plt.tight_layout()
            plt.show()

            lime_list = explanation.as_list()
            print("\n🔍 LIME Feature Contributions:")
            for feat, weight in lime_list:
                direction = "↑ increases" if weight > 0 else "↓ decreases"
                print(f"   {feat}: {weight:+.4f} ({direction} diabetes risk)")

            return {'method': 'lime', 'explanation': lime_list, 'figure': fig}

        except Exception as e:
            print(f"❌ LIME explanation failed: {e}")
            return None

    else:
        print(f"❌ Method '{method}' not available")
        return None


def create_partial_dependence_plots(model, X, feature_names, figsize=(15, 10)):
    """
    Create partial dependence plots for key features
    
    Args:
        model: Trained model
        X (pd.DataFrame): Feature data
        feature_names (list): Names of features
        figsize (tuple): Figure size
        
    Returns:
        matplotlib.figure.Figure: The PDP plot
    """
    try:
        from sklearn.inspection import PartialDependenceDisplay
        
        # Select key features for PDP
        key_features = ['Glucose', 'BMI', 'Age', 'BloodPressure']
        available_features = [f for f in key_features if f in feature_names]
        
        if not available_features:
            print("⚠️  No key features available for PDP")
            return None
        
        # Create PDP
        fig, ax = plt.subplots(2, 2, figsize=figsize)
        ax = ax.flatten()
        
        for i, feature in enumerate(available_features[:4]):
            feature_idx = list(feature_names).index(feature)
            PartialDependenceDisplay.from_estimator(
                model, X, [feature_idx], ax=ax[i], feature_names=feature_names
            )
            ax[i].set_title(f'Partial Dependence - {feature}', fontweight='bold')
        
        # Remove empty subplots
        for i in range(len(available_features), len(ax)):
            fig.delaxes(ax[i])
        
        plt.tight_layout()
        return fig
        
    except ImportError:
        print("⚠️  Partial dependence plots require sklearn >= 0.22")
        return None
    except Exception as e:
        print(f"❌ PDP creation failed: {e}")
        return None
