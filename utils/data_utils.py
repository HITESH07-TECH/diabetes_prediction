# Data utilities for diabetes prediction project
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
import os

def load_data(data_path='../data/diabetes.csv'):
    """
    Load diabetes dataset with fallback to sample data generation
    
    Args:
        data_path (str): Path to the diabetes CSV file
        
    Returns:
        pd.DataFrame: Loaded diabetes dataset
    """
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        print(f"✅ Dataset loaded from {data_path}")
    else:
        print("📝 Creating sample dataset for demonstration...")
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=768, n_features=8, n_informative=5, 
                                n_redundant=0, n_clusters_per_class=1, random_state=42)
        
        # Convert to realistic medical ranges
        columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                  'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
        df = pd.DataFrame(X, columns=columns)
        df['Pregnancies'] = np.abs(df['Pregnancies'] * 10).astype(int)
        df['Glucose'] = np.abs(df['Glucose'] * 50 + 100).astype(int)
        df['BloodPressure'] = np.abs(df['BloodPressure'] * 30 + 60).astype(int)
        df['SkinThickness'] = np.abs(df['SkinThickness'] * 20).astype(int)
        df['Insulin'] = np.abs(df['Insulin'] * 100 + 50).astype(int)
        df['BMI'] = np.abs(df['BMI'] * 15 + 20)
        df['DiabetesPedigreeFunction'] = np.abs(df['DiabetesPedigreeFunction'] * 0.5 + 0.1)
        df['Age'] = np.abs(df['Age'] * 20 + 20).astype(int)
        df['Outcome'] = y
        
        # Save the dataset
        os.makedirs('../data', exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"✅ Sample dataset created and saved to {data_path}")
    
    print(f"📊 Dataset shape: {df.shape}")
    return df

def validate_data(df, zero_invalid_columns=None):
    """
    Validate data quality and check for missing values, invalid zeros, and out-of-range values.

    Args:
        df (pd.DataFrame): Dataset to validate
        zero_invalid_columns (list): Columns where 0 is invalid

    Returns:
        dict: Validation results
    """
    if zero_invalid_columns is None:
        zero_invalid_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    # Expected valid ranges for PIMA diabetes dataset
    feature_ranges = {
        'Pregnancies':              (0, 20),
        'Glucose':                  (0, 300),
        'BloodPressure':            (0, 200),
        'SkinThickness':            (0, 100),
        'Insulin':                  (0, 900),
        'BMI':                      (0, 70),
        'DiabetesPedigreeFunction': (0, 2.5),
        'Age':                      (0, 120),
    }

    validation_results = {
        'missing_values': df.isnull().sum(),
        'invalid_zeros': {},
        'out_of_range': {},
        'total_samples': len(df)
    }

    # Check for invalid zeros
    print("🚨 Invalid Zeros Analysis:")
    print("=" * 40)
    for column in zero_invalid_columns:
        if column not in df.columns:
            continue
        zero_count = (df[column] == 0).sum()
        percentage = (zero_count / len(df)) * 100
        validation_results['invalid_zeros'][column] = {
            'count': zero_count,
            'percentage': percentage
        }
        print(f"   {column}: {zero_count} zeros ({percentage:.1f}% of data)")

    # Check for out-of-range values
    print("\n⚠️  Out-of-Range Analysis:")
    print("=" * 40)
    for column, (lo, hi) in feature_ranges.items():
        if column not in df.columns:
            continue
        out_of_range = ((df[column] < lo) | (df[column] > hi)).sum()
        if out_of_range > 0:
            bad_vals = df.loc[(df[column] < lo) | (df[column] > hi), column].tolist()[:5]
            validation_results['out_of_range'][column] = {
                'count': out_of_range,
                'expected_range': (lo, hi),
                'sample_values': bad_vals
            }
            print(f"   {column}: {out_of_range} values outside [{lo}, {hi}] — e.g. {bad_vals}")
        else:
            print(f"   {column}: ✅ all values in [{lo}, {hi}]")

    return validation_results

def engineer_features(df):
    """
    Create new medically meaningful features from existing ones.

    New features:
        - Glucose_BMI: interaction term (strong diabetes signal)
        - Age_Risk: ordinal age bucket (0=<30, 1=30-45, 2=45-60, 3=>60)
        - Insulin_Glucose_Ratio: proxy for insulin resistance

    Args:
        df (pd.DataFrame): Cleaned dataset (zeros already imputed)

    Returns:
        pd.DataFrame: Dataset with additional feature columns
    """
    df = df.copy()

    if 'Glucose' in df.columns and 'BMI' in df.columns:
        df['Glucose_BMI'] = df['Glucose'] * df['BMI']
        print("   ✅ Glucose_BMI interaction feature created")

    if 'Age' in df.columns:
        df['Age_Risk'] = pd.cut(
            df['Age'], bins=[0, 30, 45, 60, 120], labels=[0, 1, 2, 3]
        ).astype(float).fillna(0).astype(int)
        print("   ✅ Age_Risk bucket feature created")

    if 'Insulin' in df.columns and 'Glucose' in df.columns:
        df['Insulin_Glucose_Ratio'] = df['Insulin'] / (df['Glucose'] + 1)
        print("   ✅ Insulin_Glucose_Ratio feature created")

    print(f"📊 Features after engineering: {list(df.columns)}")
    return df


def clean_data(df, zero_invalid_columns=None, imputation_method='mean'):
    """
    Clean data by handling missing values and invalid zeros.

    Args:
        df (pd.DataFrame): Dataset to clean
        zero_invalid_columns (list): Columns where 0 is invalid
        imputation_method (str): 'mean', 'median', or 'iterative'

    Returns:
        pd.DataFrame: Cleaned dataset
    """
    if zero_invalid_columns is None:
        zero_invalid_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    df_clean = df.copy()

    # Remove physiologically impossible rows before imputation
    print("🗑️  Step 0: Remove rows with physiologically impossible values")
    impossible_mask = pd.Series(True, index=df_clean.index)
    if 'Age' in df_clean.columns:
        impossible_mask &= df_clean['Age'] <= 100
    if 'BMI' in df_clean.columns:
        impossible_mask &= df_clean['BMI'] <= 70
    if 'Pregnancies' in df_clean.columns:
        impossible_mask &= df_clean['Pregnancies'] <= 20
    removed = (~impossible_mask).sum()
    if removed:
        print(f"   Removed {removed} rows (Age>100, BMI>70, or Pregnancies>20)")
    else:
        print("   No impossible rows found")
    df_clean = df_clean[impossible_mask].reset_index(drop=True)

    print("🔄 Step 1: Replace invalid zeros with NaN")
    for column in zero_invalid_columns:
        if column not in df_clean.columns:
            continue
        zero_count = (df_clean[column] == 0).sum()
        df_clean[column] = df_clean[column].replace(0, np.nan)
        print(f"   Replaced {zero_count} zeros in {column} with NaN")

    print(f"\n🔧 Step 2: Impute missing values (method={imputation_method})")

    if imputation_method == 'iterative':
        from sklearn.experimental import enable_iterative_imputer  # noqa
        from sklearn.impute import IterativeImputer
        imputer = IterativeImputer(random_state=42, max_iter=10)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        df_clean[numeric_cols] = imputer.fit_transform(df_clean[numeric_cols])
        print(f"   ✅ IterativeImputer applied across {len(numeric_cols)} numeric columns")
    else:
        for column in zero_invalid_columns:
            if column not in df_clean.columns:
                continue
            if imputation_method == 'mean':
                impute_value = df_clean[column].mean()
            elif imputation_method == 'median':
                impute_value = df_clean[column].median()
            else:
                raise ValueError("imputation_method must be 'mean', 'median', or 'iterative'")
            df_clean[column] = df_clean[column].fillna(impute_value)
            print(f"   Imputed {column} with {imputation_method} value: {impute_value:.2f}")

    print("✅ Data cleaning completed")
    return df_clean

def preprocess_features(X, scaler=None, fit_scaler=True):
    """
    Preprocess features using RobustScaler (median/IQR — resistant to outliers).

    Args:
        X (pd.DataFrame): Features to scale
        scaler (RobustScaler): Existing scaler to use
        fit_scaler (bool): Whether to fit the scaler

    Returns:
        tuple: (X_scaled, scaler) Scaled features and fitted scaler
    """
    if scaler is None:
        scaler = RobustScaler()

    if fit_scaler:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    # Convert back to DataFrame for better understanding
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    print(f"✅ Features scaled using RobustScaler")
    print(f"📊 Scaled features shape: {X_scaled_df.shape}")

    return X_scaled_df, scaler

def split_data(X, y, test_size=0.30, val_size=0.50, random_state=42):
    """
    Split dataset into train, validation, and test sets
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target
        test_size (float): Proportion for test set
        val_size (float): Proportion of remaining data for validation
        random_state (int): Random state for reproducibility
        
    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: train and temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Second split: validation and test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=y_temp
    )
    
    print("📊 Dataset Split Summary:")
    print("=" * 50)
    print(f"🏋️  Training set:   {X_train.shape[0]} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"🔍 Validation set: {X_val.shape[0]} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"🧪 Test set:       {X_test.shape[0]} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def apply_smote(X_train, y_train, random_state=42):
    """
    Oversample the minority class in training data using SMOTE.

    Must be called AFTER train/val/test split — never on the full dataset.

    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training labels
        random_state (int): Random state for reproducibility

    Returns:
        tuple: (X_resampled, y_resampled)
    """
    try:
        from imblearn.over_sampling import BorderlineSMOTE
    except ImportError:
        print("❌ imbalanced-learn not installed. Run: pip install imbalanced-learn")
        return X_train, y_train

    before = y_train.value_counts().to_dict()
    sm = BorderlineSMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    after = pd.Series(y_res).value_counts().to_dict()

    X_res = pd.DataFrame(X_res, columns=X_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)

    print("🔁 BorderlineSMOTE Applied:")
    print(f"   Before: {before}  →  After: {after}")
    print(f"   Training samples: {len(X_train)} → {len(X_res)}")
    return X_res, y_res
