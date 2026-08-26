import os
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split

@st.cache_data
def load_raw_data(file_path: str = "Human_Resources.csv") -> pd.DataFrame:
    """
    Loads the raw Human Resources dataset.
    """
    if not os.path.exists(file_path):
        # Fallback to look in parent directory or current directory
        alt_path = os.path.join(os.path.dirname(__file__), "..", file_path)
        if os.path.exists(alt_path):
            file_path = alt_path
        else:
            raise FileNotFoundError(f"Dataset not found at {file_path}")
            
    df = pd.read_csv(file_path)
    return df

@st.cache_data
def get_clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a cleaned copy of the dataset with formatted columns and binary mappings.
    """
    df = df_raw.copy()
    
    # Robust integer binary conversion (works across all pandas versions & string dtypes)
    if 'Attrition' in df.columns:
        df['Attrition_Binary'] = df['Attrition'].astype(str).str.strip().str.lower().isin(['yes', '1', 'true']).astype(int)
    else:
        df['Attrition_Binary'] = 0
        
    if 'Over18' in df.columns:
        df['Over18_Binary'] = df['Over18'].astype(str).str.strip().str.upper().isin(['Y', 'YES', '1', 'TRUE']).astype(int)
        
    if 'OverTime' in df.columns:
        df['OverTime_Binary'] = df['OverTime'].astype(str).str.strip().str.lower().isin(['yes', '1', 'true']).astype(int)
        
    return df

@st.cache_data
def prepare_ml_data(df_raw: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    """
    Prepares dataset for Machine Learning:
    - Categorical One-Hot Encoding
    - Min-Max feature scaling
    - Employee ID retention for risk auditing
    - Returns train/test splits and fitted preprocessors
    """
    df = df_raw.copy()
    
    # Target variable (robust boolean to int)
    y = df['Attrition'].astype(str).str.strip().str.lower().isin(['yes', '1', 'true']).astype(int)
    
    # Store employee identifiers
    if 'EmployeeNumber' in df.columns:
        id_employee = df['EmployeeNumber'].values
    else:
        id_employee = np.arange(1, len(df) + 1)
        
    # Categorical columns to encode (as in notebook reference)
    cat_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus']
    x_cat = df[cat_cols].copy()
    
    onehotencoder = OneHotEncoder(sparse_output=False, drop=None)
    x_cat_encoded = onehotencoder.fit_transform(x_cat)
    encoded_cat_names = onehotencoder.get_feature_names_out(cat_cols)
    x_cat_df = pd.DataFrame(x_cat_encoded, columns=encoded_cat_names)
    
    # Numerical features (excluding constants and IDs)
    drop_cols = ['EmployeeCount', 'StandardHours', 'Over18', 'EmployeeNumber', 'Attrition', 'Attrition_Binary', 'Over18_Binary', 'OverTime_Binary']
    existing_drop_cols = [col for col in drop_cols if col in df.columns]
    
    # Preprocess binary OverTime
    if 'OverTime' in df.columns:
        df['OverTime'] = df['OverTime'].astype(str).str.strip().str.lower().isin(['yes', '1', 'true']).astype(int)
        
    x_numerical = df.drop(columns=existing_drop_cols).select_dtypes(include=[np.number])
    
    # Combine categorical and numerical
    x_all = pd.concat([x_cat_df, x_numerical.reset_index(drop=True)], axis=1)
    feature_names = list(x_all.columns)
    
    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(x_all)
    
    # Append ID column at the very last index for tracking (as in notebook)
    X_with_id = np.append(X_scaled, id_employee.reshape(-1, 1), axis=1)
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_with_id, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'X_scaled': X_scaled,
        'X_all_df': x_all,
        'y': y,
        'feature_names': feature_names,
        'scaler': scaler,
        'encoder': onehotencoder,
        'cat_cols': cat_cols,
        'num_cols': list(x_numerical.columns),
        'id_employee': id_employee
    }

def filter_dataframe(df: pd.DataFrame, 
                     departments=None, 
                     job_roles=None, 
                     genders=None, 
                     marital_statuses=None,
                     age_range=None,
                     income_range=None) -> pd.DataFrame:
    """
    Applies multi-attribute filtering to the DataFrame for interactive exploration.
    """
    filtered = df.copy()
    
    if departments:
        filtered = filtered[filtered['Department'].isin(departments)]
    if job_roles:
        filtered = filtered[filtered['JobRole'].isin(job_roles)]
    if genders:
        filtered = filtered[filtered['Gender'].isin(genders)]
    if marital_statuses:
        filtered = filtered[filtered['MaritalStatus'].isin(marital_statuses)]
    if age_range and len(age_range) == 2:
        filtered = filtered[(filtered['Age'] >= age_range[0]) & (filtered['Age'] <= age_range[1])]
    if income_range and len(income_range) == 2:
        filtered = filtered[(filtered['MonthlyIncome'] >= income_range[0]) & (filtered['MonthlyIncome'] <= income_range[1])]
        
    return filtered
