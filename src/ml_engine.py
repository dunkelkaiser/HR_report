import numpy as np
import pandas as pd
import streamlit as st
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

@st.cache_resource
def train_models(X_train: np.ndarray, y_train: pd.Series, svm_c: float = 15.0, svm_class_weight_ratio: float = 5.0):
    """
    Trains multiple Machine Learning models with class weighting to handle imbalanced attrition data.
    """
    # Exclude the last column (Employee ID) from training features
    X_tr = X_train[:, :-1]
    
    # 1. Linear Support Vector Machine (Primary Model in Reference Notebook)
    weight_dict = {0: 1.0, 1: float(svm_class_weight_ratio)}
    svm_model = SVC(
        C=svm_c, 
        gamma=0.1, 
        kernel="linear", 
        random_state=42, 
        class_weight=weight_dict,
        probability=True
    )
    svm_model.fit(X_tr, y_train)
    
    # 2. Balanced Logistic Regression (Secondary Model)
    lr_model = LogisticRegression(
        class_weight='balanced', 
        max_iter=1000, 
        random_state=42
    )
    lr_model.fit(X_tr, y_train)
    
    # 3. Random Forest (For Feature Importances & Ensemble comparison)
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        class_weight='balanced', 
        random_state=42
    )
    rf_model.fit(X_tr, y_train)
    
    return {
        'svm': svm_model,
        'logistic_regression': lr_model,
        'random_forest': rf_model
    }

def evaluate_model(model, X_test: np.ndarray, y_test: pd.Series):
    """
    Computes comprehensive model performance metrics.
    """
    X_te = X_test[:, :-1]
    y_pred = model.predict(X_te)
    
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_te)[:, 1]
    elif hasattr(model, "decision_function"):
        # Normalized decision function
        df_vals = model.decision_function(X_te)
        y_prob = 1 / (1 + np.exp(-df_vals))
    else:
        y_prob = y_pred
        
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': report,
        'y_pred': y_pred,
        'y_prob': y_prob
    }

@st.cache_data
def run_cross_validation(X_train: np.ndarray, y_train: pd.Series, model_type: str = 'svm', n_splits: int = 10):
    """
    Executes K-Fold Cross Validation and computes robust generalization scores.
    """
    X_tr = X_train[:, :-1]
    
    if model_type == 'svm':
        estimator = SVC(C=15, gamma=0.1, kernel="linear", random_state=42, class_weight={1: 5})
    elif model_type == 'logistic_regression':
        estimator = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    else:
        estimator = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        estimator=estimator,
        X=X_tr,
        y=y_train,
        cv=kfold,
        scoring=['accuracy', 'precision', 'recall', 'f1']
    )
    
    return {
        'mean_accuracy': np.mean(scores['test_accuracy']),
        'std_accuracy': np.std(scores['test_accuracy']),
        'mean_recall': np.mean(scores['test_recall']),
        'std_recall': np.std(scores['test_recall']),
        'mean_precision': np.mean(scores['test_precision']),
        'std_precision': np.std(scores['test_precision']),
        'mean_f1': np.mean(scores['test_f1']),
        'std_f1': np.std(scores['test_f1'])
    }

@st.cache_data
def compute_pca_analysis(X_scaled: np.ndarray, y: pd.Series):
    """
    Computes PCA 2D coordinates and cumulative variance explained.
    """
    # 2D PCA for visual clustering
    pca_2d = PCA(n_components=2, random_state=42)
    X_pca_2d = pca_2d.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca_2d, columns=['PCA 1', 'PCA 2'])
    pca_df['Attrition'] = y.values
    pca_df['Attrition_Label'] = pca_df['Attrition'].apply(lambda x: 'Deserción (Yes)' if x == 1 else 'Retención (No)')
    
    # Full PCA for explained variance curve
    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100
    
    return {
        'pca_df': pca_df,
        'explained_variance_2d': pca_2d.explained_variance_ratio_,
        'cumulative_variance': cum_var
    }

@st.cache_data
def compute_tsne_projections(X_scaled: np.ndarray, y: pd.Series):
    """
    Computes 2D and 3D t-SNE projections using PCA pre-reduction (as in reference notebook).
    Cached to provide instantaneous rendering in Streamlit.
    """
    # PCA pre-reduction (25 components for stabilization)
    pca = PCA(n_components=min(25, X_scaled.shape[1]), random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # 3D t-SNE
    tsne_3d = TSNE(n_components=3, perplexity=30.0, max_iter=1000, random_state=42, learning_rate='auto')
    tsne_3d_coords = tsne_3d.fit_transform(X_pca)
    
    tsne_3d_df = pd.DataFrame({
        'X': tsne_3d_coords[:, 0],
        'Y': tsne_3d_coords[:, 1],
        'Z': tsne_3d_coords[:, 2],
        'Attrition': y.values,
        'Attrition_Label': ['Deserción (Yes)' if val == 1 else 'Retención (No)' for val in y.values]
    })
    
    # 2D t-SNE
    tsne_2d = TSNE(n_components=2, perplexity=30.0, max_iter=1000, random_state=42, learning_rate='auto')
    tsne_2d_coords = tsne_2d.fit_transform(X_pca)
    
    tsne_2d_df = pd.DataFrame({
        'X': tsne_2d_coords[:, 0],
        'Y': tsne_2d_coords[:, 1],
        'Attrition': y.values,
        'Attrition_Label': ['Deserción (Yes)' if val == 1 else 'Retención (No)' for val in y.values]
    })
    
    return {
        'tsne_2d_df': tsne_2d_df,
        'tsne_3d_df': tsne_3d_df
    }

def predict_single_employee(employee_dict: dict, ml_artifacts: dict, model_name: str = 'svm'):
    """
    Predicts attrition probability and risk classification for an individual employee profile.
    """
    scaler = ml_artifacts['scaler']
    encoder = ml_artifacts['encoder']
    cat_cols = ml_artifacts['cat_cols']
    num_cols = ml_artifacts['num_cols']
    feature_names = ml_artifacts['feature_names']
    
    # Process categorical with proper column names
    cat_input_df = pd.DataFrame([[employee_dict.get(col, '') for col in cat_cols]], columns=cat_cols)
    cat_encoded = encoder.transform(cat_input_df)
    cat_df = pd.DataFrame(cat_encoded, columns=encoder.get_feature_names_out(cat_cols))
    
    # Process numerical
    num_vals = {col: [employee_dict.get(col, 0)] for col in num_cols}
    num_df = pd.DataFrame(num_vals)
    
    # Combine and scale
    full_df = pd.concat([cat_df, num_df], axis=1)[feature_names]
    scaled_vector = scaler.transform(full_df)
    
    # Predict using selected model
    models = ml_artifacts['trained_models']
    model = models.get(model_name, models['svm'])
    
    prediction = int(model.predict(scaled_vector)[0])
    
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(scaled_vector)[0, 1])
    else:
        df_val = float(model.decision_function(scaled_vector)[0])
        prob = 1 / (1 + np.exp(-df_val))
        
    # Risk Level classification
    if prob >= 0.70:
        risk_tier = "Crítico (Alto)"
        risk_color = "danger"
    elif prob >= 0.45:
        risk_tier = "Moderado / Alerta"
        risk_color = "warning"
    else:
        risk_tier = "Bajo / Estable"
        risk_color = "success"
        
    return {
        'prediction': prediction,
        'probability': prob,
        'risk_tier': risk_tier,
        'risk_color': risk_color
    }
