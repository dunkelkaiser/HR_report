import os
import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(
    page_title="HR Analytics & Attrition Intelligence",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "assets", "custom.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Import internal modules
from src.i18n import t
from src.data_processing import load_raw_data, get_clean_data, prepare_ml_data, filter_dataframe
from src.ml_engine import (
    train_models, evaluate_model, run_cross_validation,
    compute_pca_analysis, compute_tsne_projections, predict_single_employee
)
from src.visualizations import (
    plot_attrition_overview, plot_attrition_vs_age, plot_attrition_by_category,
    plot_income_by_role, plot_gender_income_box, plot_gender_donut,
    plot_kde_comparison, plot_correlation_matrix, plot_possible_attritions_dept,
    plot_possible_attritions_role, plot_confusion_matrix_heatmap,
    plot_pca_2d_scatter, plot_pca_variance_curve, plot_tsne_2d_scatter,
    plot_tsne_3d_scatter, plot_feature_importance
)
from src.ui_components import (
    render_hero_banner, render_kpi_card, render_callout,
    render_section_header, get_csv_download_link
)

# -----------------------------------------------------------------------------
# Data Loading and Pipeline Initialization
# -----------------------------------------------------------------------------
df_raw = load_raw_data("Human_Resources.csv")
df_clean = get_clean_data(df_raw)
ml_data = prepare_ml_data(df_raw)

# -----------------------------------------------------------------------------
# Sidebar: Controls, Global Filters & Tuning
# -----------------------------------------------------------------------------
with st.sidebar:
    # Check if lang exists in session_state, default to 'es'
    if 'lang' not in st.session_state:
        st.session_state['lang'] = 'es'

    # Top Brand Header (elevated with CSS)
    st.markdown(f"""
    <div class="sidebar-header-box">
        <div class="sidebar-title">🏢 HR Intelligence Center</div>
        <div class="sidebar-subtitle">{t('sidebar_brand_subtitle', st.session_state['lang'])}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Language Switcher (located in the red box area)
    current_index = 0 if st.session_state['lang'] == 'es' else 1
    selected_lang_label = st.radio(
        label="Idioma / Language:",
        options=["🇪🇸 Español", "🇺🇸 English"],
        index=current_index,
        horizontal=True,
        key="app_language",
        label_visibility="collapsed"
    )
    lang = "es" if "Español" in selected_lang_label else "en"
    st.session_state['lang'] = lang
    
    st.markdown("---")
    
    st.markdown(f"#### {t('sidebar_filters_header', lang)}")
    
    # Department Filter
    all_depts = sorted(df_clean['Department'].unique().tolist())
    selected_depts = st.multiselect(t('sidebar_dept_label', lang), all_depts, default=all_depts)
    
    # Job Role Filter
    all_roles = sorted(df_clean['JobRole'].unique().tolist())
    selected_roles = st.multiselect(t('sidebar_role_label', lang), all_roles, default=[])
    
    # Gender Filter
    all_genders = sorted(df_clean['Gender'].unique().tolist())
    selected_genders = st.multiselect(t('sidebar_gender_label', lang), all_genders, default=all_genders)
    
    # Age Range Filter
    min_age, max_age = int(df_clean['Age'].min()), int(df_clean['Age'].max())
    selected_age = st.slider(t('sidebar_age_label', lang), min_age, max_age, (min_age, max_age))
    
    # Income Range Filter
    min_inc, max_inc = int(df_clean['MonthlyIncome'].min()), int(df_clean['MonthlyIncome'].max())
    selected_income = st.slider(t('sidebar_income_label', lang), min_inc, max_inc, (min_inc, max_inc), step=500)
    
    # Marital Status Filter
    all_marital = sorted(df_clean['MaritalStatus'].unique().tolist())
    selected_marital = st.multiselect(t('sidebar_marital_label', lang), all_marital, default=all_marital)
    
    st.markdown("---")
    st.markdown(f"#### {t('sidebar_ml_header', lang)}")
    svm_c = st.slider(t('sidebar_svm_c_label', lang), min_value=1.0, max_value=50.0, value=15.0, step=1.0)
    svm_weight = st.slider(t('sidebar_svm_w_label', lang), min_value=1.0, max_value=20.0, value=5.0, step=0.5)
    
    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:0.78rem; color:#64748b;'>
        <b>{t('sidebar_footer_title', lang)}</b><br>
        {t('sidebar_footer_desc', lang)}<br>
        <i>{t('sidebar_footer_dataset', lang)}</i>
    </div>
    """, unsafe_allow_html=True)

# Apply filters
df_filtered = filter_dataframe(
    df_clean,
    departments=selected_depts if selected_depts else None,
    job_roles=selected_roles if selected_roles else None,
    genders=selected_genders if selected_genders else None,
    marital_statuses=selected_marital if selected_marital else None,
    age_range=selected_age,
    income_range=selected_income
)

# Train ML Models dynamically
trained_models = train_models(ml_data['X_train'], ml_data['y_train'], svm_c=svm_c, svm_class_weight_ratio=svm_weight)
ml_data['trained_models'] = trained_models

# Evaluate models on test set
eval_svm = evaluate_model(trained_models['svm'], ml_data['X_test'], ml_data['y_test'])
eval_lr = evaluate_model(trained_models['logistic_regression'], ml_data['X_test'], ml_data['y_test'])
eval_rf = evaluate_model(trained_models['random_forest'], ml_data['X_test'], ml_data['y_test'])

# -----------------------------------------------------------------------------
# Main Application Header
# -----------------------------------------------------------------------------
render_hero_banner(
    title=t('hero_title', lang),
    subtitle=t('hero_subtitle', lang),
    badge_text=t('hero_badge', lang)
)

# -----------------------------------------------------------------------------
# Navigation Tabs
# -----------------------------------------------------------------------------
tab_article, tab_dashboard, tab_ml_studio, tab_simulator, tab_data = st.tabs([
    t('tab_article', lang),
    t('tab_dashboard', lang),
    t('tab_ml', lang),
    t('tab_simulator', lang),
    t('tab_data', lang)
])

# =============================================================================
# TAB 1: REPORTE EJECUTIVO & CASO DE NEGOCIO (ARTICLE)
# =============================================================================
with tab_article:
    # Context KPIs Banner
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        render_kpi_card(t('kpi_fill_post', lang), t('kpi_fill_post_val', lang), t('kpi_fill_post_sub', lang), "warning")
    with kpi_col2:
        render_kpi_card(t('kpi_salary_cost', lang), t('kpi_salary_cost_val', lang), t('kpi_salary_cost_sub', lang), "danger")
    with kpi_col3:
        total_emp = len(df_filtered)
        render_kpi_card(t('kpi_headcount', lang), f"{total_emp:,}", t('kpi_headcount_sub', lang), "default")
    with kpi_col4:
        att_sum = int(df_filtered['Attrition_Binary'].astype(int).sum()) if total_emp > 0 else 0
        att_rate = (float(df_filtered['Attrition_Binary'].astype(int).mean()) * 100) if total_emp > 0 else 0.0
        render_kpi_card(t('kpi_attrition_rate', lang), f"{att_rate:.1f}%", f"{att_sum} {t('kpi_attrition_rate_sub', lang)}", "danger" if att_rate > 15 else "success")
        
    render_section_header(
        t('art_sec1_title', lang),
        t('art_sec1_sub', lang)
    )
    
    st.markdown(f"""
    {t('art_sec1_p1', lang)}
    
    > **{('Dato Clave:' if lang == 'es' else 'Key Industry Insight:')}** *"{t('art_sec1_quote', lang)}"*
    
    {t('art_sec1_p2', lang)}
    """)
    
    render_callout(t('art_sec1_callout', lang), "info")
    
    # Age vs Attrition Section
    render_section_header(t('art_sec2_title', lang), t('art_sec2_sub', lang))
    
    col_age_chart, col_age_text = st.columns([7, 5])
    with col_age_chart:
        st.plotly_chart(plot_attrition_vs_age(df_filtered, lang=lang), use_container_width=True)
    with col_age_text:
        st.markdown(f"""
        #### 📌 {t('art_sec2_insights_title', lang)}
        - {t('art_sec2_i1', lang)}
        - {t('art_sec2_i2', lang)}
        - {t('art_sec2_i3', lang)}
        """)
        
    # Job Role & Income Section
    render_section_header(t('art_sec3_title', lang), t('art_sec3_sub', lang))
    
    col_role_chart, col_role_box = st.columns([6, 6])
    with col_role_chart:
        st.plotly_chart(plot_attrition_by_category(df_filtered, 'JobRole', t('chart_role_title', lang), t('chart_role_x', lang), lang=lang), use_container_width=True)
    with col_role_box:
        st.plotly_chart(plot_income_by_role(df_filtered, lang=lang), use_container_width=True)
        
    st.markdown(f"""
    #### ⚠️ {t('art_sec3_diag_title', lang)}
    1. {t('art_sec3_d1', lang)}
    2. {t('art_sec3_d2', lang)}
    3. {t('art_sec3_d3', lang)}
    """)
    
    # Gender Equity Section
    render_section_header(t('art_sec4_title', lang), t('art_sec4_sub', lang))
    
    col_gen_box, col_gen_donut = st.columns([6, 6])
    with col_gen_box:
        st.plotly_chart(plot_gender_income_box(df_filtered, lang=lang), use_container_width=True)
    with col_gen_donut:
        st.plotly_chart(plot_gender_donut(df_filtered, lang=lang), use_container_width=True)
        
    render_callout(t('art_sec4_callout', lang), "success")

# =============================================================================
# TAB 2: DASHBOARD OPERATIVO DE RETENCIÓN (DASHBOARD)
# =============================================================================
with tab_dashboard:
    # Machine learning test predictions on current test sample
    X_test_matrix = ml_data['X_test']
    y_test_series = ml_data['y_test']
    y_pred_svm = eval_svm['y_pred']
    
    # Reconstruct test dataframe with employee IDs and predictions
    test_ids = X_test_matrix[:, -1].astype(int)
    test_df_subset = df_raw[df_raw['EmployeeNumber'].isin(test_ids)].copy()
    test_df_subset['Prediccion_Desercion'] = y_pred_svm
    test_df_subset['Probabilidad_Riesgo'] = eval_svm['y_prob']
    
    possible_lefts = test_df_subset[test_df_subset['Prediccion_Desercion'] == 1]
    
    # Calculate Dept Risk Metrics
    dept_totals = test_df_subset['Department'].value_counts()
    dept_at_risk = possible_lefts['Department'].value_counts()
    dept_ratios = (dept_at_risk / dept_totals).dropna().sort_values(ascending=False)
    
    highest_risk_dept_name = dept_ratios.index[0] if len(dept_ratios) > 0 else "N/A"
    highest_risk_rate = dept_ratios.values[0] if len(dept_ratios) > 0 else 0.0
    
    # Executive KPIs
    kpi_d1, kpi_d2, kpi_d3, kpi_d4 = st.columns(4)
    with kpi_d1:
        render_kpi_card(t('dash_kpi_detected', lang), f"{len(possible_lefts)}", t('dash_kpi_detected_sub', lang, n=len(test_df_subset)), "danger")
    with kpi_d2:
        render_kpi_card(t('dash_kpi_highestrisk', lang), f"{highest_risk_dept_name}", t('dash_kpi_highestrisk_sub', lang), "warning")
    with kpi_d3:
        render_kpi_card(t('dash_kpi_maxrate', lang), f"{highest_risk_rate:.1%}", t('dash_kpi_maxrate_sub', lang, dept=highest_risk_dept_name), "danger")
    with kpi_d4:
        recall_val = eval_svm['recall']
        render_kpi_card(t('dash_kpi_recall', lang), f"{recall_val:.1%}", t('dash_kpi_recall_sub', lang), "success")
        
    render_section_header(t('dash_sec1_title', lang), t('dash_sec1_sub', lang))
    
    col_p_dept, col_p_role = st.columns([5, 7])
    with col_p_dept:
        st.plotly_chart(plot_possible_attritions_dept(dept_at_risk, lang=lang), use_container_width=True)
    with col_p_role:
        role_at_risk = possible_lefts['JobRole'].value_counts()
        st.plotly_chart(plot_possible_attritions_role(role_at_risk, lang=lang), use_container_width=True)
        
    render_section_header(t('dash_sec2_title', lang), t('dash_sec2_sub', lang))
    
    # Filterable at-risk table
    display_cols = ['EmployeeNumber', 'Age', 'Department', 'JobRole', 'MonthlyIncome', 'JobSatisfaction', 'OverTime', 'YearsAtCompany', 'Probabilidad_Riesgo']
    existing_disp_cols = [c for c in display_cols if c in possible_lefts.columns]
    
    table_df = possible_lefts[existing_disp_cols].copy()
    if 'Probabilidad_Riesgo' in table_df.columns:
        table_df['Probabilidad_Riesgo'] = table_df['Probabilidad_Riesgo'].apply(lambda p: f"{p:.1%}")
        
    st.dataframe(
        table_df.sort_values(by='EmployeeNumber'),
        use_container_width=True,
        hide_index=True
    )
    
    st.markdown(get_csv_download_link(possible_lefts, "empleados_en_riesgo_hr.csv", t('dash_download_btn', lang)), unsafe_allow_html=True)
    
    render_callout(t('dash_callout', lang), "info")

# =============================================================================
# TAB 3: MACHINE LEARNING & REDUCCIÓN DE DIMENSIONALIDAD (TECHNICAL STUDIO)
# =============================================================================
with tab_ml_studio:
    render_section_header(t('ml_sec1_title', lang), t('ml_sec1_sub', lang))
    
    col_m_select, col_m_summary = st.columns([4, 8])
    with col_m_select:
        model_options = [
            "Support Vector Machine (Linear SVM)",
            "Regresión Logística Balanceada" if lang == "es" else "Balanced Logistic Regression",
            "Random Forest Classifier"
        ]
        selected_model_tab = st.selectbox(
            t('ml_select_model', lang),
            model_options
        )
        
        if "SVM" in selected_model_tab:
            active_eval = eval_svm
            active_name = "SVM Lineal" if lang == "es" else "Linear SVM"
        elif "Logística" in selected_model_tab or "Logistic" in selected_model_tab:
            active_eval = eval_lr
            active_name = "Regresión Logística" if lang == "es" else "Logistic Regression"
        else:
            active_eval = eval_rf
            active_name = "Random Forest"
            
        st.markdown(f"""
        <div class="hr-card">
            <h4 style="margin-top:0; color:#f8fafc;">{t('ml_metrics_title', lang, name=active_name)}</h4>
            <p><b>{t('ml_acc', lang)}</b> {active_eval['accuracy']:.2%}</p>
            <p><b>{t('ml_rec', lang)}</b> {active_eval['recall']:.2%}</p>
            <p><b>{t('ml_prec', lang)}</b> {active_eval['precision']:.2%}</p>
            <p><b>{t('ml_f1', lang)}</b> {active_eval['f1_score']:.2%}</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m_summary:
        st.plotly_chart(plot_confusion_matrix_heatmap(active_eval['confusion_matrix'], active_name, lang=lang), use_container_width=True)
        
    render_callout(t('ml_callout_imbalance', lang), "warning")
    
    # Feature Importances & Cross Validation
    col_feat_imp, col_cv = st.columns([7, 5])
    with col_feat_imp:
        st.plotly_chart(plot_feature_importance(trained_models['random_forest'], ml_data['feature_names'], lang=lang), use_container_width=True)
    with col_cv:
        st.markdown(f"#### {t('ml_cv_title', lang)}")
        cv_res = run_cross_validation(ml_data['X_train'], ml_data['y_train'], model_type='svm' if 'SVM' in selected_model_tab else 'logistic_regression')
        
        st.markdown(f"""
        - **{t('ml_cv_acc', lang)}** `{cv_res['mean_accuracy']:.2%}` ± `{cv_res['std_accuracy']:.2%}`
        - **{t('ml_cv_rec', lang)}** `{cv_res['mean_recall']:.2%}` ± `{cv_res['std_recall']:.2%}`
        - **{t('ml_cv_prec', lang)}** `{cv_res['mean_precision']:.2%}` ± `{cv_res['std_precision']:.2%}`
        - **{t('ml_cv_f1', lang)}** `{cv_res['mean_f1']:.2%}` ± `{cv_res['std_f1']:.2%}`
        """)
        
        st.markdown(t('ml_cv_desc', lang), unsafe_allow_html=True)
        
    # Dimensionality Reduction: PCA & t-SNE
    render_section_header(t('ml_dim_title', lang), t('ml_dim_sub', lang))
    
    pca_res = compute_pca_analysis(ml_data['X_scaled'], ml_data['y'])
    tsne_res = compute_tsne_projections(ml_data['X_scaled'], ml_data['y'])
    
    col_pca1, col_pca2 = st.columns(2)
    with col_pca1:
        st.plotly_chart(plot_pca_2d_scatter(pca_res['pca_df'], lang=lang), use_container_width=True)
    with col_pca2:
        st.plotly_chart(plot_pca_variance_curve(pca_res['cumulative_variance'], lang=lang), use_container_width=True)
        
    # t-SNE 3D & 2D
    st.plotly_chart(plot_tsne_3d_scatter(tsne_res['tsne_3d_df'], lang=lang), use_container_width=True)
    
    col_tsne2d, col_corr = st.columns([6, 6])
    with col_tsne2d:
        st.plotly_chart(plot_tsne_2d_scatter(tsne_res['tsne_2d_df'], lang=lang), use_container_width=True)
    with col_corr:
        st.plotly_chart(plot_kde_comparison(df_filtered, 'TotalWorkingYears', t('chart_kde_exp_title', lang), t('chart_kde_exp_x', lang), lang=lang), use_container_width=True)

# =============================================================================
# TAB 4: SIMULADOR INDIVIDUAL DE DESERCIÓN (WHAT-IF SIMULATOR)
# =============================================================================
with tab_simulator:
    render_section_header(
        t('sim_sec_title', lang),
        t('sim_sec_sub', lang)
    )
    
    with st.form("employee_simulation_form"):
        col_s1, col_s2, col_s3 = st.columns(3)
        
        with col_s1:
            st.markdown(f"##### {t('sim_sec_demo', lang)}")
            sim_age = st.slider(t('sim_age', lang), 18, 65, 32)
            sim_gender = st.selectbox(t('sim_gender', lang), ["Male", "Female"])
            sim_marital = st.selectbox(t('sim_marital', lang), ["Single", "Married", "Divorced"])
            sim_dept = st.selectbox(t('sim_dept', lang), all_depts)
            sim_role = st.selectbox(t('sim_role', lang), all_roles)
            sim_travel = st.selectbox(t('sim_travel', lang), ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
            sim_field = st.selectbox(t('sim_field', lang), sorted(df_clean['EducationField'].unique().tolist()))
            
        with col_s2:
            st.markdown(f"##### {t('sim_sec_comp', lang)}")
            sim_income = st.slider(t('sim_income', lang), 1000, 20000, 3500, step=250)
            sim_daily_rate = st.slider(t('sim_daily_rate', lang), 100, 1500, 800)
            sim_hourly_rate = st.slider(t('sim_hourly_rate', lang), 30, 100, 65)
            sim_monthly_rate = st.slider(t('sim_monthly_rate', lang), 2000, 27000, 14000)
            sim_hike = st.slider(t('sim_hike', lang), 10, 25, 14)
            sim_stock = st.slider(t('sim_stock', lang), 0, 3, 0)
            sim_level = st.slider(t('sim_level', lang), 1, 5, 1)
            sim_overtime = st.selectbox(t('sim_overtime', lang), ["Yes", "No"])
            
        with col_s3:
            st.markdown(f"##### {t('sim_sec_sat', lang)}")
            sim_env_sat = st.slider(t('sim_env_sat', lang), 1, 4, 2)
            sim_job_sat = st.slider(t('sim_job_sat', lang), 1, 4, 2)
            sim_involve = st.slider(t('sim_involve', lang), 1, 4, 2)
            sim_wlb = st.slider(t('sim_wlb', lang), 1, 4, 2)
            sim_rel_sat = st.slider(t('sim_rel_sat', lang), 1, 4, 2)
            sim_distance = st.slider(t('sim_distance', lang), 1, 30, 15)
            sim_companies = st.slider(t('sim_companies', lang), 0, 9, 2)
            sim_total_years = st.slider(t('sim_total_years', lang), 0, 40, 6)
            sim_years_company = st.slider(t('sim_years_company', lang), 0, 30, 3)
            sim_years_role = st.slider(t('sim_years_role', lang), 0, 18, 2)
            sim_years_promo = st.slider(t('sim_years_promo', lang), 0, 15, 0)
            sim_years_manager = st.slider(t('sim_years_manager', lang), 0, 17, 2)
            sim_trainings = st.slider(t('sim_trainings', lang), 0, 6, 2)
            sim_education = st.slider(t('sim_education', lang), 1, 5, 3)
            sim_perf_rating = st.slider(t('sim_perf_rating', lang), 1, 4, 3)
            
        submit_sim = st.form_submit_button(t('sim_submit_btn', lang), use_container_width=True)
        
    if submit_sim:
        sim_profile = {
            'Age': sim_age,
            'BusinessTravel': sim_travel,
            'DailyRate': sim_daily_rate,
            'Department': sim_dept,
            'DistanceFromHome': sim_distance,
            'Education': sim_education,
            'EducationField': sim_field,
            'EnvironmentSatisfaction': sim_env_sat,
            'Gender': sim_gender,
            'HourlyRate': sim_hourly_rate,
            'JobInvolvement': sim_involve,
            'JobLevel': sim_level,
            'JobRole': sim_role,
            'JobSatisfaction': sim_job_sat,
            'MaritalStatus': sim_marital,
            'MonthlyIncome': sim_income,
            'MonthlyRate': sim_monthly_rate,
            'NumCompaniesWorked': sim_companies,
            'OverTime': 1 if sim_overtime == 'Yes' else 0,
            'PercentSalaryHike': sim_hike,
            'PerformanceRating': sim_perf_rating,
            'RelationshipSatisfaction': sim_rel_sat,
            'StockOptionLevel': sim_stock,
            'TotalWorkingYears': sim_total_years,
            'TrainingTimesLastYear': sim_trainings,
            'WorkLifeBalance': sim_wlb,
            'YearsAtCompany': sim_years_company,
            'YearsInCurrentRole': sim_years_role,
            'YearsSinceLastPromotion': sim_years_promo,
            'YearsWithCurrManager': sim_years_manager
        }
        
        pred_res = predict_single_employee(sim_profile, ml_data, model_name='svm')
        
        # Localize risk tier label
        prob = pred_res['probability']
        if prob >= 0.70:
            tier_label = t('tier_critical', lang)
            color_variant = "danger"
        elif prob >= 0.40:
            tier_label = t('tier_moderate', lang)
            color_variant = "warning"
        else:
            tier_label = t('tier_low', lang)
            color_variant = "success"
            
        st.markdown("---")
        res_col1, res_col2 = st.columns([5, 7])
        
        with res_col1:
            render_kpi_card(
                t('sim_diag_title', lang),
                tier_label,
                f"{t('sim_diag_prob', lang)} {prob:.1%}",
                color_variant
            )
            
        with res_col2:
            st.markdown(f"#### {t('sim_action_title', lang)}")
            if prob >= 0.40:
                st.markdown(t('sim_action_high', lang), unsafe_allow_html=True)
            else:
                st.markdown(t('sim_action_low', lang), unsafe_allow_html=True)

# =============================================================================
# TAB 5: EXPLORADOR Y DESCARGA DE DATOS (DATA EXPLORER)
# =============================================================================
with tab_data:
    render_section_header(t('data_sec_title', lang), t('data_sec_sub', lang))
    
    col_d_info1, col_d_info2, kpi_col3 = st.columns(3)
    with col_d_info1:
        render_kpi_card(t('data_kpi_filtered', lang), f"{len(df_filtered):,}", t('data_kpi_filtered_sub', lang, total=len(df_raw)), "default")
    with col_d_info2:
        render_kpi_card(t('data_kpi_cols', lang), f"{df_filtered.shape[1]}", t('data_kpi_cols_sub', lang), "default")
    with kpi_col3:
        retention_rate = (100.0 - (float(df_filtered['Attrition_Binary'].astype(int).mean()) * 100)) if len(df_filtered) > 0 else 100.0
        render_kpi_card(t('data_kpi_retention', lang), f"{retention_rate:.1f}%", t('data_kpi_retention_sub', lang), "success")
        
    st.dataframe(df_filtered, use_container_width=True)
    
    st.markdown(get_csv_download_link(df_filtered, "dataset_hr_filtrado.csv", t('data_download_btn', lang)), unsafe_allow_html=True)
    
    with st.expander(t('data_expander_desc', lang)):
        st.dataframe(df_filtered.describe(), use_container_width=True)
        
    with st.expander(t('data_expander_corr', lang)):
        st.plotly_chart(plot_correlation_matrix(df_filtered, lang=lang), use_container_width=True)
