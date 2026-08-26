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
    st.markdown("### 🏢 **HR Intelligence Center**")
    st.markdown("<small style='color:#94a3b8;'>Plataforma Integral de Analítica & Predicción de Deserción</small>", unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("#### 🎯 **Filtros Globales de Plantilla**")
    
    # Department Filter
    all_depts = sorted(df_clean['Department'].unique().tolist())
    selected_depts = st.multiselect("Departamento:", all_depts, default=all_depts)
    
    # Job Role Filter
    all_roles = sorted(df_clean['JobRole'].unique().tolist())
    selected_roles = st.multiselect("Rol de Trabajo:", all_roles, default=[])
    
    # Gender Filter
    all_genders = sorted(df_clean['Gender'].unique().tolist())
    selected_genders = st.multiselect("Género:", all_genders, default=all_genders)
    
    # Age Range Filter
    min_age, max_age = int(df_clean['Age'].min()), int(df_clean['Age'].max())
    selected_age = st.slider("Rango de Edad:", min_age, max_age, (min_age, max_age))
    
    # Income Range Filter
    min_inc, max_inc = int(df_clean['MonthlyIncome'].min()), int(df_clean['MonthlyIncome'].max())
    selected_income = st.slider("Ingreso Mensual (USD):", min_inc, max_inc, (min_inc, max_inc), step=500)
    
    # Marital Status Filter
    all_marital = sorted(df_clean['MaritalStatus'].unique().tolist())
    selected_marital = st.multiselect("Estado Civil:", all_marital, default=all_marital)
    
    st.markdown("---")
    st.markdown("#### ⚙️ **Configuración del Modelo ML**")
    svm_c = st.slider("SVM Parámetro C (Regularización):", min_value=1.0, max_value=50.0, value=15.0, step=1.0)
    svm_weight = st.slider("Peso para Deserción (Class Weight Ratio):", min_value=1.0, max_value=20.0, value=5.0, step=0.5)
    
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#64748b;'>
        <b>Proyecto Modelo de Portafolio</b><br>
        Replicación y evolución de reporte analítico basado en Datapane hacia Streamlit 2.0.<br>
        <i>Dataset: IBM HR Analytics (1,470 registros)</i>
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
    title="Human Resources Attrition Intelligence Platform",
    subtitle="Diagnóstico integral de rotación de personal, análisis de equidad e ingresos, y predicción temprana de deserción laboral mediante Machine Learning (SVM, Regresión Logística y t-SNE 3D).",
    badge_text="Portfolio Showcase • Streamlit & Machine Learning Edition"
)

# -----------------------------------------------------------------------------
# Navigation Tabs
# -----------------------------------------------------------------------------
tab_article, tab_dashboard, tab_ml_studio, tab_simulator, tab_data = st.tabs([
    "📰 Reporte Ejecutivo (Article)",
    "📊 Dashboard Operativo (Dashboard)",
    "🧠 Machine Learning & t-SNE 3D",
    "🔮 Simulador Individual (What-If)",
    "💾 Explorador de Datos"
])

# =============================================================================
# TAB 1: REPORTE EJECUTIVO & CASO DE NEGOCIO (ARTICLE)
# =============================================================================
with tab_article:
    # Context KPIs Banner
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    with kpi_col1:
        render_kpi_card("Días Promedio para Cubrir Vacante", "42 Días", "Tiempo medio de reclutamiento", "warning")
    with kpi_col2:
        render_kpi_card("Coste Salarial por Reemplazo", "15% - 20%", "Del salario anual del empleado", "danger")
    with kpi_col3:
        total_emp = len(df_filtered)
        render_kpi_card("Plantilla Evaluada", f"{total_emp:,}", "Empleados activos en muestra", "default")
    with kpi_col4:
        att_sum = int(df_filtered['Attrition_Binary'].astype(int).sum()) if total_emp > 0 else 0
        att_rate = (float(df_filtered['Attrition_Binary'].astype(int).mean()) * 100) if total_emp > 0 else 0.0
        render_kpi_card("Tasa Global de Deserción", f"{att_rate:.1f}%", f"{att_sum} deserciones registradas", "danger" if att_rate > 15 else "success")
        
    render_section_header(
        "1. El Impacto Estratégico y Económico de la Rotación de Personal",
        "Contratar, capacitar y retener talento calificado son desafíos críticos para cualquier organización moderna."
    )
    
    st.markdown("""
    Contratar, capacitar y retener empleados son tareas sumamente complejas que requieren grandes inversiones de capital, tiempo y habilidades.
    
    > **Dato Clave de Industria:** *"Las pequeñas y medianas empresas dedican hasta un **40% de su tiempo** en tareas que no generan ingresos directos, como los procesos de contratación y reemplazo."*
    
    Por este motivo, resulta fundamental dedicar recursos analíticos para **identificar las causas raíz de la rotación de personal**, retener a los colaboradores clave y reducir la fuga de conocimiento acumulado. Al minimizar la deserción temprana, las empresas liberan capacidad financiera y operativa para innovar y crecer.
    """)
    
    render_callout("""
    <b>Acerca del Conjunto de Datos:</b> Este estudio utiliza el dataset oficial <i>IBM HR Analytics Employee Attrition & Performance</i>, compuesto por 1,470 perfiles profesionales y 35 dimensiones laborales (satisfacción en el entorno, equilibrio trabajo-vida, ingresos, nivel del puesto, distancia al hogar y evaluaciones de desempeño).
    """, "info")
    
    # Age vs Attrition Section
    render_section_header("2. Dinámica Generacional: Deserción en Función de la Edad", "Análisis del comportamiento de renuncia en los diferentes rangos etarios.")
    
    col_age_chart, col_age_text = st.columns([7, 5])
    with col_age_chart:
        st.plotly_chart(plot_attrition_vs_age(df_filtered), use_container_width=True)
    with col_age_text:
        st.markdown("""
        #### 📌 Hallazgos Principales:
        - **Pico de Deserción en Jóvenes Profesionales:** La tasa de deserción es significativamente más elevada en edades comprendidas entre **18 y 30 años**, tras lo cual desciende de forma marcada.
        - **Riesgo en Colaboradores en sus 30s:** La coincidencia de renuncias alrededor de los 30 años representa el mayor impacto financiero para la empresa, dado que estos perfiles ya han recibido capacitaciones especializadas y se encuentran en su etapa de mayor rendimiento productivo.
        - **Estabilidad Madura:** Los colaboradores mayores de 40 años demuestran una lealtad y retención significativamente superior, impulsada por mayor satisfacción y niveles de compensación consolidados.
        """)
        
    # Job Role & Income Section
    render_section_header("3. Roles en Zona Roja y Distribución de Ingresos", "Identificación de puestos con mayor vulnerabilidad y análisis de compensaciones.")
    
    col_role_chart, col_role_box = st.columns([6, 6])
    with col_role_chart:
        st.plotly_chart(plot_attrition_by_category(df_filtered, 'JobRole', "Deserción por Rol de Trabajo (Job Role)", "Puesto"), use_container_width=True)
    with col_role_box:
        st.plotly_chart(plot_income_by_role(df_filtered), use_container_width=True)
        
    st.markdown("""
    #### ⚠️ Diagnóstico por Departamentos y Puestos:
    1. **Representantes de Ventas (*Sales Representatives*):** Zona de **Alerta Roja**. La relación entre retención y deserción es casi de **1:1**. La causa principal identificada es un ingreso mensual medio sustancialmente inferior al del resto de la empresa y alta presión de metas.
    2. **Técnicos de Laboratorio (*Laboratory Technicians*):** Zona de **Alto Riesgo**. Área técnica altamente sensible donde la pérdida de personal implica perder la inversión en certificaciones y manejo de instrumentación especializada.
    3. **Recursos Humanos e Investigadores Científicos:** Zonas de **Alerta Amarilla**. Colaboradores con acceso a información confidencial y desarrollo estratégico donde esquemas de trabajo híbrido (e.g. 3 días presencial / 2 días remoto) pueden elevar drásticamente la satisfacción.
    """)
    
    # Gender Equity Section
    render_section_header("4. Auditoría de Equidad Salarial y Demografía por Género", "Evaluación de posibles sesgos de género en remuneración y composición laboral.")
    
    col_gen_box, col_gen_donut = st.columns([6, 6])
    with col_gen_box:
        st.plotly_chart(plot_gender_income_box(df_filtered), use_container_width=True)
    with col_gen_donut:
        st.plotly_chart(plot_gender_donut(df_filtered), use_container_width=True)
        
    render_callout("""
    <b>Conclusión de Equidad:</b> La distribución de ingresos entre hombres y mujeres se encuentra equilibrada en todos los percentiles salariales, demostrando ausencia de brechas salariales sistemáticas de género en la organización.
    """, "success")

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
        render_kpi_card("Posibles Deserciones Detectadas", f"{len(possible_lefts)}", f"En muestra de prueba ({len(test_df_subset)} empleados)", "danger")
    with kpi_d2:
        render_kpi_card("Depto. con Mayor Riesgo", f"{highest_risk_dept_name}", "Basado en tasa de renuncia relativa", "warning")
    with kpi_d3:
        render_kpi_card("Tasa Máxima de Deserción", f"{highest_risk_rate:.1%}", f"En departamento de {highest_risk_dept_name}", "danger")
    with kpi_d4:
        recall_val = eval_svm['recall']
        render_kpi_card("Sensibilidad del Modelo (Recall)", f"{recall_val:.1%}", "Capacidad de capturar renuncias reales", "success")
        
    render_section_header("Distribución Operativa del Riesgo de Deserción", "Desglose de colaboradores clasificados en riesgo por departamento y rol.")
    
    col_p_dept, col_p_role = st.columns([5, 7])
    with col_p_dept:
        st.plotly_chart(plot_possible_attritions_dept(dept_at_risk), use_container_width=True)
    with col_p_role:
        role_at_risk = possible_lefts['JobRole'].value_counts()
        st.plotly_chart(plot_possible_attritions_role(role_at_risk), use_container_width=True)
        
    render_section_header("Tabla de Auditoría de Empleados en Riesgo", "Listado individualizado de colaboradores con alta probabilidad de deserción detectados por el modelo de ML.")
    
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
    
    st.markdown(get_csv_download_link(possible_lefts, "empleados_en_riesgo_hr.csv", "📥 Descargar Lista de Empleados en Riesgo (CSV)"), unsafe_allow_html=True)
    
    render_callout("""
    <b>Guía Metodológica de Indicadores:</b>
    <ul>
        <li><b>Posibles Deserciones:</b> Total de colaboradores que el algoritmo clasifica como candidatos a renuncia en el conjunto de prueba.</li>
        <li><b>Tasa de Deserción Relativa:</b> Razón entre las deserciones proyectadas y el tamaño total de la muestra en cada departamento.</li>
        <li><b>Priorización:</b> Recursos Humanos debe focalizar entrevistas de retención y revisión de paquetes salariales en los perfiles con probabilidad superior al 70%.</li>
    </ul>
    """, "info")

# =============================================================================
# TAB 3: MACHINE LEARNING & REDUCCIÓN DE DIMENSIONALIDAD (TECHNICAL STUDIO)
# =============================================================================
with tab_ml_studio:
    render_section_header("Evaluación y Rendimiento de Modelos de Machine Learning", "Comparativa de algoritmos de clasificación bajo condiciones de clases desbalanceadas.")
    
    col_m_select, col_m_summary = st.columns([4, 8])
    with col_m_select:
        selected_model_tab = st.selectbox(
            "Seleccionar Modelo para Inspección:",
            ["Support Vector Machine (Linear SVM)", "Regresión Logística Balanceada", "Random Forest Classifier"]
        )
        
        if "SVM" in selected_model_tab:
            active_eval = eval_svm
            active_name = "SVM Lineal"
        elif "Logística" in selected_model_tab:
            active_eval = eval_lr
            active_name = "Regresión Logística"
        else:
            active_eval = eval_rf
            active_name = "Random Forest"
            
        st.markdown(f"""
        <div class="hr-card">
            <h4 style="margin-top:0; color:#f8fafc;">Métricas ({active_name}):</h4>
            <p><b>Exactitud (Accuracy):</b> {active_eval['accuracy']:.2%}</p>
            <p><b>Sensibilidad (Recall):</b> {active_eval['recall']:.2%}</p>
            <p><b>Precisión:</b> {active_eval['precision']:.2%}</p>
            <p><b>F1-Score:</b> {active_eval['f1_score']:.2%}</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col_m_summary:
        st.plotly_chart(plot_confusion_matrix_heatmap(active_eval['confusion_matrix'], active_name), use_container_width=True)
        
    render_callout("""
    <b>Manejo del Desbalanceo de Clases:</b> En problemas de deserción de RRHH, la clase de interés (<i>Attrition = 1</i>) es minoritaria (~16%). Un modelo ingenuo sin ajuste de pesos predeciría siempre retención con 84% de exactitud pero cero utilidad práctica. Mediante <b>class_weighting</b> penalizamos severamente los Falsos Negativos (Error Tipo II: no detectar a un empleado que va a renunciar), maximizando el <b>Recall</b>.
    """, "warning")
    
    # Feature Importances & Cross Validation
    col_feat_imp, col_cv = st.columns([7, 5])
    with col_feat_imp:
        st.plotly_chart(plot_feature_importance(trained_models['random_forest'], ml_data['feature_names']), use_container_width=True)
    with col_cv:
        st.markdown("#### 🔄 **Validación Cruzada K-Fold (10 Splits)**")
        cv_res = run_cross_validation(ml_data['X_train'], ml_data['y_train'], model_type='svm' if 'SVM' in selected_model_tab else 'logistic_regression')
        
        st.markdown(f"""
        - **Accuracy Promedio:** `{cv_res['mean_accuracy']:.2%}` ± `{cv_res['std_accuracy']:.2%}`
        - **Recall Promedio (Sensibilidad):** `{cv_res['mean_recall']:.2%}` ± `{cv_res['std_recall']:.2%}`
        - **Precisión Promedio:** `{cv_res['mean_precision']:.2%}` ± `{cv_res['std_precision']:.2%}`
        - **F1-Score Promedio:** `{cv_res['mean_f1']:.2%}` ± `{cv_res['std_f1']:.2%}`
        """)
        
        st.markdown("""
        La validación cruzada confirma una capacidad de generalización consistente en datos no observados, evitando el sobreajuste (*overfitting*).
        """)
        
    # Dimensionality Reduction: PCA & t-SNE
    render_section_header("Reducción de Dimensionalidad: PCA & t-SNE 2D/3D", "Proyección no lineal de 30+ variables laborales para visualizar la separabilidad del clúster de deserción.")
    
    pca_res = compute_pca_analysis(ml_data['X_scaled'], ml_data['y'])
    tsne_res = compute_tsne_projections(ml_data['X_scaled'], ml_data['y'])
    
    col_pca1, col_pca2 = st.columns(2)
    with col_pca1:
        st.plotly_chart(plot_pca_2d_scatter(pca_res['pca_df']), use_container_width=True)
    with col_pca2:
        st.plotly_chart(plot_pca_variance_curve(pca_res['cumulative_variance']), use_container_width=True)
        
    # t-SNE 3D & 2D
    st.plotly_chart(plot_tsne_3d_scatter(tsne_res['tsne_3d_df']), use_container_width=True)
    
    col_tsne2d, col_corr = st.columns([6, 6])
    with col_tsne2d:
        st.plotly_chart(plot_tsne_2d_scatter(tsne_res['tsne_2d_df']), use_container_width=True)
    with col_corr:
        st.plotly_chart(plot_kde_comparison(df_filtered, 'TotalWorkingYears', "Años Totales de Experiencia Laboral (KDE)", "Años de Trabajo"), use_container_width=True)

# =============================================================================
# TAB 4: SIMULADOR INDIVIDUAL DE DESERCIÓN (WHAT-IF SIMULATOR)
# =============================================================================
with tab_simulator:
    render_section_header(
        "🔮 Simulador Interactivo de Riesgo de Deserción",
        "Ajuste los parámetros del perfil de un empleado para predecir instantáneamente su probabilidad de renuncia y recibir recomendaciones preventivas."
    )
    
    with st.form("employee_simulation_form"):
        col_s1, col_s2, col_s3 = st.columns(3)
        
        with col_s1:
            st.markdown("##### 👤 **Datos Demográficos y de Puesto**")
            sim_age = st.slider("Edad:", 18, 65, 32)
            sim_gender = st.selectbox("Género:", ["Male", "Female"])
            sim_marital = st.selectbox("Estado Civil:", ["Single", "Married", "Divorced"])
            sim_dept = st.selectbox("Departamento:", all_depts)
            sim_role = st.selectbox("Rol de Trabajo:", all_roles)
            sim_travel = st.selectbox("Viajes de Negocio:", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
            sim_field = st.selectbox("Campo de Educación:", sorted(df_clean['EducationField'].unique().tolist()))
            
        with col_s2:
            st.markdown("##### 💼 **Compensación y Desempeño**")
            sim_income = st.slider("Salario Mensual (USD):", 1000, 20000, 3500, step=250)
            sim_daily_rate = st.slider("Tarifa Diaria (Daily Rate):", 100, 1500, 800)
            sim_hourly_rate = st.slider("Tarifa por Hora (Hourly Rate):", 30, 100, 65)
            sim_monthly_rate = st.slider("Tarifa Mensual (Monthly Rate):", 2000, 27000, 14000)
            sim_hike = st.slider("Porcentaje de Aumento Salarial (%):", 10, 25, 14)
            sim_stock = st.slider("Nivel de Stock Options:", 0, 3, 0)
            sim_level = st.slider("Nivel del Puesto (Job Level 1-5):", 1, 5, 1)
            sim_overtime = st.selectbox("Trabaja Horas Extra (OverTime):", ["Yes", "No"])
            
        with col_s3:
            st.markdown("##### 🌟 **Satisfacción y Trayectoria**")
            sim_env_sat = st.slider("Satisfacción con el Entorno (1-4):", 1, 4, 2)
            sim_job_sat = st.slider("Satisfacción con el Trabajo (1-4):", 1, 4, 2)
            sim_involve = st.slider("Involucramiento en el Trabajo (1-4):", 1, 4, 2)
            sim_wlb = st.slider("Equilibrio Vida-Trabajo (1-4):", 1, 4, 2)
            sim_rel_sat = st.slider("Satisfacción en Relaciones (1-4):", 1, 4, 2)
            sim_distance = st.slider("Distancia de Casa al Trabajo (km):", 1, 30, 15)
            sim_companies = st.slider("Empresas Previas en que ha Trabajado:", 0, 9, 2)
            sim_total_years = st.slider("Años Totales de Experiencia:", 0, 40, 6)
            sim_years_company = st.slider("Años en la Compañía Actual:", 0, 30, 3)
            sim_years_role = st.slider("Años en el Rol Actual:", 0, 18, 2)
            sim_years_promo = st.slider("Años desde Última Promoción:", 0, 15, 0)
            sim_years_manager = st.slider("Años con el Manager Actual:", 0, 17, 2)
            sim_trainings = st.slider("Capacitaciones el Último Año:", 0, 6, 2)
            sim_education = st.slider("Nivel Educativo (1-5):", 1, 5, 3)
            sim_perf_rating = st.slider("Calificación de Desempeño (1-4):", 1, 4, 3)
            
        submit_sim = st.form_submit_button("🚀 Evaluar Riesgo de Deserción del Perfil", use_container_width=True)
        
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
        
        st.markdown("---")
        res_col1, res_col2 = st.columns([5, 7])
        
        with res_col1:
            render_kpi_card(
                "Nivel de Riesgo Diagnosticado",
                f"{pred_res['risk_tier']}",
                f"Probabilidad de Deserción: {pred_res['probability']:.1%}",
                pred_res['risk_color']
            )
            
        with res_col2:
            st.markdown(f"""
            #### 📋 **Plan de Acción Sugerido para RRHH:**
            """)
            if pred_res['probability'] >= 0.50:
                st.markdown("""
                - 🔴 **Intervención Prioritaria:** Programar una sesión 1:1 de clima laboral en los próximos 7 días.
                - 💰 **Revisión de Compensación:** Evaluar ajuste de banda salarial o incremento de *Stock Options*.
                - ⏱️ **Mitigación de Horas Extra:** Si el colaborador realiza *OverTime*, reducir la sobrecarga de trabajo asignando soporte operativo.
                - 🏡 **Flexibilidad:** Ofrecer esquema de trabajo híbrido si la distancia al hogar es mayor a 10 km.
                """)
            else:
                st.markdown("""
                - 🟢 **Perfil Estable:** El colaborador muestra indicadores consistentes de compromiso y retención.
                - 📈 **Mantenimiento:** Continuar con los planes de desarrollo y capacitación anual para mantener el alto involucramiento.
                """)

# =============================================================================
# TAB 5: EXPLORADOR Y DESCARGA DE DATOS (DATA EXPLORER)
# =============================================================================
with tab_data:
    render_section_header("Explorador y Exportación de Datos", "Consulte y descargue el conjunto de datos completo o filtrado.")
    
    col_d_info1, col_d_info2, kpi_col3 = st.columns(3)
    with col_d_info1:
        render_kpi_card("Registros Filtrados", f"{len(df_filtered):,}", f"De un total de {len(df_raw):,}", "default")
    with col_d_info2:
        render_kpi_card("Columnas Disponibles", f"{df_filtered.shape[1]}", "Variables demográficas y laborales", "default")
    with kpi_col3:
        retention_rate = (100.0 - (float(df_filtered['Attrition_Binary'].astype(int).mean()) * 100)) if len(df_filtered) > 0 else 100.0
        render_kpi_card("Tasa de Retención Filtrada", f"{retention_rate:.1f}%", "Permanencia en la organización", "success")
        
    st.dataframe(df_filtered, use_container_width=True)
    
    st.markdown(get_csv_download_link(df_filtered, "dataset_hr_filtrado.csv", "📥 Descargar Conjunto de Datos Filtrado (CSV)"), unsafe_allow_html=True)
    
    with st.expander("📊 Ver Resumen Estadístico Detallado (Descriptive Statistics)"):
        st.dataframe(df_filtered.describe(), use_container_width=True)
        
    with st.expander("🔍 Ver Matriz de Correlación Completa"):
        st.plotly_chart(plot_correlation_matrix(df_filtered), use_container_width=True)
