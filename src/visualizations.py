import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from scipy import stats

# Cohesive modern theme constants
DARK_BG = "#0f172a"
CARD_BG = "#1e293b"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
TEXT_COLOR = "#f8fafc"
MUTED_TEXT = "#94a3b8"
COLOR_RETENTION = "#3b82f6"  # Vibrant Blue
COLOR_ATTRITION = "#ef4444"  # Vibrant Red/Coral

ROLE_COLORS = ['#3b82f6', '#ef4444', '#10b981', '#8b5cf6', '#06b6d4', '#ec4899', '#f59e0b', '#14b8a6', '#6366f1']

def apply_chart_theme(fig, title: str = "", height: int = 450):
    """
    Applies unified dark glassmorphism styling to all Plotly figures.
    """
    fig.update_layout(
        title={
            'text': f"<b>{title}</b>" if title else "",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': TEXT_COLOR}
        },
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': TEXT_COLOR, 'family': 'sans-serif'},
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=TEXT_COLOR)
        ),
        yaxis=dict(
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont=dict(color=MUTED_TEXT),
            title_font=dict(color=TEXT_COLOR)
        ),
        legend=dict(
            bgcolor='rgba(30, 41, 59, 0.6)',
            bordercolor=GRID_COLOR,
            borderwidth=1,
            font=dict(color=TEXT_COLOR)
        )
    )
    return fig

def plot_attrition_overview(df: pd.DataFrame):
    """
    Generates Donut chart of Attrition vs Retention.
    """
    # Count retention vs attrition
    no_count = df[df['Attrition_Binary'] == 0].shape[0]
    yes_count = df[df['Attrition_Binary'] == 1].shape[0]
    labels = ['Retención (No)', 'Deserción (Yes)']
    values = [no_count, yes_count]
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.65,
        marker=dict(colors=[COLOR_RETENTION, COLOR_ATTRITION], line=dict(color='#0f172a', width=2)),
        textinfo='label+percent',
        hoverinfo='label+value+percent'
    )])
    
    return apply_chart_theme(fig, title="Proporción General de Deserción vs Retención", height=380)

def plot_attrition_vs_age(df: pd.DataFrame):
    """
    Replicates fig2: Grouped Bar Chart of Attrition & Retention across Ages.
    """
    ages = sorted(df['Age'].unique())
    retention_counts = []
    attrition_counts = []
    
    for age in ages:
        subset = df[df['Age'] == age]['Attrition_Binary']
        val_counts = subset.value_counts()
        retention_counts.append(val_counts.get(0, 0))
        attrition_counts.append(val_counts.get(1, 0))
        
    fig = go.Figure(data=[
        go.Bar(name='Retención (No)', x=ages, y=retention_counts, marker_color=COLOR_RETENTION),
        go.Bar(name='Deserción (Yes)', x=ages, y=attrition_counts, marker_color=COLOR_ATTRITION)
    ])
    fig.update_layout(barmode='group', xaxis_title="Edad del Empleado", yaxis_title="Número de Empleados")
    return apply_chart_theme(fig, title="Deserción vs Edad de Empleados (Attrition vs Age)", height=430)

def plot_attrition_by_category(df: pd.DataFrame, column: str, title: str, x_label: str):
    """
    Replicates fig3 (JobRole), fig4 (MaritalStatus), fig5 (JobInvolvement), fig6 (JobLevel).
    """
    categories = sorted(df[column].dropna().unique())
    retention_counts = []
    attrition_counts = []
    
    for cat in categories:
        subset = df[df[column] == cat]['Attrition_Binary']
        val_counts = subset.value_counts()
        retention_counts.append(val_counts.get(0, 0))
        attrition_counts.append(val_counts.get(1, 0))
        
    fig = go.Figure(data=[
        go.Bar(name='Retención (No)', x=categories, y=retention_counts, marker_color=COLOR_RETENTION),
        go.Bar(name='Deserción (Yes)', x=categories, y=attrition_counts, marker_color=COLOR_ATTRITION)
    ])
    fig.update_layout(barmode='group', xaxis_title=x_label, yaxis_title="Número de Empleados")
    return apply_chart_theme(fig, title=title, height=430)

def plot_income_by_role(df: pd.DataFrame):
    """
    Replicates fig8: Interactive Boxplots of Monthly Income across Job Roles.
    """
    roles = sorted(df['JobRole'].unique())
    fig = go.Figure()
    
    for i, role in enumerate(roles):
        incomes = df[df['JobRole'] == role]['MonthlyIncome']
        fig.add_trace(go.Box(
            y=incomes,
            name=role,
            marker_color=ROLE_COLORS[i % len(ROLE_COLORS)],
            boxmean=True,
            jitter=0.2,
            pointpos=-1.5,
            boxpoints='outliers'
        ))
        
    fig.update_layout(
        xaxis_title="Rol de Trabajo (Job Role)",
        yaxis_title="Ingreso Mensual (USD)",
        showlegend=False
    )
    return apply_chart_theme(fig, title="Distribución de Ingresos Mensuales por Rol de Trabajo", height=460)

def plot_gender_income_box(df: pd.DataFrame):
    """
    Replicates fig7: Monthly Income distribution by Gender.
    """
    fig = px.box(
        df,
        x="MonthlyIncome",
        y="Gender",
        color="Gender",
        orientation="h",
        color_discrete_map={"Male": "#3b82f6", "Female": "#ec4899"}
    )
    fig.update_layout(showlegend=False, xaxis_title="Ingreso Mensual (USD)", yaxis_title="Género")
    return apply_chart_theme(fig, title="Distribución Salarial por Género", height=320)

def plot_gender_donut(df: pd.DataFrame):
    """
    Replicates fig10: Proportion of Employees by Gender.
    """
    counts = df['Gender'].value_counts()
    fig = go.Figure(data=[go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.6,
        marker=dict(colors=["#3b82f6", "#ec4899"], line=dict(color='#0f172a', width=2)),
        textinfo='label+percent'
    )])
    return apply_chart_theme(fig, title="Distribución de la Plantilla por Género", height=320)

def plot_kde_comparison(df: pd.DataFrame, column: str, title: str, xlabel: str):
    """
    Replicates KDE density plots for numerical features comparing leavers and stayers.
    """
    leavers = df[df['Attrition_Binary'] == 1][column].dropna().values
    stayers = df[df['Attrition_Binary'] == 0][column].dropna().values
    
    # Calculate Gaussian KDE curves
    x_grid = np.linspace(df[column].min(), df[column].max(), 200)
    kde_leavers = stats.gaussian_kde(leavers)(x_grid) if len(leavers) > 1 else np.zeros_like(x_grid)
    kde_stayers = stats.gaussian_kde(stayers)(x_grid) if len(stayers) > 1 else np.zeros_like(x_grid)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_grid, y=kde_stayers, mode='lines', fill='tozeroy',
        name='Empleados que se Quedan', line=dict(color=COLOR_RETENTION, width=2),
        fillcolor='rgba(59, 130, 246, 0.2)'
    ))
    fig.add_trace(go.Scatter(
        x=x_grid, y=kde_leavers, mode='lines', fill='tozeroy',
        name='Empleados que se Marchan', line=dict(color=COLOR_ATTRITION, width=2),
        fillcolor='rgba(239, 68, 68, 0.25)'
    ))
    
    fig.update_layout(xaxis_title=xlabel, yaxis_title="Densidad Estimada")
    return apply_chart_theme(fig, title=title, height=380)

def plot_correlation_matrix(df: pd.DataFrame):
    """
    Replicates fig0/fig1: Full correlation matrix heatmap.
    """
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr().round(2)
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu_r',
        zmin=-1,
        zmax=1,
        colorbar=dict(title="Correlación")
    ))
    
    fig.update_layout(xaxis_tickangle=-45)
    return apply_chart_theme(fig, title="Matriz de Correlación Numérica", height=650)

def plot_possible_attritions_dept(dept_series: pd.Series):
    """
    Replicates fig11: Predicted Attritions per Department.
    """
    fig = go.Figure(data=[go.Bar(
        x=dept_series.index,
        y=dept_series.values,
        marker=dict(color=dept_series.values, colorscale='Reds', line=dict(color='#0f172a', width=1)),
        text=dept_series.values,
        textposition='auto'
    )])
    fig.update_layout(xaxis_title="Departamento", yaxis_title="Empleados en Riesgo")
    return apply_chart_theme(fig, title="Posibles Deserciones por Departamento", height=380)

def plot_possible_attritions_role(role_series: pd.Series):
    """
    Replicates fig12: Predicted Attritions per Job Role.
    """
    fig = go.Figure(data=[go.Bar(
        x=role_series.index,
        y=role_series.values,
        marker=dict(color=role_series.values, colorscale='Viridis', line=dict(color='#0f172a', width=1)),
        text=role_series.values,
        textposition='auto'
    )])
    fig.update_layout(xaxis_title="Rol de Trabajo", yaxis_title="Empleados en Riesgo", xaxis_tickangle=-30)
    return apply_chart_theme(fig, title="Posibles Deserciones por Rol de Trabajo", height=420)

def plot_confusion_matrix_heatmap(cm: np.ndarray, model_name: str = "SVM"):
    """
    Visualizes Confusion Matrix with TP, TN, FP, FN annotations.
    """
    labels = ["Retención (0)", "Deserción (1)"]
    annotations = []
    
    total = np.sum(cm)
    for i in range(2):
        for j in range(2):
            text = f"<b>{cm[i][j]}</b><br>({cm[i][j]/total:.1%})"
            annotations.append(dict(
                x=labels[j], y=labels[i], text=text,
                showarrow=False, font=dict(color='white', size=14)
            ))
            
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale=[[0, '#1e293b'], [1, '#4f46e5']],
        showscale=False
    ))
    
    fig.update_layout(
        annotations=annotations,
        xaxis_title="Predicción del Modelo",
        yaxis_title="Valor Real",
        yaxis_autorange='reversed'
    )
    return apply_chart_theme(fig, title=f"Matriz de Confusión ({model_name})", height=380)

def plot_pca_2d_scatter(pca_df: pd.DataFrame):
    """
    Visualizes 2D PCA Scatter clústeres.
    """
    fig = px.scatter(
        pca_df,
        x='PCA 1',
        y='PCA 2',
        color='Attrition_Label',
        color_discrete_map={'Retención (No)': COLOR_RETENTION, 'Deserción (Yes)': COLOR_ATTRITION},
        opacity=0.75,
        hover_data=['PCA 1', 'PCA 2']
    )
    return apply_chart_theme(fig, title="Proyección 2D por Análisis de Componentes Principales (PCA)", height=450)

def plot_pca_variance_curve(cum_var: np.ndarray):
    """
    Visualizes Cumulative Explained Variance Curve.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(1, len(cum_var) + 1)),
        y=cum_var,
        mode='lines+markers',
        line=dict(color='#8b5cf6', width=3),
        marker=dict(size=5, color='#c4b5fd')
    ))
    fig.add_hline(y=90, line_dash="dash", line_color="#f59e0b", annotation_text="90% Varianza")
    fig.update_layout(xaxis_title="Número de Componentes", yaxis_title="Varianza Explicada Acumulada (%)")
    return apply_chart_theme(fig, title="Curva de Varianza Explicada Acumulada (PCA)", height=400)

def plot_tsne_2d_scatter(tsne_df: pd.DataFrame):
    """
    Replicates fig_11: 2D t-SNE scatter plot.
    """
    fig = px.scatter(
        tsne_df,
        x='X',
        y='Y',
        color='Attrition_Label',
        color_discrete_map={'Retención (No)': COLOR_RETENTION, 'Deserción (Yes)': COLOR_ATTRITION},
        opacity=0.8,
        title="Proyección 2D t-SNE del Dataset HR"
    )
    return apply_chart_theme(fig, title="Proyección 2D t-SNE (Clustering No Lineal)", height=450)

def plot_tsne_3d_scatter(tsne_3d_df: pd.DataFrame):
    """
    Replicates fig9: 3D t-SNE interactive WebGL scatter plot.
    """
    fig = go.Figure(data=[go.Scatter3d(
        x=tsne_3d_df['X'],
        y=tsne_3d_df['Y'],
        z=tsne_3d_df['Z'],
        mode='markers',
        marker=dict(
            size=3.5,
            color=tsne_3d_df['Attrition'],
            colorscale=[[0, '#3b82f6'], [1, '#ef4444']],
            opacity=0.85,
            colorbar=dict(title="Attrition", thickness=15, len=0.6)
        ),
        text=tsne_3d_df['Attrition_Label'],
        hoverinfo='text+x+y+z',
        name='Empleados'
    )])
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(gridcolor=GRID_COLOR, backgroundcolor='rgba(0,0,0,0)'),
            yaxis=dict(gridcolor=GRID_COLOR, backgroundcolor='rgba(0,0,0,0)'),
            zaxis=dict(gridcolor=GRID_COLOR, backgroundcolor='rgba(0,0,0,0)')
        )
    )
    return apply_chart_theme(fig, title="Proyección 3D Interactiva t-SNE (t-SNE 3D Embeddings)", height=550)

def plot_feature_importance(rf_model, feature_names: list, top_n: int = 12):
    """
    Plots top predictive features influencing employee attrition.
    """
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    top_features = [feature_names[i] for i in indices]
    top_scores = [importances[i] for i in indices]
    
    fig = go.Figure(data=[go.Bar(
        x=top_scores[::-1],
        y=top_features[::-1],
        orientation='h',
        marker=dict(
            color=top_scores[::-1],
            colorscale=[[0, '#312e81'], [0.5, '#4f46e5'], [1, '#818cf8']],
            line=dict(color='#0f172a', width=1)
        )
    )])
    fig.update_layout(xaxis_title="Importancia Relativa (Gini Importance)", yaxis_title="Variable")
    return apply_chart_theme(fig, title=f"Top {top_n} Factores Determinantes en la Deserción Laboral", height=450)
