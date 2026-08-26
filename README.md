# 👥 Human Resources Attrition Intelligence Platform
### *Plataforma de Analítica de Recursos Humanos, Diagnóstico de Retención y Predicción de Deserción con Machine Learning*

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 1. Resumen Ejecutivo y Caso de Negocio

Contratar, capacitar y retener talento calificado son desafíos críticos para cualquier organización moderna. La rotación involuntaria o prematura de personal genera altos sobrecostos operativos:

* ⏱️ **42 Días:** Tiempo promedio que requiere una organización para cubrir una vacante calificada.
* 💸 **15% a 20% del Salario Anual:** Coste financiero directo e indirecto asociado al reclutamiento, *onboarding* y curva de aprendizaje de un nuevo colaborador.
* ⏳ **40% del Tiempo en PyMEs:** Dedicado a tareas no productivas ni generadoras de ingresos directos.

Esta plataforma transforma el análisis retrospectivo tradicional en un **sistema predictivo y prescriptivo en tiempo real**, permitiendo a los líderes de Recursos Humanos (*People Analytics*) anticiparse a la deserción, priorizar planes de retención y optimizar los recursos organizacionales.

---

## 🔄 2. Evolución del Proyecto: De Datapane a Streamlit 2.0

Este proyecto nace como la modernización y evolución total del reporte original desarrollado en el notebook [`reference/Datapane RH Report.ipynb`](reference/Datapane%20RH%20Report.ipynb), el cual dependía de la librería **Datapane** (actualmente descontinuada). 

### 🚀 Mejoras Implementadas en esta Versión Streamlit:
| Dimensión | Versión Anterior (Datapane) | Nueva Plataforma (Streamlit) |
| :--- | :--- | :--- |
| **Interactividad** | Reporte estático en HTML generado en batch | Dashboard 100% reactivo con filtros globales y sliders en tiempo real |
| **Simulación What-If** | No disponible | **Simulador individual** para evaluar el riesgo de cualquier perfil en segundos |
| **Diseño Visual** | Plantilla básica por defecto | Estética *Dark Glassmorphism*, tarjetas KPI con micro-indicadores y badges |
| **Reducción de Dimensionalidad** | Código disperso en celdas | Visualizador interactivo **PCA 2D y t-SNE 3D rotatorio** con aceleración WebGL |
| **Despliegue** | Servidor propietario inactivo | **Despliegue 1-Click** en Streamlit Cloud, Render o Hugging Face Spaces |
| **Rendimiento** | Re-ejecución total requerida | Caché inteligente (`@st.cache_data`, `@st.cache_resource`) de alta velocidad |

---

## 🧭 3. Módulos y Pestañas de la Aplicación

### 📰 1. Reporte Ejecutivo & Caso de Negocio (Article)
- KPIs de impacto económico (costes de reemplazo, días medios de vacante).
- Análisis etario: Demostración del pico de deserción en jóvenes (18-30 años) y su impacto financiero en perfiles senior.
- Diagnóstico por Puestos: Detección de zonas rojas (Representantes de Ventas con relación 1:1, Técnicos de Laboratorio) y zonas amarillas (RRHH, Investigadores).
- Auditoría de Equidad de Género: Comprobación de equilibrio salarial y composición demográfica.

### 📊 2. Dashboard Operativo de Retención (Dashboard)
- Identificación en tiempo real de colaboradores en riesgo en la muestra de auditoría.
- Gráficos de posibles renuncias por departamento y rol de trabajo.
- Tabla interactiva de empleados con score de probabilidad y descarga directa en CSV.

### 🧠 3. Machine Learning & t-SNE 3D (Technical Studio)
- Comparación de modelos: **Support Vector Machine (Linear SVM)**, **Regresión Logística Balanceada** y **Random Forest**.
- Tratamiento de clases desbalanceadas mediante ponderación de pesos (*class weighting*) para maximizar el **Recall** (minimizar el Error Tipo II).
- Matrices de confusión interactivas, métricas completas y Validación Cruzada K-Fold (10 splits).
- Gráfico de importancia de características (*Feature Importance*).
- **Proyecciones PCA y t-SNE en 2D y 3D interactivo**.

### 🔮 4. Simulador Individual de Deserción (What-If)
- Formulario interactivo con más de 25 variables laborales (compensación, satisfacción, horas extra, distancia al trabajo, etc.).
- Cálculo en tiempo real de la probabilidad de renuncia y clasificación por nivel de riesgo (Bajo, Moderado, Crítico).
- Recomendaciones prescriptivas automáticas para el equipo de Recursos Humanos.

### 💾 5. Explorador y Descarga de Datos
- Tabla completa con búsqueda y ordenamiento de los 1,470 registros.
- Resumen estadístico descriptivo y visualizador de matriz de correlación.
- Exportación del conjunto de datos filtrado.

---

## 📁 4. Estructura del Repositorio

```
HR_report/
├── .streamlit/
│   └── config.toml               # Configuración de tema visual y servidor
├── assets/
│   └── custom.css                # Estilos CSS premium (Glassmorphism, KPI cards)
├── src/
│   ├── __init__.py
│   ├── data_processing.py        # Pipeline de preprocesamiento, escalado y One-Hot Encoding
│   ├── ml_engine.py              # Modelado ML, K-Fold CV, PCA, t-SNE y predictor individual
│   ├── visualizations.py         # Gráficos interactivos Plotly optimizados
│   └── ui_components.py          # Componentes visuales reutilizables y tarjetas KPI
├── reference/
│   └── Datapane RH Report.ipynb  # Notebook original de referencia histórica
├── app.py                        # Archivo principal de la aplicación Streamlit
├── Human_Resources.csv           # Dataset IBM HR Analytics (1,470 filas × 35 columnas)
├── requirements.txt              # Dependencias fijadas para despliegue
└── README.md                     # Documentación y presentación del proyecto
```

---

## 🛠️ 5. Instalación y Ejecución Local

### Prerrequisitos
- Python 3.9 o superior instalado.

### Pasos de Instalación:
1. **Clonar el repositorio o situarse en el directorio del proyecto:**
   ```bash
   cd HR_report
   ```

2. **Crear y activar un entorno virtual (opcional pero recomendado):**
   ```bash
   # En Windows
   python -m venv venv
   .\venv\Scripts\activate

   # En macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Lanzar la aplicación:**
   ```bash
   streamlit run app.py
   ```
   La aplicación se abrirá automáticamente en tu navegador en `http://localhost:8501`.

---

## 🌐 6. Guía de Despliegue en la Web (Streamlit Community Cloud)

Este proyecto está 100% configurado para ser publicado en la nube de forma gratuita en menos de 2 minutos:

1. Sube este repositorio a tu cuenta de **GitHub**.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io/) e inicia sesión con GitHub.
3. Haz clic en **"New app"**.
4. Selecciona tu repositorio, rama `main` y archivo principal `app.py`.
5. Haz clic en **"Deploy"**. Streamlit instalará las dependencias de `requirements.txt` y tu aplicación estará disponible públicamente con URL personalizada.

---

## 📜 7. Licencia y Créditos
- **Dataset:** IBM HR Analytics Employee Attrition & Performance ([Kaggle Dataset](https://www.kaggle.com/pavansubhasht/ibm-hr-analytics-attrition-dataset)).
- **Licencia:** Distribuido bajo la Licencia MIT. Libre para uso educativo y profesional.
