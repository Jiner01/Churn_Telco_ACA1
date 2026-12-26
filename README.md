# 📡 Predicción de churn en telecomunicaciones · App Streamlit

Proyecto Integrador **ACA N°1 · Aprendizaje Automático & Redes Neuronales** (CUN · Especialización en Inteligencia Artificial).

La app compara tres modelos entrenados con el dataset *Telco Customer Churn (IBM)*:
**Regresión Logística**, **Random Forest** y una red neuronal **MLP**. Las probabilidades de la Regresión
Logística y del Random Forest están **calibradas** (sigmoide), de modo que un "30 %" significa ≈ 30 % real.

## Qué incluye

| Pestaña | Función |
|---|---|
| 🧑 Simulador de cliente | Formulario → probabilidad de los 3 modelos, riesgo, recomendación económica, factores que más pesan y escenarios de retención |
| 📋 Cartera de clientes | Carga de un CSV (o muestra de ejemplo) → predicciones, acuerdo entre modelos, beneficio esperado y descarga de resultados |
| 📊 Comparativa de modelos | Métricas, curvas ROC / PR / calibración y matrices de confusión en el conjunto de prueba, con umbral ajustable |
| ℹ️ Acerca del proyecto | Método, hiperparámetros y limitaciones |

## Estructura

```
app.py                 interfaz de Streamlit
logica_app.py          predicción, explicación por cliente, escenarios y negocio
entrenamiento.py       hiperparámetros finales, calibración, umbrales y guardado de modelos
preprocesamiento.py    limpieza, variables derivadas y preprocesador (idéntico al del notebook)
test_app.py            prueba automática de la interfaz
datos/                 CSV original de Telco + muestra de 200 clientes del conjunto de prueba
artefactos/            modelos_app.joblib y config_modelos.json
requirements.txt
```

## Ejecutar en local

```bash
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Reentrenar los modelos (opcional)

```bash
python entrenamiento.py     # ≈ 40 s; regenera artefactos/modelos_app.joblib y config_modelos.json
```

Si la versión de scikit-learn instalada **no coincide** con la que guardó los modelos, la app los reconstruye
automáticamente al abrirse (mismos hiperparámetros y umbrales), por lo que no se rompe al cambiar de entorno.

## Publicar en Streamlit Community Cloud

1. Sube esta carpeta a un repositorio **público** de GitHub (incluye `datos/` y `artefactos/`).
2. Entra a <https://share.streamlit.io>, inicia sesión con GitHub y elige **New app**.
3. Selecciona el repositorio, la rama y el archivo principal `app.py`, y pulsa **Deploy**.
4. Copia la URL pública resultante para el póster y el video.

## Formato del CSV de cartera

Columnas obligatorias: `gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
Contract, PaperlessBilling, PaymentMethod, MonthlyCharges`. Opcionales: `customerID` y `Churn` (si viene `Churn`
se muestran las métricas reales). Puedes usar `datos/muestra_cartera.csv` como plantilla.

## Prueba automática

```bash
python test_app.py
```

## Datos y créditos

*Telco Customer Churn* — IBM Sample Data Sets (2018), disponible en Kaggle.
Las explicaciones y escenarios muestran **asociaciones aprendidas por los modelos, no causalidad**.
Los supuestos económicos de la campaña son ilustrativos.
