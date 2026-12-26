"""Preprocesamiento Telco Churn (ACA 1). Reutilizado en el notebook y en la app Streamlit."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Variables finales del modelo
COL_NUM = ['tenure', 'MonthlyCharges']                                   # se escalan
COL_BIN = ['SeniorCitizen', 'fibra_mensual', 'mensual_echeck',
           'sin_proteccion', 'nuevo_12m']                                # ya son 0/1
COL_CAT = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
           'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
           'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
           'PaperlessBilling', 'PaymentMethod']                          # one-hot
FEATURES = COL_NUM + COL_BIN + COL_CAT


def limpiar(df):
    """Limpieza: TotalCharges a numérico (vacíos = clientes nuevos -> 0),
    unifica 'No internet service' / 'No phone service' con 'No' y codifica Churn."""
    df = df.copy()
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    df = df.replace({'No internet service': 'No', 'No phone service': 'No'})
    if 'Churn' in df.columns:
        df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    return df


def crear_features(df):
    """Variables derivadas a partir de los hallazgos del EDA (segmentos de alto riesgo)."""
    df = df.copy()
    df['fibra_mensual'] = ((df['InternetService'] == 'Fiber optic') &
                           (df['Contract'] == 'Month-to-month')).astype(int)
    df['mensual_echeck'] = ((df['Contract'] == 'Month-to-month') &
                            (df['PaymentMethod'] == 'Electronic check')).astype(int)
    df['sin_proteccion'] = ((df['InternetService'] != 'No') &
                            (df['OnlineSecurity'] == 'No') &
                            (df['TechSupport'] == 'No')).astype(int)
    df['nuevo_12m'] = (df['tenure'] <= 12).astype(int)
    return df


def preparar(df):
    """Datos crudos -> (X, y). 'y' es None si el DataFrame no trae Churn (caso app)."""
    d = crear_features(limpiar(df))
    y = d['Churn'] if 'Churn' in d.columns else None
    return d[FEATURES], y


def construir_preprocesador():
    """Escala numéricas, deja binarias y codifica categóricas (one-hot, drop si binaria)."""
    return ColumnTransformer(
        [('num', StandardScaler(), COL_NUM),
         ('bin', 'passthrough', COL_BIN),
         ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore',
                               sparse_output=False), COL_CAT)],
        verbose_feature_names_out=False)
