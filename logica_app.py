"""Lógica de la app de Streamlit (sin dependencias de interfaz, para poder probarla)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from preprocesamiento import limpiar, preparar

# Columnas crudas que necesita un cliente (el resto se deriva en preprocesamiento.py)
COLUMNAS_ENTRADA = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService',
                    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                    'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges']
SERVICIOS_INTERNET = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                      'StreamingTV', 'StreamingMovies']
COLUMNAS_SERVICIOS = ['PhoneService', 'MultipleLines', 'InternetService'] + SERVICIOS_INTERNET

ETIQUETAS = {
    'gender': 'Género', 'SeniorCitizen': 'Adulto mayor', 'Partner': 'Tiene pareja',
    'Dependents': 'Tiene dependientes', 'tenure': 'Antigüedad (meses)', 'PhoneService': 'Servicio telefónico',
    'MultipleLines': 'Varias líneas', 'InternetService': 'Tipo de internet',
    'OnlineSecurity': 'Seguridad en línea', 'OnlineBackup': 'Respaldo en línea',
    'DeviceProtection': 'Protección de dispositivo', 'TechSupport': 'Soporte técnico',
    'StreamingTV': 'Streaming TV', 'StreamingMovies': 'Streaming películas',
    'Contract': 'Tipo de contrato', 'PaperlessBilling': 'Factura electrónica',
    'PaymentMethod': 'Método de pago', 'MonthlyCharges': 'Cargo mensual (USD)'}

TRAD = {'Yes': 'Sí', 'No': 'No', 'Male': 'Masculino', 'Female': 'Femenino',
        'Month-to-month': 'Mensual', 'One year': '1 año', 'Two year': '2 años',
        'DSL': 'DSL', 'Fiber optic': 'Fibra óptica',
        'Electronic check': 'Cheque electrónico', 'Mailed check': 'Cheque por correo',
        'Bank transfer (automatic)': 'Transferencia automática',
        'Credit card (automatic)': 'Tarjeta automática'}


def traducir(campo, valor):
    """Texto en español para mostrar un valor de un campo."""
    if campo == 'InternetService' and valor == 'No':
        return 'Sin internet'
    if campo == 'SeniorCitizen':
        return 'Sí' if int(valor) == 1 else 'No'
    if campo == 'tenure':
        return f'{int(valor)}'
    if campo == 'MonthlyCharges':
        return f'{float(valor):.0f}'
    return TRAD.get(valor, str(valor))


# --------------------------------------------------------------------------- datos
def validar_cartera(df):
    """Lista de columnas obligatorias que faltan en un CSV de cartera."""
    return [c for c in COLUMNAS_ENTRADA if c != 'MonthlyCharges' and c not in df.columns] + \
           (['MonthlyCharges'] if 'MonthlyCharges' not in df.columns else [])


def normalizar_cartera(df):
    """Deja el CSV listo: tipos correctos y cadenas sin espacios."""
    df = df.copy()
    for c in df.select_dtypes(include=['object', 'string']).columns:
        df[c] = df[c].astype(str).str.strip()
    df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce')
    df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')
    df['SeniorCitizen'] = pd.to_numeric(df['SeniorCitizen'], errors='coerce')
    return df


def probabilidades(modelos, df_crudo):
    """Probabilidad de churn de cada modelo para un DataFrame de clientes (formato crudo)."""
    X, _ = preparar(df_crudo)
    return pd.DataFrame({n: m.predict_proba(X)[:, 1] for n, m in modelos.items()}, index=df_crudo.index)


def proba_un_modelo(modelo, df_crudo):
    X, _ = preparar(df_crudo)
    return modelo.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- cargo mensual
class EstimadorCargo:
    """Cargo mensual esperado a partir de los servicios (R² ≈ 0,999 en los datos de Telco)."""

    def __init__(self, df_crudo):
        d = limpiar(df_crudo)
        self.columnas = pd.get_dummies(d[COLUMNAS_SERVICIOS]).columns
        self.modelo = Ridge(alpha=1e-3).fit(pd.get_dummies(d[COLUMNAS_SERVICIOS]).astype(float),
                                            d['MonthlyCharges'])

    def __call__(self, fila):
        x = pd.get_dummies(pd.DataFrame([fila])[COLUMNAS_SERVICIOS]).reindex(columns=self.columnas, fill_value=0)
        return float(np.clip(self.modelo.predict(x.astype(float))[0], 18.0, 125.0))


def coherente(fila):
    """Ajusta la fila para que sea consistente (sin internet → sin servicios; sin teléfono → sin líneas)."""
    fila = dict(fila)
    if fila['InternetService'] == 'No':
        for c in SERVICIOS_INTERNET:
            fila[c] = 'No'
    if fila['PhoneService'] == 'No':
        fila['MultipleLines'] = 'No'
    return fila


# --------------------------------------------------------------------------- explicación local
def explicacion_local(modelo, fila, fondo):
    """Efecto de cada variable en la probabilidad de ESTE cliente frente a un cliente promedio.

    Para cada variable se reemplaza su valor por los de una muestra de clientes reales (`fondo`)
    y se promedia la predicción. contribución = p(cliente) − p(variable sustituida).
    Positivo = esa característica sube el riesgo respecto al cliente típico.
    Es una aproximación model-agnóstica (misma lógica para los 3 modelos), no valores SHAP.
    """
    base = pd.DataFrame([fila])[COLUMNAS_ENTRADA]
    p_cliente = float(proba_un_modelo(modelo, base)[0])
    n = len(fondo)
    bloques = []
    for c in COLUMNAS_ENTRADA:
        b = pd.concat([base] * n, ignore_index=True)
        b[c] = fondo[c].values
        bloques.append(b)
    p = proba_un_modelo(modelo, pd.concat(bloques, ignore_index=True)).reshape(len(COLUMNAS_ENTRADA), n)
    contrib = pd.Series(p_cliente - p.mean(axis=1), index=COLUMNAS_ENTRADA)
    return p_cliente, contrib.reindex(contrib.abs().sort_values(ascending=False).index)


# --------------------------------------------------------------------------- escenarios
def escenarios_retencion(modelo, fila, estimador, auto_cargo):
    """Cambios que la empresa podría ofrecer y su efecto en el riesgo según el modelo."""
    base = coherente(fila)
    cambios = {
        'Pasar a contrato de 1 año': {'Contract': 'One year'},
        'Pasar a contrato de 2 años': {'Contract': 'Two year'},
        'Cambiar a pago con tarjeta automática': {'PaymentMethod': 'Credit card (automatic)'},
    }
    if base['InternetService'] != 'No':
        cambios['Agregar seguridad en línea + soporte técnico'] = {'OnlineSecurity': 'Yes', 'TechSupport': 'Yes'}
    filas = []
    for nombre, cambio in cambios.items():
        f = {**base, **cambio}
        if auto_cargo:
            f['MonthlyCharges'] = estimador(f)
        if f == base:
            continue
        filas.append((nombre, f))
    if not filas:
        return pd.DataFrame(columns=['Escenario', 'Probabilidad', 'Cambio (p.p.)', 'Cargo mensual'])
    p0 = float(proba_un_modelo(modelo, pd.DataFrame([base])[COLUMNAS_ENTRADA])[0])
    ps = proba_un_modelo(modelo, pd.DataFrame([f for _, f in filas])[COLUMNAS_ENTRADA])
    return pd.DataFrame({'Escenario': [n for n, _ in filas],
                         'Probabilidad': ps,
                         'Cambio (p.p.)': (ps - p0) * 100,
                         'Cargo mensual': [f['MonthlyCharges'] for _, f in filas]})


# --------------------------------------------------------------------------- negocio
def nivel_riesgo(p, umbral):
    if p >= umbral:
        return 'ALTO'
    if p >= 0.5 * umbral:
        return 'MEDIO'
    return 'BAJO'


def beneficio_esperado(p, cargo_mensual, tasa_exito, meses, costo):
    """Beneficio esperado de contactar a un cliente con probabilidad de churn p."""
    return p * tasa_exito * cargo_mensual * meses - costo
