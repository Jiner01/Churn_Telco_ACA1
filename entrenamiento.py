"""Entrenamiento y persistencia de los 3 modelos del proyecto (ACA 1 · Churn Telco).

Uso desde la terminal (regenera los modelos y la configuración de la app):
    python entrenamiento.py

Los hiperparámetros son los seleccionados por validación cruzada en el notebook (Parte 3).
La Regresión Logística y el Random Forest se envuelven en una calibración sigmoide
(Parte 5 del notebook), porque `class_weight='balanced'` infla las probabilidades.
"""
import json
import os
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from preprocesamiento import construir_preprocesador, limpiar, preparar

BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_CSV = os.path.join(BASE, 'datos', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
RUTA_MODELOS = os.path.join(BASE, 'artefactos', 'modelos_app.joblib')
RUTA_CONFIG = os.path.join(BASE, 'artefactos', 'config_modelos.json')
NOMBRES = ['Regresión Logística', 'Random Forest', 'MLP']
SEED = 42

HIPERPARAMETROS = {
    'Regresión Logística': {'C': 0.1, 'penalty': 'l1', 'solver': 'liblinear',
                            'class_weight': 'balanced', 'max_iter': 2000},
    'Random Forest': {'n_estimators': 300, 'min_samples_leaf': 10, 'max_features': 'sqrt',
                      'max_depth': None, 'class_weight': 'balanced', 'random_state': SEED},
    'MLP': {'hidden_layer_sizes': (64,), 'activation': 'relu', 'alpha': 0.0003949364447222334,
            'batch_size': 128, 'learning_rate_init': 0.001, 'solver': 'adam',
            'early_stopping': True, 'validation_fraction': 0.15, 'n_iter_no_change': 15,
            'max_iter': 500, 'random_state': SEED},
}


def cargar_datos(ruta=RUTA_CSV):
    """Lee el CSV crudo y devuelve (raw, X_train, X_test, y_train, y_test) con el mismo split del notebook."""
    raw = pd.read_csv(ruta)
    X, y = preparar(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    return raw, X_train, X_test, y_train, y_test


def _regresion_logistica():
    """LogisticRegression L1 compatible con distintas versiones de scikit-learn
    (el parámetro `penalty` quedó obsoleto en 1.8 a favor de `l1_ratio`)."""
    h = dict(HIPERPARAMETROS['Regresión Logística'])
    penalizacion = h.pop('penalty')
    version = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
    if version >= (1, 8):
        h['l1_ratio'] = 1.0 if penalizacion == 'l1' else 0.0
    else:
        h['penalty'] = penalizacion
    return LogisticRegression(**h)


def construir_modelos():
    """Modelos sin entrenar. LR y RF van calibrados (sigmoide, 5 folds); el MLP ya sale calibrado."""
    def pipe(clf):
        return Pipeline([('pre', construir_preprocesador()), ('clf', clf)])
    h = HIPERPARAMETROS
    return {
        'Regresión Logística': CalibratedClassifierCV(
            pipe(_regresion_logistica()), method='sigmoid', cv=5),
        'Random Forest': CalibratedClassifierCV(
            pipe(RandomForestClassifier(n_jobs=-1, **h['Random Forest'])), method='sigmoid', cv=5),
        'MLP': pipe(MLPClassifier(**h['MLP'])),
    }


def entrenar(X_train, y_train):
    """Ajusta los 3 modelos con el conjunto de entrenamiento."""
    modelos = construir_modelos()
    for m in modelos.values():
        m.fit(X_train, y_train)
    return modelos


def umbral_optimo_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[np.argmax(f1)])


def calcular_umbrales(X_train, y_train):
    """Umbral que maximiza el F1 con predicciones out-of-fold (solo train)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return {n: umbral_optimo_f1(y_train, cross_val_predict(clone(m), X_train, y_train, cv=cv,
                                                           method='predict_proba')[:, 1])
            for n, m in construir_modelos().items()}


def metricas(modelos, umbrales, X_test, y_test):
    out = {}
    for n, m in modelos.items():
        p = m.predict_proba(X_test)[:, 1]
        yp = (p >= umbrales[n]).astype(int)
        out[n] = {'roc_auc': roc_auc_score(y_test, p), 'pr_auc': average_precision_score(y_test, p),
                  'brier': brier_score_loss(y_test, p), 'prob_media': float(p.mean()),
                  'accuracy': accuracy_score(y_test, yp), 'precision': precision_score(y_test, yp),
                  'recall': recall_score(y_test, yp), 'f1': f1_score(y_test, yp)}
    return {n: {k: float(v) for k, v in d.items()} for n, d in out.items()}


def entrenar_y_guardar():
    t0 = time.time()
    raw, X_train, X_test, y_train, y_test = cargar_datos()
    print(f'Datos: train {X_train.shape} | test {X_test.shape}')
    modelos = entrenar(X_train, y_train)
    print(f'Modelos entrenados ({time.time() - t0:.0f} s). Calculando umbrales (CV)...')
    umbrales = calcular_umbrales(X_train, y_train)
    cfg = {'umbrales': umbrales,
           'metricas_test': metricas(modelos, umbrales, X_test, y_test),
           'prevalencia_test': float(y_test.mean()),
           'hiperparametros': {n: {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}
                               for n, d in HIPERPARAMETROS.items()},
           'versiones': {'sklearn': sklearn.__version__, 'python': platform.python_version()},
           'entrenado': datetime.now().strftime('%Y-%m-%d %H:%M')}
    os.makedirs(os.path.dirname(RUTA_MODELOS), exist_ok=True)
    joblib.dump(modelos, RUTA_MODELOS, compress=3)
    with open(RUTA_CONFIG, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(json.dumps({'umbrales': umbrales}, indent=2))
    print(pd.DataFrame(cfg['metricas_test']).T.round(3))
    print(f'Listo en {time.time() - t0:.0f} s -> {RUTA_MODELOS}')
    return modelos, cfg


def cargar_modelos():
    """Carga los modelos guardados; si faltan o son de otra versión de scikit-learn, los reentrena
    (con los umbrales ya guardados en la configuración). Devuelve (modelos, config, reentrenado)."""
    with open(RUTA_CONFIG, encoding='utf-8') as f:
        cfg = json.load(f)
    try:
        if cfg['versiones']['sklearn'] != sklearn.__version__:
            raise RuntimeError('versión distinta de scikit-learn')
        return joblib.load(RUTA_MODELOS), cfg, False
    except Exception:
        _, X_train, _, y_train, _ = cargar_datos()
        return entrenar(X_train, y_train), cfg, True


if __name__ == '__main__':
    entrenar_y_guardar()
