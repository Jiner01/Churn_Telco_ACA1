"""App interactiva · Predicción de churn en telecomunicaciones (ACA N°1 · CUN).
Ejecutar:  streamlit run app.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from entrenamiento import NOMBRES, cargar_datos, cargar_modelos
from logica_app import (COLUMNAS_ENTRADA, ETIQUETAS, SERVICIOS_INTERNET, EstimadorCargo,
                        beneficio_esperado, coherente, escenarios_retencion, explicacion_local,
                        nivel_riesgo, normalizar_cartera, probabilidades, traducir, validar_cartera)
from preprocesamiento import limpiar

BASE = os.path.dirname(os.path.abspath(__file__))
COLOR = {'Regresión Logística': '#2471a3', 'Random Forest': '#1e8449', 'MLP': '#c0392b'}
ICONO_RIESGO = {'ALTO': ':red[**ALTO**]', 'MEDIO': ':orange[**MEDIO**]', 'BAJO': ':green[**BAJO**]'}

st.set_page_config(page_title='Predicción de churn · Telco', page_icon='📡', layout='wide')


# =========================================================================== recursos
@st.cache_resource(show_spinner='Cargando modelos y datos…')
def recursos():
    modelos, cfg, reentrenado = cargar_modelos()
    raw, X_train, X_test, y_train, y_test = cargar_datos()
    fondo = limpiar(raw.loc[X_train.index])[COLUMNAS_ENTRADA].sample(40, random_state=0)
    p_test = {n: m.predict_proba(X_test)[:, 1] for n, m in modelos.items()}
    return dict(modelos=modelos, cfg=cfg, reentrenado=reentrenado, fondo=fondo,
                estimador=EstimadorCargo(raw), y_test=y_test.values, p_test=p_test)


R = recursos()
MODELOS, CFG = R['modelos'], R['cfg']


@st.cache_data(show_spinner=False)
def explicar(nombre, fila_tuple, _modelo, _fondo):
    return explicacion_local(_modelo, dict(fila_tuple), _fondo)


# =========================================================================== perfiles del formulario
BASE_CLIENTE = {'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'Yes', 'Dependents': 'No', 'tenure': 24,
                'PhoneService': 'Yes', 'MultipleLines': 'No', 'InternetService': 'DSL',
                'OnlineSecurity': 'No', 'OnlineBackup': 'No', 'DeviceProtection': 'No', 'TechSupport': 'No',
                'StreamingTV': 'No', 'StreamingMovies': 'No', 'Contract': 'One year',
                'PaperlessBilling': 'No', 'PaymentMethod': 'Bank transfer (automatic)'}
PERFIL_ALTO = {**BASE_CLIENTE, 'tenure': 3, 'Partner': 'No', 'InternetService': 'Fiber optic',
               'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes', 'PaymentMethod': 'Electronic check'}
PERFIL_BAJO = {**BASE_CLIENTE, 'tenure': 60, 'Dependents': 'Yes', 'OnlineSecurity': 'Yes', 'TechSupport': 'Yes',
               'OnlineBackup': 'Yes', 'Contract': 'Two year'}


def aplicar(perfil):
    for k, v in perfil.items():
        st.session_state[f'in_{k}'] = v


for k, v in BASE_CLIENTE.items():
    st.session_state.setdefault(f'in_{k}', v)

# =========================================================================== barra lateral
with st.sidebar:
    st.header('⚙️ Configuración')
    ref = st.selectbox('Modelo de referencia', NOMBRES, index=0,
                       help='Se usa para la explicación, los escenarios y la recomendación económica. '
                            'Los 3 modelos se muestran siempre. Recomendado: Regresión Logística '
                            '(rinde igual que los demás y es la más explicable).')
    usar_opt = st.toggle('Usar el umbral óptimo de cada modelo', value=True,
                         help='El umbral óptimo maximiza el F1 con validación cruzada en el conjunto de entrenamiento.')
    if usar_opt:
        umbrales = dict(CFG['umbrales'])
    else:
        u = st.slider('Umbral de decisión (común)', 0.05, 0.95, 0.35, 0.01,
                      help='Un cliente se marca como "riesgo de abandono" si su probabilidad ≥ umbral. '
                           'Bajarlo detecta más clientes que se van, pero genera más falsas alarmas.')
        umbrales = {n: u for n in NOMBRES}
    st.caption('Umbrales activos: ' + ' · '.join(f'{n.split()[0]} {umbrales[n]:.2f}' for n in NOMBRES))

    st.subheader('💰 Supuestos de la campaña')
    tasa_exito = st.slider('Éxito de la retención', 5, 80, 30, 5, format='%d%%',
                           help='Probabilidad de retener a un cliente que sí se iba a ir.') / 100
    meses = st.slider('Meses de ingresos que se salvan', 1, 24, 12)
    costo = st.slider('Costo por contacto (USD)', 0, 200, 30, 5,
                      help='En el análisis del notebook, a partir de ≈ $25–28 por contacto conviene '
                           'segmentar con el modelo en lugar de contactar a todos.')
    st.caption('Supuestos ilustrativos: reemplázalos por los de la empresa.')
    st.divider()
    st.caption('Proyecto ACA N°1 · Aprendizaje Automático · CUN')
    if R['reentrenado']:
        st.caption('ℹ️ Los modelos se reentrenaron al iniciar (versión distinta de scikit-learn).')

st.title('📡 Predicción de abandono de clientes (churn)')
st.markdown('Compara **Regresión Logística**, **Random Forest** y una **red neuronal (MLP)** entrenados con el dataset '
            '*Telco Customer Churn (IBM)*. Las probabilidades están **calibradas**: un 30 % significa que, '
            'aproximadamente, 3 de cada 10 clientes así se van.')

tab1, tab2, tab3, tab4 = st.tabs(['🧑 Simulador de cliente', '📋 Cartera de clientes',
                                  '📊 Comparativa de modelos', 'ℹ️ Acerca del proyecto'])

# =========================================================================== TAB 1 · simulador
with tab1:
    b1, b2, b3, _ = st.columns([1.2, 1.2, 1, 3])
    b1.button('✅ Perfil de bajo riesgo', on_click=aplicar, args=(PERFIL_BAJO,))
    b2.button('⚠️ Perfil de alto riesgo', on_click=aplicar, args=(PERFIL_ALTO,))
    b3.button('↺ Restablecer', on_click=aplicar, args=(BASE_CLIENTE,))

    def sel(campo, opciones, columna):
        return columna.selectbox(ETIQUETAS[campo], opciones, key=f'in_{campo}',
                                 format_func=lambda v, c=campo: traducir(c, v))

    c1, c2, c3 = st.columns(3)
    fila = {}
    with c1:
        st.subheader('Perfil')
        fila['gender'] = sel('gender', ['Female', 'Male'], c1)
        fila['SeniorCitizen'] = sel('SeniorCitizen', [0, 1], c1)
        fila['Partner'] = sel('Partner', ['Yes', 'No'], c1)
        fila['Dependents'] = sel('Dependents', ['Yes', 'No'], c1)
        fila['tenure'] = c1.slider(ETIQUETAS['tenure'], 0, 72, key='in_tenure')
    with c2:
        st.subheader('Servicios')
        fila['PhoneService'] = sel('PhoneService', ['Yes', 'No'], c2)
        fila['MultipleLines'] = c2.selectbox(ETIQUETAS['MultipleLines'], ['No', 'Yes'], key='in_MultipleLines',
                                             format_func=lambda v: traducir('MultipleLines', v),
                                             disabled=st.session_state['in_PhoneService'] == 'No')
        fila['InternetService'] = sel('InternetService', ['DSL', 'Fiber optic', 'No'], c2)
        sin_net = st.session_state['in_InternetService'] == 'No'
        for s in SERVICIOS_INTERNET:
            fila[s] = c2.selectbox(ETIQUETAS[s], ['No', 'Yes'], key=f'in_{s}',
                                   format_func=lambda v, c=s: traducir(c, v), disabled=sin_net)
    with c3:
        st.subheader('Contrato y facturación')
        fila['Contract'] = sel('Contract', ['Month-to-month', 'One year', 'Two year'], c3)
        fila['PaperlessBilling'] = sel('PaperlessBilling', ['Yes', 'No'], c3)
        fila['PaymentMethod'] = sel('PaymentMethod', ['Electronic check', 'Mailed check',
                                                      'Bank transfer (automatic)', 'Credit card (automatic)'], c3)
        auto_cargo = c3.checkbox('Calcular el cargo mensual según los servicios', value=True,
                                 help='En los datos, el cargo mensual queda explicado por los servicios contratados '
                                      '(R² ≈ 0,999). Desactívalo para escribirlo manualmente.')
        fila['MonthlyCharges'] = 0.0
        fila = coherente(fila)
        if auto_cargo:
            fila['MonthlyCharges'] = R['estimador'](fila)
            c3.metric('Cargo mensual estimado', f"${fila['MonthlyCharges']:.2f}")
        else:
            fila['MonthlyCharges'] = c3.number_input(ETIQUETAS['MonthlyCharges'], 18.0, 125.0, 70.0, 0.5)

    st.divider()
    df_cli = pd.DataFrame([fila])[COLUMNAS_ENTRADA]
    probs = probabilidades(MODELOS, df_cli).iloc[0]

    st.subheader('Probabilidad de abandono según cada modelo')
    cols = st.columns(3)
    for col, n in zip(cols, NOMBRES):
        p, u = float(probs[n]), umbrales[n]
        nivel = nivel_riesgo(p, u)
        with col:
            marca = '⭐ ' if n == ref else ''
            st.metric(f'{marca}{n}', f'{p:.0%}')
            st.progress(min(max(p, 0.0), 1.0))
            st.markdown(f'Riesgo {ICONO_RIESGO[nivel]} · umbral {u:.0%}')
            st.caption('Predicción: **se va**' if p >= u else 'Predicción: **se queda**')

    alertan = [n for n in NOMBRES if probs[n] >= umbrales[n]]
    if len(alertan) == 3:
        st.error('Los **3 modelos** alertan de posible abandono.')
    elif len(alertan) == 0:
        st.success('**Ningún modelo** alerta de abandono para este cliente.')
    else:
        st.warning(f'**{len(alertan)} de 3** modelos alertan ({", ".join(alertan)}). Los modelos discrepan: '
                   'cliente en zona intermedia.')

    p_ref = float(probs[ref])
    ben = beneficio_esperado(p_ref, fila['MonthlyCharges'], tasa_exito, meses, costo)
    st.subheader(f'💡 Recomendación económica · {ref}')
    k1, k2, k3 = st.columns(3)
    k1.metric('Ingresos en riesgo', f"${fila['MonthlyCharges'] * meses:,.0f}", help=f'{meses} meses de cargo mensual')
    k2.metric('Beneficio esperado de contactarlo', f'{ben:+,.0f} USD')
    if ben > 0:
        k3.success('**Conviene contactarlo** con una oferta de retención.')
    else:
        k3.info('**No compensa** el costo del contacto con estos supuestos.')
    st.caption('Beneficio esperado = probabilidad × éxito de retención × ingresos en riesgo − costo del contacto.')

    e1, e2 = st.columns(2)
    with e1:
        st.subheader('🔍 ¿Qué pesa en esta predicción?')
        p_c, contrib = explicar(ref, tuple(sorted(fila.items())), MODELOS[ref], R['fondo'])
        top = contrib.head(8)[::-1]
        etiquetas = [f'{ETIQUETAS[c]}: {traducir(c, fila[c])}' for c in top.index]
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        ax.barh(etiquetas, top.values * 100, color=np.where(top.values > 0, '#c0392b', '#2471a3'))
        ax.axvline(0, color='k', lw=.8)
        ax.set_xlabel('Efecto en la probabilidad (puntos porcentuales)')
        ax.set_title('Rojo: sube el riesgo · Azul: lo baja', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Compara a este cliente con un cliente promedio: se reemplaza cada característica por valores de '
                   'clientes reales y se mide cuánto cambia la predicción. Es una aproximación, no valores SHAP.')
    with e2:
        st.subheader('🎯 Escenarios de retención')
        esc = escenarios_retencion(MODELOS[ref], fila, R['estimador'], auto_cargo)
        if esc.empty:
            st.info('Este cliente ya tiene las condiciones de los escenarios evaluados.')
        else:
            esc = esc.assign(Probabilidad=esc['Probabilidad'] * 100)
            st.dataframe(esc.set_index('Escenario'), column_config={
                'Probabilidad': st.column_config.NumberColumn('Nuevo riesgo', format='%.0f%%'),
                'Cambio (p.p.)': st.column_config.NumberColumn('Cambio', format='%+.1f p.p.'),
                'Cargo mensual': st.column_config.NumberColumn('Cargo mensual', format='$%.2f')})
        st.caption('Son asociaciones aprendidas por el modelo, **no efectos causales**: antes de actuar, '
                   'valídalas con una prueba A/B.')

# =========================================================================== TAB 2 · cartera
with tab2:
    st.subheader('Evalúa una cartera completa de clientes')
    origen = st.radio('Datos', ['Muestra de ejemplo (200 clientes del conjunto de prueba)', 'Subir mi propio CSV'],
                      horizontal=True)
    df_c = None
    if origen.startswith('Muestra'):
        df_c = pd.read_csv(os.path.join(BASE, 'datos', 'muestra_cartera.csv'))
    else:
        st.caption('El CSV debe tener las columnas del dataset de Telco: ' + ', '.join(COLUMNAS_ENTRADA) +
                   '. Pueden venir `customerID` y `Churn` (si trae `Churn` se calculan las métricas reales).')
        archivo = st.file_uploader('Archivo CSV', type='csv')
        if archivo is not None:
            try:
                df_c = pd.read_csv(archivo)
            except Exception as e:  # noqa: BLE001
                st.error(f'No se pudo leer el archivo: {e}')

    if df_c is not None:
        df_c = normalizar_cartera(df_c)
        faltan = validar_cartera(df_c)
        if faltan:
            st.error('Faltan columnas obligatorias: ' + ', '.join(faltan))
        else:
            incompletos = df_c[COLUMNAS_ENTRADA].isna().any(axis=1)
            if incompletos.any():
                st.warning(f'Se omitieron {int(incompletos.sum())} filas con datos vacíos en columnas obligatorias.')
                df_c = df_c[~incompletos].copy()
            df_c = df_c.reset_index(drop=True)
            P = probabilidades(MODELOS, df_c)
            alertas = pd.DataFrame({n: P[n] >= umbrales[n] for n in NOMBRES})
            marcados = alertas[ref]
            val = df_c['MonthlyCharges'] * meses
            ben_i = P[ref] * tasa_exito * val - costo

            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Clientes analizados', f'{len(df_c):,}')
            m2.metric(f'Alertas ({ref})', f'{int(marcados.sum()):,}', f'{marcados.mean():.0%} de la cartera', delta_color='off')
            m3.metric('Bajas esperadas', f'{P[ref].sum():.0f}', f'{P[ref].mean():.0%} de la cartera', delta_color='off')
            m4.metric('Beneficio esperado (solo alertados)', f'${ben_i[marcados].sum():,.0f}',
                      f'vs ${ben_i.sum():,.0f} contactando a todos', delta_color='off')

            if 'Churn' in df_c.columns and df_c['Churn'].isin(['Yes', 'No']).all():
                y_real = (df_c['Churn'] == 'Yes').astype(int)
                tp = int((marcados & (y_real == 1)).sum())
                st.info(f"La cartera trae la columna `Churn`: de {int(y_real.sum())} clientes que se fueron, "
                        f"{ref} alertó a **{tp}** ({tp / max(int(y_real.sum()), 1):.0%}); "
                        f"de {int(marcados.sum())} alertas, **{tp}** eran bajas reales "
                        f"({tp / max(int(marcados.sum()), 1):.0%}).")

            g1, g2 = st.columns([1, 1.4])
            with g1:
                fig, ax = plt.subplots(figsize=(5, 3.4))
                ax.hist(P[ref], bins=25, color=COLOR[ref], alpha=.8)
                ax.axvline(umbrales[ref], color='k', ls='--', label=f'umbral {umbrales[ref]:.2f}')
                ax.set_xlabel('Probabilidad de churn'); ax.set_ylabel('clientes')
                ax.set_title(f'Distribución del riesgo · {ref}', fontsize=10); ax.legend()
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
            with g2:
                acuerdo = alertas.sum(axis=1).value_counts().reindex([3, 2, 1, 0], fill_value=0)
                st.markdown('**Acuerdo entre modelos** (nº de modelos que alertan por cliente)')
                st.dataframe(pd.DataFrame({'Modelos que alertan': ['los 3', '2 de 3', '1 de 3', 'ninguno'],
                                           'Clientes': acuerdo.values,
                                           '% de la cartera': (acuerdo.values / len(df_c) * 100).round(1)}
                                          ).set_index('Modelos que alertan'))

            res = pd.DataFrame({'customerID': df_c.get('customerID', pd.Series(range(1, len(df_c) + 1)))})
            for n in NOMBRES:
                res[f'P(churn) {n}'] = (P[n] * 100).round(1)
            res['Modelos que alertan'] = alertas.sum(axis=1)
            res['Riesgo (' + ref + ')'] = [nivel_riesgo(p, umbrales[ref]) for p in P[ref]]
            res['Antigüedad'] = df_c['tenure'].astype(int)
            res['Contrato'] = df_c['Contract']
            res['Cargo mensual'] = df_c['MonthlyCharges']
            res['Beneficio esperado (USD)'] = ben_i.round(0)
            if 'Churn' in df_c.columns:
                res['Churn real'] = df_c['Churn']
            res = res.sort_values(f'P(churn) {ref}', ascending=False).reset_index(drop=True)

            st.markdown(f'**Clientes ordenados por riesgo ({ref})**')
            st.dataframe(res.head(100), column_config={
                f'P(churn) {n}': st.column_config.ProgressColumn(f'P(churn) {n.split()[0]}', min_value=0,
                                                                 max_value=100, format='%.0f%%') for n in NOMBRES})
            st.download_button('⬇️ Descargar resultados completos (CSV)', res.to_csv(index=False).encode('utf-8'),
                               file_name='predicciones_churn.csv', mime='text/csv')

# =========================================================================== TAB 3 · comparativa
with tab3:
    st.subheader('Rendimiento en el conjunto de prueba')
    st.caption(f'{len(R["y_test"]):,} clientes que ningún modelo vio al entrenar ni al ajustar hiperparámetros '
               f'(churn real: {R["y_test"].mean():.1%}). Los umbrales siguen la configuración de la barra lateral.')
    yt, PT = R['y_test'], R['p_test']
    filas = {}
    for n in NOMBRES:
        yp = (PT[n] >= umbrales[n]).astype(int)
        filas[n] = {'ROC-AUC': roc_auc_score(yt, PT[n]), 'PR-AUC': average_precision_score(yt, PT[n]),
                    'Brier (↓)': brier_score_loss(yt, PT[n]), 'Umbral': umbrales[n],
                    'Precision': precision_score(yt, yp, zero_division=0), 'Recall': recall_score(yt, yp),
                    'F1': f1_score(yt, yp), 'Accuracy': accuracy_score(yt, yp)}
    tabla = pd.DataFrame(filas).T
    st.dataframe(tabla.style.format('{:.3f}').highlight_max(axis=0, color='#d5f5e3', subset=[
        'ROC-AUC', 'PR-AUC', 'Precision', 'Recall', 'F1', 'Accuracy']).highlight_min(
        axis=0, color='#d5f5e3', subset=['Brier (↓)']))
    st.info('**Lectura:** los tres modelos discriminan prácticamente igual (diferencias de ROC-AUC menores que la '
            'incertidumbre estadística del test, ± 0,02). Mover el umbral cambia el equilibrio entre detectar más '
            'bajas (recall) y reducir falsas alarmas (precision), pero no la calidad del modelo.')

    f1c, f2c, f3c = st.columns(3)
    with f1c:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        for n in NOMBRES:
            fpr, tpr, _ = roc_curve(yt, PT[n])
            ax.plot(fpr, tpr, color=COLOR[n], lw=2, label=f'{n.split()[0]} ({tabla.loc[n, "ROC-AUC"]:.3f})')
            yp = PT[n] >= umbrales[n]
            ax.scatter((yp & (yt == 0)).sum() / (yt == 0).sum(), (yp & (yt == 1)).sum() / (yt == 1).sum(),
                       color=COLOR[n], s=60, zorder=3, edgecolor='k')
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        ax.set(xlabel='Falsos positivos', ylabel='Recall', title='ROC (punto = umbral actual)'); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    with f2c:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        for n in NOMBRES:
            pr, rc, _ = precision_recall_curve(yt, PT[n])
            ax.plot(rc, pr, color=COLOR[n], lw=2, label=f'{n.split()[0]} ({tabla.loc[n, "PR-AUC"]:.3f})')
            yp = PT[n] >= umbrales[n]
            ax.scatter(recall_score(yt, yp), precision_score(yt, yp, zero_division=0), color=COLOR[n], s=60,
                       zorder=3, edgecolor='k')
        ax.axhline(yt.mean(), color='k', ls='--', lw=1)
        ax.set(xlabel='Recall', ylabel='Precision', title='Precision-Recall'); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    with f3c:
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.plot([0, 1], [0, 1], 'k--', lw=1)
        for n in NOMBRES:
            frac, medio = calibration_curve(yt, PT[n], n_bins=8, strategy='quantile')
            ax.plot(medio, frac, 'o-', color=COLOR[n], label=n.split()[0])
        ax.set(xlabel='Probabilidad predicha', ylabel='Proporción real', title='Calibración'); ax.legend(fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.subheader('Matrices de confusión')
    cm_cols = st.columns(3)
    for col, n in zip(cm_cols, NOMBRES):
        yp = (PT[n] >= umbrales[n]).astype(int)
        cm = confusion_matrix(yt, yp)
        fig, ax = plt.subplots(figsize=(4, 3.3))
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=15,
                        color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Se queda', 'Se va']); ax.set_yticks([0, 1])
        ax.set_yticklabels(['Se queda', 'Se va']); ax.set_xlabel('Predicción'); ax.set_ylabel('Real')
        ax.set_title(f'{n} · umbral {umbrales[n]:.2f}', fontsize=10); ax.grid(False)
        plt.tight_layout(); col.pyplot(fig); plt.close(fig)
        col.caption(f'Detecta {cm[1, 1]} de {cm[1].sum()} bajas · {cm[0, 1]} falsas alarmas')

# =========================================================================== TAB 4 · acerca de
with tab4:
    st.subheader('Acerca del proyecto')
    st.markdown("""
**Problema:** identificar qué clientes de una empresa de telecomunicaciones tienen mayor probabilidad de darse de baja
(*churn*), para activar acciones de retención antes de que se vayan.

**Datos:** *Telco Customer Churn* (IBM): 7.043 clientes, 21 variables (demografía, servicios, contrato y facturación).
26,5 % de los clientes se dio de baja.

**Método**
1. **EDA:** el churn se concentra en contratos mensuales, primer año de antigüedad, fibra óptica, pago con cheque
   electrónico y clientes sin seguridad en línea ni soporte técnico.
2. **Preprocesamiento:** limpieza de `TotalCharges`, unificación de categorías, 4 indicadores de segmentos de riesgo,
   one-hot y escalado ajustados solo con el conjunto de entrenamiento (80 % / 20 % estratificado).
3. **Modelado:** hiperparámetros por validación cruzada estratificada de 5 folds; desbalance tratado con pesos de clase
   y ajuste del umbral.
4. **Calibración:** la Regresión Logística y el Random Forest se calibran con un ajuste sigmoide para que sus
   probabilidades sean fiables (sin calibrar sobrestimaban el riesgo: ≈ 42 % de media frente a 26,5 % real).
5. **Evaluación** sobre el conjunto de prueba, con intervalos de confianza *bootstrap* (ver notebook).

**Conclusión principal:** los tres modelos rinden prácticamente igual (ROC-AUC ≈ 0,84). El límite lo marca la información
disponible, no el algoritmo: ≈ 23 % de las bajas no las detecta ningún modelo. Se recomienda la **Regresión Logística**
por simplicidad y explicabilidad.

**Limitaciones:** un único dataset de muestra, validación aleatoria (no temporal), test de 1.409 clientes
(intervalos de ± 0,02 en AUC) y supuestos económicos ilustrativos. Las explicaciones muestran asociaciones, no causalidad.
""")
    st.markdown('**Configuración de los modelos**')
    hp = pd.DataFrame({n: {k: str(v) for k, v in d.items()} for n, d in CFG['hiperparametros'].items()})
    st.dataframe(hp.fillna('—'))
    st.caption(f"Modelos entrenados el {CFG['entrenado']} con scikit-learn {CFG['versiones']['sklearn']}.")
