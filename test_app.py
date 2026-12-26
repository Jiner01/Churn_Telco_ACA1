import time, warnings; warnings.filterwarnings('ignore')
from streamlit.testing.v1 import AppTest

def estado(at, titulo):
    exc = [e.value for e in at.exception]
    print(f'[{titulo}] excepciones: {exc if exc else "ninguna"} | errores UI: {[e.value for e in at.error]}')
    return not exc

t=time.time()
at = AppTest.from_file('app.py', default_timeout=180).run()
print(f'carga inicial {time.time()-t:.1f}s'); ok = estado(at, 'inicio')
print('Pestañas:', [t.label for t in at.tabs])
print('Métricas:', [(m.label, m.value) for m in at.metric][:6])

# perfil de alto riesgo
btn = [b for b in at.button if 'alto riesgo' in b.label][0]; btn.click().run()
ok &= estado(at, 'perfil alto'); print('  ', [(m.label, m.value) for m in at.metric][:4])
# perfil de bajo riesgo
btn = [b for b in at.button if 'bajo riesgo' in b.label][0]; btn.click().run()
ok &= estado(at, 'perfil bajo'); print('  ', [(m.label, m.value) for m in at.metric][:4])

# cambiar a 'sin internet'
at.selectbox(key='in_InternetService').select('No').run(); ok &= estado(at, 'sin internet')
print('  ', [(m.label, m.value) for m in at.metric][:5])
# modelo de referencia MLP + umbral manual
at.sidebar.selectbox[0].select('MLP').run(); ok &= estado(at, 'ref=MLP')
at.sidebar.toggle[0].set_value(False).run(); ok &= estado(at, 'umbral manual')
at.sidebar.slider[0].set_value(0.2).run(); ok &= estado(at, 'umbral 0.2')
# cargo manual
at.checkbox[0].uncheck().run(); ok &= estado(at, 'cargo manual')
# restablecer
btn = [b for b in at.button if 'Restablecer' in b.label][0]; btn.click().run(); ok &= estado(at, 'restablecer')
print('Tablas:', len(at.dataframe), '| subheaders:', len(at.subheader))
print('RESULTADO GLOBAL:', 'OK' if ok else 'HAY ERRORES')
