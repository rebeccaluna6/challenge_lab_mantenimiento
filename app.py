import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from groq import Groq

st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="⚙️",
    layout="wide"
)

# 1. Cargar modelo entrenado en caché (desacoplado del CSV)
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

modelo = cargar_modelo()

st.title("⚙️ Sistema Predictivo de Mantenimiento Industrial")
st.markdown("Diagnóstico de telemetría en tiempo real y generación automática de Órdenes de Trabajo con IA.")

# 2. Controles interactivos en la barra lateral (st.sidebar)
st.sidebar.header("🎛️ Telemetría de Sensores")
temperatura = st.sidebar.number_input("Temperatura (°C)", min_value=20.0, max_value=150.0, value=60.0, step=0.5)
vibracion = st.sidebar.number_input("Vibración (mm/s)", min_value=0.0, max_value=20.0, value=1.5, step=0.1)
horas = st.sidebar.number_input("Horas de Operación", min_value=0, max_value=10000, value=300, step=50)
presion = st.sidebar.number_input("Presión (PSI)", min_value=50.0, max_value=200.0, value=92.0, step=0.5)

# 3. Tarjetas visuales st.metric en 4 columnas
st.subheader("📊 Lecturas Actuales de Maquinaria")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

st.divider()

# 4. Predicción y cálculo de probabilidades
entrada = pd.DataFrame([{
    "temperatura_c": temperatura,
    "vibracion_mms": vibracion,
    "horas_operacion": horas,
    "presion_psi": presion
}])

prediccion = int(modelo.predict(entrada)[0])
probabilidades = modelo.predict_proba(entrada)[0]
confianza = probabilidades[prediccion] * 100

estados_info = {
    0: ("Operación Normal", "Parámetros dentro de rango estable."),
    1: ("Mantenimiento Preventivo", "Desgaste moderado detectado; requiere revisión programada."),
    2: ("Fallo Crítico", "Riesgo inminente de avería; requiere paro inmediato.")
}

nombre_estado, desc_estado = estados_info[prediccion]

st.subheader("🔍 Diagnóstico del Modelo Predictivo")
if prediccion == 0:
    st.success(f"**Estado 0 — {nombre_estado}** (Confianza: {confianza:.1f}%): {desc_estado}")
elif prediccion == 1:
    st.warning(f"**Estado 1 — {nombre_estado}** (Confianza: {confianza:.1f}%): {desc_estado}")
else:
    st.error(f"**Estado 2 — {nombre_estado}** (Confianza: {confianza:.1f}%): {desc_estado}")

# 5. Generación de dictamen u Orden de Trabajo con Groq API (con manejo de errores)
st.subheader("🤖 Asistente Técnico de Mantenimiento (Groq AI)")

try:
    api_key = st.secrets["GROQ_API_KEY"]
    client = Groq(api_key=api_key)

    # Detección dinámica de modelo activo para evitar errores 404
    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
    ]
    modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

    system_prompt = (
        "Eres un Jefe de Mantenimiento Industrial experto en confiabilidad de maquinaria "
        "y seguridad industrial. Responde siempre en español con lenguaje técnico claro."
    )

    folio = f"OT-{datetime.now().strftime('%Y%m%d-%H%M')}"
    lecturas_texto = (
        f"Temperatura: {temperatura} °C | Vibración: {vibracion} mm/s | "
        f"Horas de operación: {horas} hrs | Presión: {presion} PSI."
    )

    if prediccion == 0:
        user_prompt = (
            f"La maquinaria presenta Estado 0 (Operación Normal) con {confianza:.1f}% de confianza. "
            f"Lecturas: {lecturas_texto}. "
            "Emite un dictamen breve de monitoreo preventivo (máximo 4 líneas) confirmando continuidad operativa."
        )
    else:
        nivel = "PREVENTIVO (Estado 1)" if prediccion == 1 else "CRÍTICO / PARO INMEDIATO (Estado 2)"
        user_prompt = (
            f"La maquinaria presenta diagnóstico {nivel} con {confianza:.1f}% de confianza. "
            f"Lecturas: {lecturas_texto}. "
            f"Genera una Orden de Trabajo Técnico en formato Markdown que incluya exactamente estas 4 secciones:\n"
            f"1. **Folio:** {folio}\n"
            f"2. **Diagnóstico Técnico:** explicación de la anomalía según los sensores.\n"
            f"3. **3 Acciones Técnicas:** lista numerada de intervenciones concretas.\n"
            f"4. **Equipo de Seguridad (EPP):** equipamiento obligatorio para el personal."
        )

    with st.spinner("Generando análisis técnico con IA..."):
        respuesta = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3
        )
        st.markdown(respuesta.choices[0].message.content)

except KeyError:
    st.info("⚠️ No se encontró `GROQ_API_KEY` en `st.secrets`. El diagnóstico de Machine Learning sigue operativo.")
except Exception as e:
    st.info(f"⚠️ Servicio de IA temporalmente no disponible ({type(e).__name__}). El diagnóstico predictivo local continúa activo sin interrupciones.")
    