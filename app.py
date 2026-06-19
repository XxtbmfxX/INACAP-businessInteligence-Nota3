import random
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).parent
CONFIDENCE_THRESHOLD = 0.3

RESPUESTAS = {
    "saludos": [
        "¡Hola! ¿En qué te puedo ayudar hoy?",
        "¡Bienvenido a nuestra tienda! ¿Qué necesitas?",
    ],
    "despedidas": [
        "¡Hasta pronto! Que tengas un gran día.",
        "¡Adiós! Vuelve cuando quieras.",
    ],
    "estado_pedido": [
        "Puedes revisar el estado con tu número de seguimiento en nuestra web.",
        "Te enviaremos un correo apenas tu pedido salga a reparto.",
    ],
    "medios_pago": [
        "Aceptamos tarjetas de crédito, débito y transferencias bancarias.",
        "Puedes pagar con Webpay y tarjetas bancarias.",
    ],
    "horarios": [
        "Atendemos de lunes a viernes de 9:00 a 18:00 hrs.",
        "Nuestro horario es de 9 AM a 6 PM, días hábiles.",
    ],
    "devoluciones": [
        "Tienes 30 días para realizar cambios o devoluciones con tu boleta.",
        "Revisa nuestra política de devoluciones al final de la página web.",
    ],
    "ubicacion": [
        "Nuestra tienda física principal está en el centro de la ciudad.",
        "Operamos 100% online, hacemos despachos a todo el país.",
    ],
    "promociones": [
        "Revisa la sección 'Ofertas' en nuestro sitio principal.",
        "Suscríbete a nuestro boletín para recibir cupones de descuento.",
    ],
    "contacto_humano": [
        "Transfiriendo tu chat a uno de nuestros ejecutivos...",
        "En breve un asesor humano se contactará contigo.",
    ],
    "facturacion": [
        "La boleta o factura se envía automáticamente a tu correo al confirmar la compra.",
        "Puedes solicitar la factura electrónica ingresando tus datos tributarios en el checkout.",
    ],
}

MENSAJE_NO_ENTENDIDO = (
    "Disculpa, no logré entender tu consulta. "
    "¿Podrías reformularla o pedir hablar con un humano?"
)


@st.cache_resource
def cargar_recursos():
    model = tf.keras.models.load_model(BASE_DIR / "intent_recognition_model.keras")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.joblib")
    label_encoder = joblib.load(BASE_DIR / "label_encoder.joblib")
    return model, vectorizer, label_encoder


def predecir(texto_usuario: str, model, vectorizer, label_encoder) -> tuple[str, float, str | None]:
    vec = vectorizer.transform([texto_usuario]).toarray()
    probabilidades = model.predict(vec, verbose=0)

    indice_ganador = np.argmax(probabilidades)
    probabilidad_ganadora = float(probabilidades[0][indice_ganador])

    if probabilidad_ganadora < CONFIDENCE_THRESHOLD:
        return MENSAJE_NO_ENTENDIDO, probabilidad_ganadora, None

    intencion_ganadora = label_encoder.inverse_transform([indice_ganador])[0]
    respuesta = random.choice(RESPUESTAS[intencion_ganadora])
    return respuesta, probabilidad_ganadora, intencion_ganadora


st.set_page_config(page_title="Asistente de Tienda", page_icon="🛍️")
st.title("🛍️ Asistente Virtual de la Tienda")
st.caption(
    "Preguntame sobre saludos, horarios, estado de pedido, medios de pago, "
    "devoluciones, ubicación, promociones, facturación o pedí hablar con un humano."
)

model, vectorizer, label_encoder = cargar_recursos()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Escribí tu consulta..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    respuesta, confianza, intencion = predecir(prompt, model, vectorizer, label_encoder)

    if intencion:
        contenido = f"**[{intencion.upper()} · {confianza:.0%}]**\n\n{respuesta}"
    else:
        contenido = f"*[sin intención clara · {confianza:.0%}]*\n\n{respuesta}"

    st.session_state.messages.append({"role": "assistant", "content": contenido})
    with st.chat_message("assistant"):
        st.markdown(contenido)
