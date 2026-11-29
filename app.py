"""Chatbot UPQ - Interfaz Streamlit. Uso: streamlit run app.py"""
import pickle
import streamlit as st
from utils import limpiar_texto

UMBRAL = 0.55  # confianza mínima; por debajo se activa el fallback
FALLBACK = ("Lo siento, no estoy seguro de haber entendido tu pregunta. "
            "Intenta reformularla (por ejemplo: carreras, admisión, becas, ubicación o contacto) "
            "o visita https://www.upq.mx / llama al (442) 101 9000.")
BIENVENIDA = "¡Hola! Responderé a tus dudas sobre la UPQ: carreras, admisión, becas, ubicación…"


@st.cache_resource
def cargar():
    with open("modelo/modelo.pkl", "rb") as f:
        datos = pickle.load(f)
    with open("modelo/vectorizador.pkl", "rb") as f:
        vect = pickle.load(f)
    return datos["modelo"], datos["respuestas"], vect


def responder(texto):
    modelo, respuestas, vect = cargar()
    probs = modelo.predict_proba(vect.transform([limpiar_texto(texto)]))[0]
    confianza = float(probs.max())
    intencion = modelo.classes_[probs.argmax()]
    if confianza < UMBRAL or intencion == "fuera_de_tema":
        return FALLBACK, "fallback", confianza
    return respuestas[intencion], intencion, confianza


st.set_page_config(page_title="El mejor Asistente de toda la UPQ")
st.title("Tu Asistente Virtual UPQ")
st.caption("Universidad Politécnica de Querétaro | Preguntas frecuentes")

# ---- Menú lateral ----
with st.sidebar:
    st.header("Menú lateral")
    st.write("Responde preguntas frecuentes de la UPQ: carreras, admisión, becas, ubicación y contacto.")
    st.caption("Formando talento automotriz")
    if st.button("Borrar conversación"):
        st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA}]
        st.rerun()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA}]

for m in st.session_state.mensajes:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if pregunta := st.chat_input("Escribe tu pregunta..."):
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)
    respuesta, intencion, conf = responder(pregunta)
    with st.chat_message("assistant"):
        st.markdown(respuesta)
        st.caption(f"Intención: {intencion} · confianza: {conf:.0%}")
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})