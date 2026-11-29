"""Chatbot UPQ - Interfaz Streamlit. Uso: streamlit run app.py"""
import pickle
import time

import streamlit as st
from utils import limpiar_texto

UMBRAL = 0.55  # confianza mínima; por debajo se activa el fallback
GUINDA, AZUL = "#842941", "#1B1C38"  # colores del logo UPQ
LOGO, ROBOT, USUARIO = "assets/logo_upq.png", "assets/robot_upq.png", "assets/usuario_upq.png"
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


def escribir(texto):
    """Efecto de escritura palabra por palabra."""
    for palabra in texto.split(" "):
        yield palabra + " "
        time.sleep(0.025)


st.set_page_config(page_title="El mejor Asistente de toda la UPQ", page_icon=LOGO)

# ---------------- Estilos ----------------
st.markdown(f"""
<style>
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.5rem; max-width: 860px; }}
footer {{ visibility: hidden; }}

/* Barra superior bicolor como el aro del logo */
.barra-upq {{ position: fixed; top: 0; left: 0; right: 0; height: 6px; z-index: 999999;
  background: linear-gradient(90deg, {GUINDA} 50%, {AZUL} 50%); }}

/* Banner principal */
.hero {{ display: flex; align-items: center; gap: 22px; padding: 22px 28px; border-radius: 20px;
  background: linear-gradient(120deg, {GUINDA} 0%, {AZUL} 100%);
  box-shadow: 0 10px 28px rgba(27,28,56,.28); margin-bottom: 18px; }}
.hero h1 {{ margin: 0; padding: 0; color: #FFFFFF; font-size: 1.9rem; font-weight: 800; line-height: 1.15; }}
.hero p {{ margin: 6px 0 0 0; color: rgba(255,255,255,.88); font-size: .95rem; }}

/* Burbujas de chat */
[data-testid="stChatMessage"] {{ border-radius: 16px; background: #FFFFFF;
  border-left: 5px solid {GUINDA}; box-shadow: 0 3px 12px rgba(27,28,56,.12);
  padding: 14px 18px; margin-bottom: 10px; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
  background: #EEF0FA; border-left: 5px solid {AZUL}; }}

/* Barra lateral azul UPQ */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {AZUL} 0%, #2A2B55 100%); }}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label,
[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] .stButton > button {{ background: transparent; color: #FFFFFF;
  border: 2px solid #FFFFFF; }}
[data-testid="stSidebar"] .stButton > button:hover {{ background: {GUINDA}; border-color: {GUINDA}; }}

</style>
<div class="barra-upq"></div>
""", unsafe_allow_html=True)

# ---------------- Banner ----------------
st.markdown(f"""
<div class="hero">
  <div>
    <h1>Tu Asistente Virtual UPQ</h1>
    <p>Universidad Politécnica de Querétaro | Preguntas frecuentes</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------- Menú lateral ----------------
with st.sidebar:
    st.image(LOGO, width=140)
    st.header("Menú lateral")
    st.write("Responde preguntas frecuentes de la UPQ: carreras, admisión, becas, ubicación y contacto.")
    st.caption("Formando talento automotriz")
    if st.button("Borrar conversación"):
        st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA}]
        st.rerun()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA}]

# ---------------- Historial ----------------
for m in st.session_state.mensajes:
    with st.chat_message(m["role"], avatar=ROBOT if m["role"] == "assistant" else USUARIO):
        st.markdown(m["content"])

# ---------------- Entrada del usuario ----------------
if pregunta := st.chat_input("Escribe tu pregunta..."):
    st.session_state.mensajes.append({"role": "user", "content": pregunta})
    with st.chat_message("user", avatar=USUARIO):
        st.markdown(pregunta)
    respuesta, intencion, conf = responder(pregunta)
    with st.chat_message("assistant", avatar=ROBOT):
        st.write_stream(escribir(respuesta))
        st.caption(f"Intención: {intencion} · confianza: {conf:.0%}")
    st.session_state.mensajes.append({"role": "assistant", "content": respuesta})

