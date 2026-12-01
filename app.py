"""Chatbot UPQ - Interfaz Streamlit. Uso: streamlit run app.py"""
import base64
import html
import pickle
import re
import time

import streamlit as st
from utils import limpiar_texto

UMBRAL = 0.55  # confianza mínima; por debajo se activa el fallback
GUINDA, AZUL = "#842941", "#1B1C38"  # colores del logo UPQ
LOGO = "assets/logo_upq.png"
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


@st.cache_data
def logo_base64():
    with open(LOGO, "rb") as f:
        return base64.b64encode(f.read()).decode()


def burbuja(rol, texto, meta=""):
    """Devuelve el HTML de una burbuja de chat (sin avatares)."""
    seguro = html.escape(texto).replace("\n", "<br>")
    seguro = re.sub(r"(https?://[^\s<]*[^\s<.,;)])",
                    r'<a href="\1" target="_blank">\1</a>', seguro)
    pie = f'<div class="meta">{html.escape(meta)}</div>' if meta else ""
    return (f'<div class="fila {rol}"><div class="envoltura">'
            f'<div class="burbuja">{seguro}</div>{pie}</div></div>')


st.set_page_config(page_title="El mejor Asistente de toda la UPQ", page_icon=LOGO, layout="wide")

# ---------------- Estilos ----------------
st.markdown(f"""
<style>
/* Quitar botón Deploy, barra lateral nativa y pie de Streamlit */
.stAppDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"] {{ display: none !important; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.5rem; padding-bottom: 7rem; max-width: 1150px; }}

/* Barra superior bicolor como el aro del logo */
.barra-upq {{ position: fixed; top: 0; left: 0; right: 0; height: 6px; z-index: 999999;
  background: linear-gradient(90deg, {GUINDA} 50%, {AZUL} 50%); }}

/* Banner principal */
.hero {{ padding: 22px 28px; border-radius: 20px; margin-bottom: 18px;
  background: linear-gradient(120deg, {GUINDA} 0%, {AZUL} 100%);
  box-shadow: 0 10px 28px rgba(27,28,56,.28); }}
.hero h1 {{ margin: 0; padding: 0; color: #FFFFFF; font-size: 1.9rem; font-weight: 800; line-height: 1.15; }}
.hero p {{ margin: 6px 0 0 0; color: rgba(255,255,255,.88); font-size: .95rem; }}

/* Chat limpio: burbujas sin avatares */
.fila {{ display: flex; margin: 10px 0; }}
.fila.user {{ justify-content: flex-end; }}
.fila.bot {{ justify-content: flex-start; }}
.envoltura {{ max-width: 80%; }}
.fila.user .envoltura {{ text-align: right; }}
.burbuja {{ display: inline-block; text-align: left; padding: 12px 18px; line-height: 1.55;
  font-size: .97rem; border-radius: 18px; }}
.bot .burbuja {{ background: #FFFFFF; color: {AZUL}; border: 1px solid #E8DCE1;
  border-left: 5px solid {GUINDA}; border-bottom-left-radius: 4px;
  box-shadow: 0 3px 12px rgba(27,28,56,.10); }}
.user .burbuja {{ background: linear-gradient(120deg, {GUINDA}, {AZUL}); color: #FFFFFF;
  border-bottom-right-radius: 4px; box-shadow: 0 3px 12px rgba(132,41,65,.30); }}
.user .burbuja a {{ color: #FFFFFF; }}
.bot .burbuja a {{ color: {GUINDA}; font-weight: 600; }}
.meta {{ font-size: .72rem; color: #8A8A99; margin: 3px 8px 0 8px; }}

/* Panel derecho (menú lateral) */
.panel {{ padding: 22px 20px; border-radius: 20px; text-align: center; color: #FFFFFF;
  background: linear-gradient(180deg, {AZUL} 0%, #2A2B55 100%);
  box-shadow: 0 10px 28px rgba(27,28,56,.28); }}
.panel img {{ width: 110px; height: 110px; border-radius: 50%; background: #FFFFFF; padding: 3px;
  box-shadow: 0 0 0 4px rgba(255,255,255,.30); }}
.panel h3 {{ color: #FFFFFF; margin: 14px 0 6px 0; font-size: 1.15rem; }}
.panel p {{ color: rgba(255,255,255,.88); font-size: .9rem; line-height: 1.5; margin: 0 0 12px 0; }}
.panel .lema {{ color: rgba(255,255,255,.65); font-size: .75rem; letter-spacing: 1.5px;
  text-transform: uppercase; }}

/* Botón borrar conversación: abajo a la derecha */
.st-key-borrar {{ position: fixed; bottom: 92px; right: 32px; width: 230px; z-index: 999; }}
.stButton > button {{ width: 100%; border: 2px solid {GUINDA}; color: #FFFFFF; background: {GUINDA};
  border-radius: 999px; font-weight: 600; transition: all .2s ease; }}
.stButton > button:hover {{ background: #FFFFFF; color: {GUINDA}; border-color: {GUINDA};
  box-shadow: 0 6px 14px rgba(132,41,65,.35); }}
</style>
<div class="barra-upq"></div>
""", unsafe_allow_html=True)

# ---------------- Banner ----------------
st.markdown("""
<div class="hero">
  <h1>Tu Asistente Virtual UPQ</h1>
  <p>Universidad Politécnica de Querétaro | Preguntas frecuentes</p>
</div>
""", unsafe_allow_html=True)

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA, "meta": ""}]

# La caja de escritura queda fija abajo, aunque se declare aquí
pregunta = st.chat_input("Escribe tu pregunta...")

col_chat, col_menu = st.columns([3.2, 1], gap="large")

# ---------------- Menú lateral (derecha) ----------------
with col_menu:
    st.markdown(f"""
    <div class="panel">
      <img src="data:image/png;base64,{logo_base64()}" alt="UPQ">
      <h3>Menú lateral</h3>
      <p>Responde preguntas frecuentes de la UPQ: carreras, admisión, becas, ubicación y contacto.</p>
      <div class="lema">Formando talento automotriz</div>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Borrar conversación", key="borrar"):
        st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA, "meta": ""}]
        st.rerun()

# ---------------- Chat ----------------
with col_chat:
    for m in st.session_state.mensajes:
        rol = "bot" if m["role"] == "assistant" else "user"
        st.markdown(burbuja(rol, m["content"], m.get("meta", "")), unsafe_allow_html=True)

    if pregunta:
        st.session_state.mensajes.append({"role": "user", "content": pregunta, "meta": ""})
        st.markdown(burbuja("user", pregunta), unsafe_allow_html=True)

        respuesta, intencion, conf = responder(pregunta)
        meta = f"Intención: {intencion} · confianza: {conf:.0%}"

        espacio = st.empty()  # efecto de escritura palabra por palabra
        escrito = ""
        for palabra in respuesta.split(" "):
            escrito += palabra + " "
            espacio.markdown(burbuja("bot", escrito), unsafe_allow_html=True)
            time.sleep(0.025)
        espacio.markdown(burbuja("bot", respuesta, meta), unsafe_allow_html=True)
        st.session_state.mensajes.append({"role": "assistant", "content": respuesta, "meta": meta})
