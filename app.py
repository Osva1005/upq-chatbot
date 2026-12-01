"""Chatbot UPQ - Interfaz Streamlit. Uso: streamlit run app.py"""
import base64
import html
import os
import pickle
import re
import time

import streamlit as st
from utils import limpiar_texto

UMBRAL = 0.55            # confianza mínima; por debajo se activa el fallback
MOSTRAR_DETALLE = True   # muestra "intención · confianza" bajo cada respuesta (ponlo en False para la versión final)
GUINDA, AZUL = "#842941", "#1B1C38"  # colores del logo UPQ
LOGO = "assets/logo_upq.png"
FALLBACK = ("Lo siento, no estoy seguro de haber entendido tu pregunta. Solo puedo ayudarte con temas de la UPQ "
            "(carreras, admisión, reinscripción, becas, titulación, transporte, calendario, trámites…). "
            "Intenta reformularla o visita https://www.upq.mx / llama al (442) 101 9000.")
BIENVENIDA = ("¡Hola! Soy el asistente virtual de la UPQ. Pregúntame sobre carreras, admisión, reinscripción, "
              "becas, titulación, transporte, calendario escolar y otros trámites.")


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
    """Devuelve el logo en base64, o None si no existe el archivo."""
    if not os.path.exists(LOGO):
        return None
    with open(LOGO, "rb") as f:
        return base64.b64encode(f.read()).decode()


def logo_html():
    b64 = logo_base64()
    return f'<img src="data:image/png;base64,{b64}" alt="UPQ">' if b64 else ""


def burbuja(rol, texto, meta=""):
    """Devuelve el HTML de una burbuja de chat."""
    seguro = html.escape(texto).replace("\n", "<br>")
    seguro = re.sub(r"(https?://[^\s<]*[^\s<.,;)])",
                    r'<a href="\1" target="_blank">\1</a>', seguro)
    pie = f'<div class="meta">{html.escape(meta)}</div>' if (meta and MOSTRAR_DETALLE) else ""
    return (f'<div class="fila {rol}"><div class="envoltura">'
            f'<div class="burbuja">{seguro}</div>{pie}</div></div>')


def reiniciar():
    st.session_state.mensajes = [{"role": "assistant", "content": BIENVENIDA, "meta": ""}]


st.set_page_config(page_title="Asistente Virtual UPQ", page_icon=LOGO if os.path.exists(LOGO) else "🎓", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------- Estilos ----------------
ANCHO = "1280px"
st.markdown(f"""
<style>
/* Quitar elementos nativos de Streamlit */
.stAppDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDeployButton"] {{ display: none !important; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
footer {{ visibility: hidden; }}

/* Mismo ancho y márgenes para el contenido y para la caja de escritura */
.block-container {{ max-width: {ANCHO}; padding: 2.4rem 2.5rem 7rem 2.5rem; }}
[data-testid="stBottomBlockContainer"] {{ max-width: {ANCHO}; padding: 1rem 2.5rem 1.5rem 2.5rem; }}
[data-testid="stBottom"] > div {{ background: #FFFFFF; }}

/* Barra superior bicolor como el aro del logo */
.barra-upq {{ position: fixed; top: 0; left: 0; right: 0; height: 6px; z-index: 999999;
  background: linear-gradient(90deg, {GUINDA} 50%, {AZUL} 50%); }}

/* Encabezado */
.hero {{ display: flex; align-items: center; gap: 22px; padding: 30px 36px; border-radius: 22px;
  margin-bottom: 26px; background: linear-gradient(120deg, {GUINDA} 0%, {AZUL} 100%);
  box-shadow: 0 8px 24px rgba(27,28,56,.22); }}
.hero img {{ width: 72px; height: 72px; border-radius: 50%; background: #FFFFFF; padding: 2px; flex-shrink: 0; }}
.hero h1 {{ margin: 0; padding: 0; color: #FFFFFF; font-size: 2rem; font-weight: 800; line-height: 1.15; }}
.hero p {{ margin: 6px 0 0 0; color: rgba(255,255,255,.85); font-size: 1rem; }}

/* Burbujas de chat */
.fila {{ display: flex; margin: 12px 0; }}
.fila.user {{ justify-content: flex-end; }}
.fila.bot {{ justify-content: flex-start; }}
.envoltura {{ max-width: 85%; }}
.fila.user .envoltura {{ text-align: right; }}
.burbuja {{ display: inline-block; text-align: left; padding: 12px 16px; line-height: 1.55;
  font-size: .96rem; border-radius: 16px; overflow-wrap: anywhere; }}
.bot .burbuja {{ background: #FFFFFF; color: {AZUL}; border: 1px solid #ECE3E7;
  border-left: 4px solid {GUINDA}; border-bottom-left-radius: 4px;
  box-shadow: 0 2px 10px rgba(27,28,56,.07); }}
.user .burbuja {{ background: linear-gradient(120deg, {GUINDA}, {AZUL}); color: #FFFFFF;
  border-bottom-right-radius: 4px; box-shadow: 0 2px 10px rgba(132,41,65,.25); }}
.user .burbuja a {{ color: #FFFFFF; }}
.bot .burbuja a {{ color: {GUINDA}; font-weight: 600; }}
.meta {{ font-size: .72rem; color: #8A8A99; margin: 4px 6px 0 6px; }}

/* Columna derecha: se queda fija al hacer scroll */
[data-testid="stColumn"]:has(.panel), [data-testid="column"]:has(.panel) {{
  position: sticky; top: 1.5rem; align-self: flex-start; transform: translateX(18px); }}
.panel {{ padding: 24px 20px 48px 20px; border-radius: 18px; text-align: center; color: #FFFFFF;
  background: linear-gradient(180deg, {AZUL} 0%, #2A2B55 100%);
  box-shadow: 0 8px 24px rgba(27,28,56,.22); margin-bottom: 20px; }}
.panel img {{ width: 84px; height: 84px; border-radius: 50%; background: #FFFFFF; padding: 3px;
  box-shadow: 0 0 0 4px rgba(255,255,255,.25); }}
.panel h3 {{ color: #FFFFFF; margin: 12px 0 6px 0; padding: 0; font-size: 1.08rem; }}
.panel p {{ color: rgba(255,255,255,.85); font-size: .88rem; line-height: 1.55; margin: 0 0 18px 0; }}
.panel .lema {{ color: rgba(255,255,255,.6); font-size: .7rem; letter-spacing: 1.5px; text-transform: uppercase; }}
.contacto {{ font-size: .78rem; color: #8A8A99; text-align: center; margin-top: 10px; line-height: 1.5; }}
.contacto a {{ color: {GUINDA}; text-decoration: none; font-weight: 600; }}

/* Botón borrar conversación */
.st-key-borrar, .st-key-borrar .stButton {{ display: flex; justify-content: center; width: 100%; }}
.st-key-borrar button p {{ font-size: 1.02rem; font-weight: 600; }}
.st-key-borrar button {{ width: 90%; min-height: 48px; padding: 10px 18px; font-size: 1.02rem; border: 1.5px solid {GUINDA}; color: {GUINDA}; background: #FFFFFF;
  border-radius: 999px; font-weight: 600; transition: all .15s ease; }}
.st-key-borrar button:hover {{ background: {GUINDA}; color: #FFFFFF; border-color: {GUINDA}; }}

/* Caja de escritura */
[data-testid="stChatInput"] {{ border-radius: 14px; }}

/* Celular: el encabezado se compacta y las columnas se apilan */
@media (max-width: 640px) {{
  .hero {{ padding: 14px 16px; gap: 12px; }}
  .hero img {{ width: 44px; height: 44px; }}
  .hero h1 {{ font-size: 1.25rem; }}
  [data-testid="stColumn"]:has(.panel), [data-testid="column"]:has(.panel) {{ position: static; transform: none; }}
  .block-container, [data-testid="stBottomBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; }}
}}
</style>
<div class="barra-upq"></div>
""", unsafe_allow_html=True)

# ---------------- Encabezado ----------------
st.markdown(f"""
<div class="hero">
  {logo_html()}
  <div>
    <h1>Asistente Virtual UPQ</h1>
    <p>Universidad Politécnica de Querétaro · Preguntas frecuentes</p>
  </div>
</div>
""", unsafe_allow_html=True)

if "mensajes" not in st.session_state:
    reiniciar()

# La caja de escritura queda fija abajo, aunque se declare aquí
pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ...")

col_chat, col_menu = st.columns([2.7, 1], gap="large")

# ---------------- Columna derecha ----------------
with col_menu:
    st.markdown(f"""
    <div class="panel">
      {logo_html()}
      <h3>¿En qué te ayudo?</h3>
      <p>Respondo dudas sobre carreras, admisión, becas, trámites, transporte y calendario de la UPQ.</p>
      <div class="lema">Formando talento automotriz</div>
    </div>
    """, unsafe_allow_html=True)
    st.button("Borrar conversación", key="borrar", on_click=reiniciar)
    st.markdown("""
    <div class="contacto">
      <a href="https://www.upq.mx" target="_blank">www.upq.mx</a> · (442) 101 9000
    </div>
    """, unsafe_allow_html=True)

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
            time.sleep(0.02)
        espacio.markdown(burbuja("bot", respuesta, meta), unsafe_allow_html=True)
        st.session_state.mensajes.append({"role": "assistant", "content": respuesta, "meta": meta})
