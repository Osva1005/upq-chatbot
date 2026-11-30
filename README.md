* Chatbot UPQ – Preguntas frecuentes (Aprendizaje supervisado)

Asistente virtual que responde preguntas frecuentes de la Universidad Politécnica de Querétaro. Usa TF-IDF y aprendizaje supervisado, y funciona de forma local, sin APIs externas.

Integrantes:
-Ruiz Arvizu Carlos Uriel
-Peña Navarrete Osvaldo

* Cómo funciona
El usuario escribe una pregunta, el modelo (Regresión Logística) detecta la intención y el bot muestra la respuesta oficial. Si no está seguro (confianza menor a 0.55) o la pregunta no es de la UPQ, responde con un mensaje de fallback.

* Archivos
- data/corpus_upq.csv: preguntas, intenciones y respuestas
- utils.py: limpieza del texto
- entrenar.py: entrena y compara Naive Bayes y Regresión Logística
- entrenamiento_modelo.ipynb: proceso, métricas y matrices de confusión
- modelo/: modelo y vectorizador entrenados (.pkl)
- app.py: interfaz de chat en Streamlit
- assets/: logo y avatares

* Cómo ejecutarlo
-git clone https://github.com/Osva1005/upq-chatbot
-cd upq-chatbot
-python -m venv .venv
-.venv\Scripts\activate.bat
-pip install -r requirements.txt
-python entrenar.py (opcional por que ya incluye pkl)
-streamlit run app.py

La app se abre en http://localhost:8501. 

* Fuentes
Convocatoria de Admisión UPQ 2026 y https://www.upq.mx