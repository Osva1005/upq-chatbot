"""Entrena y compara Naive Bayes vs Regresión Logística; guarda el mejor modelo.
Uso: python entrenar.py
"""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from utils import limpiar_texto

df = pd.read_csv("data/corpus_upq.csv")
df["texto_limpio"] = df["texto"].apply(limpiar_texto)

X_tr, X_te, y_tr, y_te = train_test_split(
    df["texto_limpio"], df["intencion"], test_size=0.2, stratify=df["intencion"], random_state=42
)

vectorizador = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
Xtr = vectorizador.fit_transform(X_tr)
Xte = vectorizador.transform(X_te)

modelos = {
    "Naive Bayes": MultinomialNB(alpha=0.05),
    "Regresión Logística": LogisticRegression(C=50, max_iter=2000),
}
mejor, mejor_f1 = None, -1
for nombre, m in modelos.items():
    m.fit(Xtr, y_tr)
    pred = m.predict(Xte)
    f1 = f1_score(y_te, pred, average="macro")
    print(f"\n=== {nombre} | F1 macro = {f1:.3f} ===")
    print(classification_report(y_te, pred, zero_division=0))
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, xticks_rotation=90, colorbar=False)
    ax.set_title(f"Matriz de confusión - {nombre}")
    fig.tight_layout()
    fig.savefig(f"modelo/matriz_{"nb" if "Naive" in nombre else "regresion_logistica"}.png", dpi=100)
    plt.close(fig)
    if f1 > mejor_f1:
        mejor, mejor_f1, mejor_nombre = m, f1, nombre

# Reentrena el ganador con TODO el corpus para la app final
Xall = vectorizador.fit_transform(df["texto_limpio"])
mejor.fit(Xall, df["intencion"])
respuestas = df.drop_duplicates("intencion").set_index("intencion")["respuesta"].to_dict()

with open("modelo/modelo.pkl", "wb") as f:
    pickle.dump({"modelo": mejor, "respuestas": respuestas}, f)
with open("modelo/vectorizador.pkl", "wb") as f:
    pickle.dump(vectorizador, f)
print(f"\nModelo guardado: {mejor_nombre}")
