"""Treina os 4 classificadores no MNIST e salva métricas + matrizes de confusão."""
import gzip, json, os, sys, time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from modelos import MODELOS

SEED = 42
EPOCHS = 10
BATCH = 128
OUT = sys.argv[2] if len(sys.argv) > 2 else "resultados"
os.makedirs(OUT, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


def _idx(path, offset):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def carregar_mnist(pasta=None):
    if pasta:  # arquivos idx originais
        xtr = _idx(f"{pasta}/train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        ytr = _idx(f"{pasta}/train-labels-idx1-ubyte.gz", 8)
        xte = _idx(f"{pasta}/t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
        yte = _idx(f"{pasta}/t10k-labels-idx1-ubyte.gz", 8)
        return (xtr, ytr), (xte, yte)
    return tf.keras.datasets.mnist.load_data()


(x_train, y_train), (x_test, y_test) = carregar_mnist(sys.argv[1] if len(sys.argv) > 1 else None)
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]
print("treino:", x_train.shape, "teste:", x_test.shape)

resultados = {}
for nome, construtor in MODELOS.items():
    print(f"\n===== {nome} =====")
    tf.keras.utils.set_random_seed(SEED)
    modelo = construtor()
    modelo.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    hist = modelo.fit(x_train, y_train, validation_split=0.1, epochs=EPOCHS,
                      batch_size=BATCH, verbose=2)
    t_treino = time.time() - t0

    y_pred = modelo.predict(x_test, batch_size=512, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred)
    resultados[nome] = {
        "parametros": int(modelo.count_params()),
        "tempo_treino_s": round(t_treino, 1),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro"),
        "recall": recall_score(y_test, y_pred, average="macro"),
        "f1": f1_score(y_test, y_pred, average="macro"),
        "erros": int((y_pred != y_test).sum()),
        "matriz_confusao": cm.tolist(),
        "historico": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
        "relatorio": classification_report(y_test, y_pred, digits=4, output_dict=True),
    }
    print(classification_report(y_test, y_pred, digits=4))

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=range(10), yticklabels=range(10))
    plt.title(f"Matriz de confusão – {nome} (acurácia {resultados[nome]['accuracy']:.4f})")
    plt.xlabel("Classe prevista"); plt.ylabel("Classe real")
    plt.tight_layout(); plt.savefig(f"{OUT}/matriz_confusao_{nome}.png", dpi=150); plt.close()

    with open(f"{OUT}/resultados.json", "w") as f:
        json.dump(resultados, f, indent=2)

print("\nResumo (teste, macro):")
print(f"{'Modelo':12s}{'Acc':>8s}{'Prec':>8s}{'Rec':>8s}{'F1':>8s}{'Erros':>7s}{'Params':>10s}{'Tempo(s)':>10s}")
for n, r in resultados.items():
    print(f"{n:12s}{r['accuracy']:8.4f}{r['precision']:8.4f}{r['recall']:8.4f}{r['f1']:8.4f}"
          f"{r['erros']:7d}{r['parametros']:10d}{r['tempo_treino_s']:10.1f}")
