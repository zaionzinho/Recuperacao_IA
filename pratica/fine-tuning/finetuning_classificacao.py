"""Atividade B - Fine-tuning de classificador de intenção (BERTimbau) + baseline + métricas.
Divisão: treino / validação / teste (estratificada)."""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

AQUI = os.path.dirname(os.path.abspath(__file__))
SEED = 42
MODELO = "neuralmind/bert-base-portuguese-cased"  # BERTimbau
HIPERPARAMETROS = dict(num_train_epochs=6, per_device_train_batch_size=8,
                       learning_rate=3e-5, weight_decay=0.01)
OTIMIZADOR = "adamw_torch"

df = pd.read_csv(os.path.join(AQUI, "dataset.csv"))
classes = sorted(df.rotulo.unique())
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}
df["y"] = df.rotulo.map(label2id)

trv, teste = train_test_split(df, test_size=0.2, stratify=df.y, random_state=SEED)
treino, val = train_test_split(trv, test_size=0.18, stratify=trv.y, random_state=SEED)
print(f"Treino: {len(treino)} | Validação: {len(val)} | Teste: {len(teste)} | Classes: {classes}")
print("Hiperparâmetros:", HIPERPARAMETROS, "| otimizador:", OTIMIZADOR, "| modelo:", MODELO)

# ---------- Baseline: TF-IDF + Regressão Logística ----------
vet = TfidfVectorizer(ngram_range=(1, 2))
Xtr = vet.fit_transform(treino.texto)
base = LogisticRegression(max_iter=1000).fit(Xtr, treino.y)
pred_base_val = base.predict(vet.transform(val.texto))
pred_base = base.predict(vet.transform(teste.texto))

# ---------- Fine-tuning ----------
tok = AutoTokenizer.from_pretrained(MODELO)
modelo = AutoModelForSequenceClassification.from_pretrained(
    MODELO, num_labels=len(classes), id2label=id2label, label2id=label2id)


class DS(torch.utils.data.Dataset):
    def __init__(self, textos, ys):
        self.enc = tok(list(textos), truncation=True, padding=True, max_length=64)
        self.ys = list(ys)

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.ys[i])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    p = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, p), "f1_macro": f1_score(labels, p, average="macro")}


kw = dict(output_dir=os.path.join(AQUI, "saida_treino"), seed=SEED, report_to="none",
          save_strategy="no", logging_steps=5, optim=OTIMIZADOR, **HIPERPARAMETROS)
try:
    args = TrainingArguments(eval_strategy="epoch", **kw)
except TypeError:  # versões antigas do transformers
    args = TrainingArguments(evaluation_strategy="epoch", **kw)

ds_val, ds_teste = DS(val.texto, val.y), DS(teste.texto, teste.y)
trainer = Trainer(model=modelo, args=args, train_dataset=DS(treino.texto, treino.y),
                  eval_dataset=ds_val, compute_metrics=compute_metrics)
trainer.train()
pred_ft_val = np.argmax(trainer.predict(ds_val).predictions, axis=1)
pred_ft = np.argmax(trainer.predict(ds_teste).predictions, axis=1)


# ---------- Métricas ----------
def metricas(nome, y, pred):
    acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
    print(f"{nome:<34} acurácia={acc:.3f}  F1-macro={f1:.3f}")


print("\n=== RESULTADOS ===")
metricas("VALIDAÇÃO - Baseline TF-IDF+LR", val.y, pred_base_val)
metricas("VALIDAÇÃO - Fine-tuning", val.y, pred_ft_val)
metricas("TESTE - Baseline TF-IDF+LR", teste.y, pred_base)
metricas("TESTE - Fine-tuning", teste.y, pred_ft)

for nome, pred in [("baseline", pred_base), ("finetuning", pred_ft)]:
    cm = confusion_matrix(teste.y, pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=30, colorbar=False)
    ax.set_title(f"Matriz de confusão (teste) - {nome}")
    plt.tight_layout()
    plt.savefig(os.path.join(AQUI, f"matriz_confusao_{nome}.png"), dpi=150)
    plt.close()

# ---------- Análise de erros ----------
erros = teste.assign(previsto=[id2label[i] for i in pred_ft]).query("rotulo != previsto")
erros[["texto", "rotulo", "previsto"]].to_csv(os.path.join(AQUI, "erros_finetuning.csv"),
                                              index=False, encoding="utf-8")
print(f"\nErros do fine-tuning no teste: {len(erros)} (ver erros_finetuning.csv)")
if len(erros):
    print(erros[["texto", "rotulo", "previsto"]].to_string(index=False))

trainer.save_model(os.path.join(AQUI, "modelo_intencao"))
tok.save_pretrained(os.path.join(AQUI, "modelo_intencao"))
print("\nModelo salvo em modelo_intencao/")
