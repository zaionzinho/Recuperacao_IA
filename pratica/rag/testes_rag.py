"""Atividade A - 8 perguntas de teste. Gera resultados_rag.csv e resultados_rag.txt (evidências).
Uso: python testes_rag.py            (com LLM, recomendado em GPU)
     python testes_rag.py --sem-llm  (resposta extrativa, rápido)"""
import os
import sys

import pandas as pd
from rag import RAG, AQUI

TESTES = [
    ("Em quantos dias posso desistir de uma compra feita pela internet?", "trocas_devolucoes.md"),
    ("Qual o prazo de validade do código Pix?", "pagamento.md"),
    ("A partir de que valor o frete é grátis no Sudeste?", "entrega.md"),
    ("Como funciona o cashback da loja?", "promocoes_cupons.md"),
    ("Esqueci minha senha, quanto tempo vale o link de recuperação?", "conta_cadastro.md"),
    ("Posso parcelar em 12 vezes sem juros?", "pagamento.md"),
    ("Quantas tentativas de entrega a transportadora faz?", "entrega.md"),
    ("Quantos endereços posso salvar na minha conta?", "conta_cadastro.md"),
]

rag = RAG(usar_llm="--sem-llm" not in sys.argv)
linhas, log = [], []
for pergunta, esperado in TESTES:
    r = rag.responder(pergunta, k=3)
    top1 = r["trechos"][0]["fonte"]
    ok = top1 == esperado
    linhas.append({"pergunta": pergunta, "fonte_esperada": esperado, "fonte_top1": top1,
                   "acertou_fonte": ok, "fontes_top3": ", ".join(r["fontes"]),
                   "resposta": r["resposta"].replace("\n", " ")})
    log.append(f"[{'OK' if ok else 'X '}] {pergunta}\n  Resposta: {r['resposta']}\n  Fontes: {r['fontes']}\n")
    print(log[-1])

df = pd.DataFrame(linhas)
df.to_csv(os.path.join(AQUI, "resultados_rag.csv"), index=False, encoding="utf-8")
resumo = f"Acerto da fonte no top-1: {df.acertou_fonte.mean():.0%} ({df.acertou_fonte.sum()}/{len(df)})"
print(resumo)
with open(os.path.join(AQUI, "resultados_rag.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n" + resumo + "\n")
