"""Atividade C - Assistente de atendimento LojaMais: o classificador (B) direciona a busca do RAG (A).
Uso: python app.py            (com LLM)
     python app.py --sem-llm  (resposta extrativa)"""
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "rag"))
from rag import RAG                      # noqa: E402
from transformers import pipeline        # noqa: E402

CAMINHO_MODELO = os.path.join(AQUI, "..", "fine-tuning", "modelo_intencao")
FONTE_POR_CLASSE = {
    "entrega": "entrega.md",
    "pagamento": "pagamento.md",
    "troca_devolucao": "trocas_devolucoes.md",
    "conta_cadastro": "conta_cadastro.md",
    "promocoes_cupons": "promocoes_cupons.md",
}

classificador = pipeline("text-classification", model=CAMINHO_MODELO)
rag = RAG(pasta=os.path.join(AQUI, "base_conhecimento"), usar_llm="--sem-llm" not in sys.argv)


def atender(pergunta):
    intencao = classificador(pergunta)[0]
    r = rag.responder(pergunta, k=3, fonte=FONTE_POR_CLASSE[intencao["label"]])
    return {"intencao": intencao["label"], "confianca": round(intencao["score"], 3),
            "resposta": r["resposta"], "fontes": r["fontes"]}


if __name__ == "__main__":
    demo = ["Meu pedido não chegou e já passou do prazo.",
            "Posso pagar com dois cartões?",
            "Recebi o produto quebrado, quero devolver.",
            "O cupom não funcionou no carrinho.",
            "Esqueci minha senha."]
    for p in demo:
        a = atender(p)
        print(f"\nPergunta : {p}\nIntenção : {a['intencao']} (confiança {a['confianca']})")
        print(f"Resposta : {a['resposta']}\nFontes   : {a['fontes']}")
    print("\n--- Modo interativo (Enter vazio para sair) ---")
    while True:
        try:
            p = input("\nSua pergunta: ").strip()
        except EOFError:  # execução sem entrada interativa (ex.: !python no Colab)
            break
        if not p:
            break
        a = atender(p)
        print(f"[{a['intencao']} | {a['confianca']}] {a['resposta']}\nFontes: {a['fontes']}")
