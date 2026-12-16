"""Atividade A - RAG: chunking, embeddings, base vetorial (FAISS), top-k e geração de resposta com fontes."""
import glob
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

AQUI = os.path.dirname(os.path.abspath(__file__))
MODELO_EMB = "paraphrase-multilingual-MiniLM-L12-v2"   # embeddings multilíngues (384 dimensões)
MODELO_LLM = "Qwen/Qwen2.5-1.5B-Instruct"              # LLM pequeno para gerar a resposta
CHUNK_SIZE = 500   # caracteres por chunk (~1 parágrafo curto)
OVERLAP = 80       # sobreposição (~16%) para não cortar informação na fronteira


def carregar_documentos(pasta):
    docs = []
    for caminho in sorted(glob.glob(os.path.join(pasta, "*.md"))):
        with open(caminho, encoding="utf-8") as f:
            docs.append((os.path.basename(caminho), f.read()))
    return docs


def chunking(texto, tamanho=CHUNK_SIZE, overlap=OVERLAP):
    chunks, ini = [], 0
    while ini < len(texto):
        fim = min(ini + tamanho, len(texto))
        chunks.append(texto[ini:fim].strip())
        if fim == len(texto):
            break
        ini = fim - overlap
    return [c for c in chunks if c]


class RAG:
    def __init__(self, pasta=None, usar_llm=True):
        pasta = pasta or os.path.join(AQUI, "documentos")
        self.usar_llm = usar_llm
        self._llm = None
        self.modelo = SentenceTransformer(MODELO_EMB)
        self.chunks, self.fontes = [], []
        for nome, texto in carregar_documentos(pasta):
            for c in chunking(texto):
                self.chunks.append(c)
                self.fontes.append(nome)
        emb = self.modelo.encode(self.chunks, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])  # produto interno = cosseno (vetores normalizados)
        self.index.add(np.array(emb, dtype="float32"))

    def buscar(self, pergunta, k=3, fonte=None):
        """Top-k chunks mais similares. Se 'fonte' for dada, restringe a esse documento."""
        q = self.modelo.encode([pergunta], normalize_embeddings=True)
        n = len(self.chunks) if fonte else k
        scores, ids = self.index.search(np.array(q, dtype="float32"), n)
        res = []
        for s, i in zip(scores[0], ids[0]):
            if fonte and self.fontes[i] != fonte:
                continue
            res.append({"fonte": self.fontes[i], "trecho": self.chunks[i], "score": float(s)})
            if len(res) == k:
                break
        return res

    def _carregar_llm(self):
        if self._llm is None:
            from transformers import pipeline
            self._llm = pipeline("text-generation", model=MODELO_LLM,
                                 device_map="auto", torch_dtype="auto")
        return self._llm

    def gerar(self, pergunta, trechos):
        contexto = "\n\n".join(f"[Fonte: {t['fonte']}]\n{t['trecho']}" for t in trechos)
        mensagens = [
            {"role": "system", "content": (
                "Você é o assistente de atendimento da loja virtual LojaMais. Responda em português, "
                "de forma curta e objetiva, usando SOMENTE as informações dos trechos fornecidos. "
                "Se a resposta não estiver nos trechos, diga que não encontrou a informação. "
                "Ao final, cite as fontes entre colchetes, por exemplo [entrega.md].")},
            {"role": "user", "content": f"Trechos:\n{contexto}\n\nPergunta: {pergunta}"},
        ]
        saida = self._carregar_llm()(mensagens, max_new_tokens=200, do_sample=False, return_full_text=False)
        txt = saida[0]["generated_text"]
        if isinstance(txt, list):  # algumas versões retornam a lista de mensagens
            txt = txt[-1]["content"]
        return txt.strip()

    def responder(self, pergunta, k=3, fonte=None):
        trechos = self.buscar(pergunta, k, fonte)
        if not trechos:
            resposta = "Não encontrei informação sobre isso."
        elif self.usar_llm:
            resposta = self.gerar(pergunta, trechos)
        else:  # modo extrativo (sem LLM): devolve o trecho mais relevante
            resposta = trechos[0]["trecho"]
        return {"pergunta": pergunta, "resposta": resposta, "trechos": trechos,
                "fontes": sorted({t["fonte"] for t in trechos})}


if __name__ == "__main__":
    rag = RAG()
    print(f"{len(rag.chunks)} chunks de {len(set(rag.fontes))} documentos indexados.")
    r = rag.responder("Qual o prazo para devolver uma compra?")
    print(r["resposta"], "\nFontes:", r["fontes"])
