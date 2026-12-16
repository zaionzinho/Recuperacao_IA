# Atividade A — Sistema RAG
- `documentos/`: 5 documentos fictícios da LojaMais (entrega, pagamento, trocas/devoluções, conta/cadastro, promoções/cupons).
- `rag.py`: chunking (500 caracteres, overlap 80), embeddings `paraphrase-multilingual-MiniLM-L12-v2`, índice FAISS (cosseno), top-k = 3 e geração da resposta com `Qwen2.5-1.5B-Instruct`, citando as fontes.
- `testes_rag.py`: 8 perguntas de teste → `resultados_rag.csv` e `resultados_rag.txt`.

Execução: `pip install -r ../../requisitos.txt && python testes_rag.py` (opcional: `--sem-llm`).
