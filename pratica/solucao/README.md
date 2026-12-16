# Atividade C — Mini solução: Assistente de atendimento LojaMais
Fluxo: pergunta do cliente → classificador de intenção (B) → busca RAG restrita ao documento da intenção (A) → resposta gerada com fontes.
- `app.py`: demonstração (5 perguntas) e modo interativo.
- `base_conhecimento/`: cópia dos 5 documentos usados pelo RAG.
- Requer o modelo treinado em `../fine-tuning/modelo_intencao/` (rode a Atividade B antes).

Execução: `python app.py` (opcional: `--sem-llm`).
