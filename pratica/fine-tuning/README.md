# Atividade B — Fine-tuning
- `dataset.csv`: 70 frases rotuladas em 5 intenções (entrega, pagamento, troca_devolucao, conta_cadastro, promocoes_cupons). Gerado por `make_dataset.py`.
- `finetuning_classificacao.py`: fine-tuning do BERTimbau; divisão treino/validação/teste estratificada (seed 42); otimizador AdamW; baseline TF-IDF + Regressão Logística.
- Saídas: métricas no terminal, `matriz_confusao_*.png`, `erros_finetuning.csv`, `modelo_intencao/` (não versionado).

Execução: `python make_dataset.py && python finetuning_classificacao.py`.
