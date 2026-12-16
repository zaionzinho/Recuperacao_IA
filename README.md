# Recuperação IA — Assistente de Atendimento LojaMais (RAG + Fine-tuning)

Trabalho de recuperação da UC Inteligência Artificial — Faculdade Senac.
Solução: assistente de atendimento de uma loja virtual fictícia (LojaMais) que classifica a intenção do cliente (fine-tuning) e responde com base em documentos da loja, citando as fontes (RAG).

## Estrutura
```
requisitos.txt
pratica/rag/          Atividade A - RAG (rag.py, documentos/, testes_rag.py)
pratica/fine-tuning/  Atividade B - Fine-tuning (dataset.csv, finetuning_classificacao.py)
pratica/solucao/      Atividade C - Mini solução (app.py, base_conhecimento/)
```

## Como executar (Google Colab com GPU recomendado: Ambiente de execução > Alterar tipo > GPU)
```bash
git clone <(https://github.com/zaionzinho/Recuperacao_IA.git)> && cd <PASTA_DO_REPOSITORIO>
pip install -r requisitos.txt

# Atividade A - RAG (8 perguntas de teste; use --sem-llm para resposta extrativa sem LLM)
cd pratica/rag && python testes_rag.py && cd ../..

# Atividade B - Fine-tuning (gera métricas, matrizes de confusão, erros e o modelo)
cd pratica/fine-tuning && python make_dataset.py && python finetuning_classificacao.py && cd ../..

# Atividade C - Mini solução (depende do modelo gerado na Atividade B)
cd pratica/solucao && python app.py
```
Cada pasta em `pratica/` tem um README com mais detalhes. Os modelos são baixados automaticamente do Hugging Face na primeira execução.

## Declaração de uso de IA generativa
Foi utilizada IA generativa (Claude, da Anthropic) como apoio na estruturação do projeto, na elaboração dos documentos fictícios da base de conhecimento, das frases do dataset e do código-fonte. O código foi executado e os resultados revisados pelo(a) autor(a). A geração das respostas do RAG usa o modelo Qwen2.5-1.5B-Instruct.
