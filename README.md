# Assistente Financeiro Inteligente

Projeto V2 de Inteligência Artificial. Uma aplicação que organiza as finanças de uma pessoa usando as quatro técnicas da disciplina, cada uma com uma função própria:

| Técnica | O que faz no sistema | Onde está |
|---|---|---|
| Rede Neural Artificial | Classifica cada transação do extrato em uma de 8 categorias de gasto | `ia/rede_neural.py`, `ia/classificador.py` |
| Algoritmo Genético | Monta o orçamento do mês que bate a meta de economia com o menor desconforto | `ia/algoritmo_genetico.py` |
| LLM | Interpreta o pedido escrito pela pessoa e o transforma nos parâmetros do algoritmo genético | `ia/llm.py` |
| IA Generativa | Escreve o relatório personalizado e responde perguntas sobre o plano | `ia/llm.py` |

A rede neural e o algoritmo genético foram implementados do zero, só com `numpy`. Não há scikit-learn, Keras, PyTorch nem biblioteca de algoritmos genéticos.

## Como rodar

Requisito: Python 3.11 ou mais novo.

No Windows, dê dois cliques em `iniciar.bat`. Na primeira vez ele cria o ambiente e instala as dependências.

Ou, no PowerShell, dentro da pasta do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

A aplicação abre em `http://localhost:8501`.

## Configurar o modelo de linguagem

A aplicação escolhe o provedor sozinha (barra lateral, opção "Automático"):

1. **Claude (API da Anthropic)**: usado quando há uma chave. Defina a variável de ambiente antes de abrir, ou cole a chave na barra lateral:
   ```powershell
   $env:ANTHROPIC_API_KEY = "sua-chave"
   ```
   Modelo usado: `claude-opus-5-5`.
2. **Ollama (modelo local, gratuito, sem internet)**: usado quando não há chave e o Ollama tem algum modelo baixado. Foi testado com o `qwen2.5:3b` (1,9 GB):
   ```powershell
   ollama pull qwen2.5:3b
   ```
   A primeira chamada leva cerca de 1 minuto, porque o modelo é carregado na memória. As seguintes levam de 4 a 30 segundos.
3. **Offline**: sem chave e sem Ollama, o pedido é lido por regras e o relatório sai de um modelo de texto fixo. Serve só para a aplicação não parar; **não cumpre o RF04**. Para a apresentação, use o Claude ou o Ollama.

## Estrutura

```
app.py                     interface Streamlit (6 abas, uma por etapa)
ia/dados.py                geração dos dados sintéticos e leitura de CSV (RF01)
ia/caracteristicas.py      descrição + valor -> vetor numérico
ia/rede_neural.py          MLP do zero: forward, backprop, Adam, métricas (RF02)
ia/classificador.py        treino/validação/teste e classificação do extrato
ia/algoritmo_genetico.py   AG do zero: população, fitness, seleção, cruzamento, mutação (RF03)
ia/llm.py                  Claude, Ollama e modo offline (RF04)
ia/contexto.py             resultados que o LLM recebe para o relatório e o chat
dados/                     base de treino rotulada e extrato de exemplo (CSV)
```
