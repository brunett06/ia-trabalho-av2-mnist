# IA – Trabalho AV2: Classificação e verificação de desempenho em MLP e Deep Learning (MNIST)

**Equipe:** Bruna Aganett (2024101744), Júlia Rozatto (2024101793) e Laura Ferreira (2024101324)

Comparação de quatro classificadores no MNIST, partindo do exemplo LeNet da aula:

| Modelo | Tipo |
|---|---|
| MLP | Rede totalmente conectada definida pela equipe (784 → 512 → 256 → 10) |
| LeNet | Exemplo da aula (CONV 20 5x5 → POOL → CONV 50 5x5 → POOL → FC 500 → FC 10) |
| MiniVGG | Arquitetura do enunciado, sem BatchNormalization |
| Mini-ResNet | Arquitetura escolhida pela equipe: blocos residuais (skip connections), sem BatchNormalization |

## Arquivos

- `Trabalho_AV2_MNIST.ipynb` – notebook completo (abre direto no Google Colab)
- `modelos.py` – definição das 4 arquiteturas em Keras
- `treinar.py` – treina os 4 modelos e gera métricas e matrizes de confusão

## Configuração do experimento

Mesmas condições para todos: imagens normalizadas em [0, 1], otimizador Adam (lr = 0,001), entropia cruzada,
10 épocas, batch de 128, 10% do treino para validação e semente 42. As métricas são calculadas nas 10.000 imagens
de teste; precision, recall e F1 são a média macro entre as 10 classes.

## Resultados (conjunto de teste)

| Modelo | Accuracy | Precision | Recall | F1 Score | Erros | Parâmetros | Tempo de treino* |
|---|---|---|---|---|---|---|---|
| MLP | 0,9796 | 0,9797 | 0,9794 | 0,9795 | 204 | 535.818 | 27 s |
| LeNet | 0,9909 | 0,9910 | 0,9906 | 0,9908 | 91 | 1.256.080 | 187 s |
| MiniVGG | 0,9941 | 0,9942 | 0,9940 | 0,9941 | 59 | 1.676.266 | 437 s |
| Mini-ResNet | 0,9941 | 0,9942 | 0,9940 | 0,9941 | 59 | 399.754 | 1.335 s |

\* Tempo medido em CPU (2 núcleos). No Colab com GPU todos treinam bem mais rápido, mas a ordem se mantém.

As matrizes de confusão de cada modelo são geradas ao executar o notebook (ou `treinar.py`, que salva os PNGs e um `resultados.json` na pasta `resultados/`).

## Como executar

No Colab: abrir `Trabalho_AV2_MNIST.ipynb` e executar todas as células (de preferência com GPU).

Localmente:

```bash
pip install tensorflow scikit-learn matplotlib seaborn
python treinar.py
```
