# Kuzushiji: reconhecimento de caracteres japoneses históricos com YOLO

Kuzushiji é a escrita cursiva usada no Japão por mais de mil anos, até o início do século XX. Hoje pouca gente
consegue ler esses textos, e milhões de páginas de livros e documentos antigos continuam sem transcrição.

Este projeto usa visão computacional para encontrar os caracteres em páginas digitalizadas, como primeiro
passo para transcrevê-los e traduzi-los para o japonês moderno e para o inglês.

O trabalho virou artigo, publicado na REMICI em junho de 2026:
**[Reconhecimento e Tradução Automatizada de Caracteres Japoneses Históricos em Kuzushiji por meio de Redes Neurais](https://doi.org/10.47402/remici.v5n23626226)**

---

## Resultados

### Etapa 1: localizar os caracteres

Modelo YOLOv8m treinado para detectar duas classes, caractere (Kuzushiji) e selo (Seal), com 40 páginas
de um único livro. Melhor época: 67 de 87 (o treino parou sozinho por early stopping).

| Avaliação | Precisão | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Validação (10 páginas do mesmo livro) | 0,955 | 0,981 | 0,982 | 0,774 |
| Outros livros (12 páginas, pasta `real`) | 0,823 | 0,802 | 0,867 | 0,587 |

A segunda linha é a mais importante: em livros que o modelo nunca viu, o resultado cai, principalmente o
recall. Para generalizar melhor, o treino precisa de páginas de mais livros. Os dois conjuntos são pequenos,
então os números são uma estimativa.

O mAP50-95 mais baixo que o mAP50 mostra que o desenho exato da caixa ainda erra um pouco, o que é esperado
numa escrita cursiva em que os traços se emendam.

![Curvas de treino](yolo/Treinamento/results.png)

![Curva precisão x recall](yolo/Treinamento/BoxPR_curve.png)

Mais gráficos (matriz de confusão, curvas F1, exemplos de previsão) estão em [`yolo/Treinamento/`](yolo/Treinamento).

### Etapa 2: identificar cada caractere

Aqui o modelo precisa dizer qual é o caractere, entre 4.781 classes. Esta etapa **não funcionou**: depois de
112 épocas, o resultado na validação continuou perto de zero.

| Precisão | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,096 | 0,004 | 0,002 | 0,001 |

A causa mais provável é a taxa de aprendizado. No modo automático do Ultralytics, o `lr0` de 0,0005 é ignorado
e a taxa é calculada a partir do número de classes. Com 4.781 classes, ela ficou em torno de 0,000002, baixa
demais para o modelo aprender. O próximo passo é repetir o treino com o otimizador definido à mão.

---

## Como funciona

O treino foi feito em duas etapas:

1. **Detecção.** O YOLOv8m pré-treinado aprende a localizar caracteres e selos nas páginas
   (dataset *Kuzushiji Character and Seal Detection*, 2 classes, imagens de 640 px).
2. **Fine-tuning por caractere.** O dataset da competição
   [Kuzushiji Recognition (Kaggle)](https://www.kaggle.com/competitions/kuzushiji-recognition) é convertido para
   o formato YOLO, com uma classe para cada caractere Unicode (4.781 classes), e o modelo é ajustado nele.
   Divisão: 2.523 imagens de treino, 541 de validação e 541 de teste (70/15/15, `random_state=42`).

O conversor ([`yolo/aprimoramento.py`](yolo/aprimoramento.py)) lê o `train.csv` do Kaggle, onde cada página tem
as anotações no formato `U+XXXX x y largura altura`, transforma as caixas em coordenadas normalizadas do YOLO e
gera o `data.yaml` com o nome de cada classe.

---

## Como rodar

```bash
git clone https://github.com/Mabynha20/Algoritimo-para-identifica-o-de-tradu-o-das-escritas-do-Jap-o-Antigo..git kuzushiji-yolo
cd kuzushiji-yolo
pip install -r requirements.txt
```

As imagens da etapa 2 não ficam no repositório. Baixe os dados da
[competição do Kaggle](https://www.kaggle.com/competitions/kuzushiji-recognition/data) e converta:

```bash
python yolo/aprimoramento.py --input caminho/kuzushiji-recognition --output yolo/Aprimoramento
```

Treino (os comandos das duas etapas, com todos os parâmetros usados, estão no topo de
[`yolo/Treinamento.py`](yolo/Treinamento.py)):

```bash
python yolo/Treinamento.py --data yolo/Aprimoramento/data.yaml --model yolo/Treinamento/weights/best.pt \
    --epochs 200 --imgsz 416 --batch 8 --lr0 0.0005 --patience 15 --cache --cos-lr --name Fine_Tuning
```

Testar o modelo numa página:

```bash
python yolo/Teste_resultado.py --imagens minha_pagina.jpg
```

Os pesos treinados (`best.pt`) estão em `yolo/Treinamento/weights/` e `yolo/Fine_Tuning/weights/`, via Git LFS
(rode `git lfs pull` depois de clonar).

---

## Estrutura

```
yolo/
├── aprimoramento.py        # conversor Kaggle -> formato YOLO
├── Treinamento.py          # treino e fine-tuning
├── Teste_resultado.py      # inferência em imagens novas
├── Treinamento/            # métricas, gráficos e pesos da etapa 1
├── Fine_Tuning/            # configuração e pesos da etapa 2
├── Aprimoramento/          # data.yaml do dataset do Kaggle (as imagens são geradas pelo conversor)
└── Kuzushiji Character and Seal Detection/   # meta.yaml e dataset da etapa 1
```

---

## Equipe

Projeto Integrador, Faculdade Donaduzzi (2026).

Amabilly Riva Dutra, Rafael Lazarin Lobo de Almeida, Matheus Albrecht Gava da Silva, Eduardo Chiela Rodrigues,
Leonardo Secco Silva e Gabriel Aragão Sanches.

### Como citar

> Dutra, A. R. et al. Reconhecimento e Tradução Automatizada de Caracteres Japoneses Históricos em Kuzushiji por
> meio de Redes Neurais. REMICI, 2026. DOI: [10.47402/remici.v5n23626226](https://doi.org/10.47402/remici.v5n23626226)
