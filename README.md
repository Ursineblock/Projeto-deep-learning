# Classificação Automática de Resíduos Recicláveis em 12 Classes com Transfer Learning

- **Disciplina:** Aprendizado Profundo 2026.2 — Trabalho da Unidade III
- **Categoria do projeto:** Classificação de Imagens
- **Autor:** Raul Gabriel de Oliveira Carvalho — 20250002950
- **Notebook:** [`classificacao_lixo_resnet18.ipynb`](classificacao_lixo_resnet18.ipynb) — [abrir no Colab](https://colab.research.google.com/github/Ursineblock/Projeto-deep-learning/blob/main/classificacao_lixo_resnet18.ipynb)
- **Demonstração interativa:** [site no GitHub Pages](https://ursineblock.github.io/Projeto-deep-learning/) · [versão Gradio no Colab](https://colab.research.google.com/github/Ursineblock/Projeto-deep-learning/blob/main/demo_gradio.ipynb) — veja a [seção 5](#5-demonstração-interativa)
- **Apresentação (8 slides, ~10 min):** [PDF](slides/apresentacao.pdf) · [PowerPoint editável](slides/apresentacao.pptx)

## 1. Introdução

### Problema

A separação correta dos resíduos é uma etapa essencial da reciclagem, mas ainda depende em grande parte de triagem manual, que é lenta, cara e sujeita a erros. Sistemas de visão computacional capazes de identificar o tipo de material a partir de uma imagem podem apoiar essa triagem, por exemplo em esteiras de cooperativas de reciclagem ou em aplicativos que orientam o descarte.

### Objetivo

Desenvolver e comparar modelos de aprendizado profundo que classifiquem imagens de resíduos em **12 categorias**: battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash e white-glass.

A pergunta central do trabalho é: **quanto o transfer learning ajuda nesse problema e quanto a escolha da arquitetura importa?** Para respondê-la, foram treinados quatro modelos com o mesmo protocolo (mesma divisão de dados, mesmo pré-processamento e mesmo critério de parada):

1. ResNet18 pré-treinada na ImageNet (transfer learning)
2. ResNet18 treinada do zero (mesma arquitetura, sem pré-treino)
3. ResNet50 pré-treinada na ImageNet
4. CNN simples escrita do zero (baseline pequeno)

## 2. Desenvolvimento e técnicas utilizadas

### 2.1 Dataset

- **Fonte:** [Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), Kaggle (baixado com `kagglehub`). São 15.515 imagens.
- **Estrutura:** imagens organizadas em uma pasta por classe, lidas com `torchvision.datasets.ImageFolder`.
- **Desbalanceamento:** a classe `clothes` é bem maior que as demais (798 das 2.324 imagens de teste, cerca de 34%). Por isso, além da acurácia, foram usados o F1 por classe e o F1 macro.
- **Duplicatas:** arquivos idênticos foram encontrados comparando o hash MD5 de cada imagem. Para evitar vazamento de dados entre treino, validação e teste, as cópias foram removidas **antes** da divisão: mantém-se uma imagem por grupo e, se as cópias tivessem rótulos diferentes, o grupo inteiro seria descartado. Resultado: 15.515 → 15.493 imagens (22 removidas).

### 2.2 Divisão dos dados

Divisão estratificada (mantém a proporção de cada classe) em 70% treino, 15% validação e 15% teste, com semente fixa (42). Assim, todos os modelos usam exatamente os mesmos conjuntos.

| Conjunto | Imagens |
|---|---|
| Treino | 10.845 |
| Validação | 2.324 |
| Teste | 2.324 |

O conjunto de teste só foi usado no final, para a avaliação oficial.

### 2.3 Pré-processamento e data augmentation

- Entrada de 224×224 pixels e normalização com média e desvio-padrão da ImageNet.
- **Treino:** `RandomResizedCrop(224, scale=(0.7, 1.0))`, espelhamento horizontal, rotação de até 15° e `ColorJitter` (brilho, contraste e saturação de 0,2).
- **Validação e teste:** apenas redimensionamento e normalização.

### 2.4 Modelos

| Modelo | Descrição |
|---|---|
| ResNet18 pré-treinada | Pesos da ImageNet. Camadas iniciais congeladas; treinados o último bloco (`layer4`) e uma nova camada final de 12 saídas. |
| ResNet18 do zero | Mesma arquitetura, pesos aleatórios, todas as camadas treináveis. Isola o efeito do transfer learning. |
| ResNet50 pré-treinada | Mesma estratégia da ResNet18 pré-treinada, com uma arquitetura maior. |
| CNN simples | 4 blocos (Conv 3×3 → BatchNorm → ReLU → MaxPool) com 32, 64, 128 e 256 filtros, AdaptiveAvgPool, Dropout 0,4 e camada linear. Cerca de 392 mil parâmetros. |

### 2.5 Treinamento

- **Função de perda:** entropia cruzada.
- **Otimizador:** Adam, batch de 32.
- **Modelos pré-treinados:** taxa de aprendizado de 1e-4 para o `layer4` (já pré-treinado) e 1e-3 para a camada final (nova). A ResNet50 foi limitada a 12 épocas; a ResNet18, a 30.
- **Modelos do zero:** taxa de aprendizado de 1e-3 em todas as camadas, até 40 épocas.
- **Scheduler:** `ReduceLROnPlateau` (reduz a taxa pela metade quando a loss de validação estagna).
- **Early stopping:** o treino para se a acurácia de validação não melhora por 5 épocas (6 nos modelos do zero), e o **melhor checkpoint pela validação** é restaurado antes do teste.
- **Ambiente:** Google Colab com GPU T4, PyTorch e torchvision.

### 2.6 Métricas

Acurácia, precisão, recall e F1 por classe, **F1 macro** (média simples entre as classes, mais justa com o desbalanceamento), matriz de confusão, número de parâmetros, tempo de treino e tamanho do modelo.

## 3. Resultados

### 3.1 Comparação entre os modelos (conjunto de teste, 2.324 imagens)

| Modelo | Pré-treino | Parâmetros (total / treináveis) | Épocas (melhor) | Tempo | Acurácia val. | Acurácia teste | F1 macro | Arquivo |
|---|---|---|---|---|---|---|---|---|
| **ResNet50** | Sim | 23.532.620 / 14.989.324 | 12 (12) | 16,7 min | 97,81% | **98,15%** | **0,9767** | 94,5 MB |
| ResNet18 | Sim | 11.182.668 / 8.399.884 | 29 (24) | 33,9 min | 96,60% | 96,99% | 0,9605 | 44,8 MB |
| ResNet18 do zero | Não | 11.182.668 / 11.182.668 | 40 (36) | 51,5 min | 88,17% | 90,36% | 0,8766 | 44,8 MB |
| CNN simples | Não | 392.460 / 392.460 | 40 (40) | 47,6 min | 82,40% | 82,57% | 0,7805 | 1,6 MB |

Os números completos estão em [`resultados/comparacao_modelos.csv`](resultados/comparacao_modelos.csv).

### 3.2 F1 por classe (teste)

| Classe | ResNet50 | ResNet18 | ResNet18 do zero | CNN simples |
|---|---|---|---|---|
| battery | 0,979 | 0,979 | 0,875 | 0,725 |
| biological | 0,987 | 0,986 | 0,875 | 0,848 |
| brown-glass | 0,973 | 0,956 | 0,905 | 0,859 |
| cardboard | 0,981 | 0,954 | 0,902 | 0,843 |
| clothes | 0,994 | 0,990 | 0,970 | 0,936 |
| green-glass | 0,995 | 0,989 | 0,947 | 0,914 |
| metal | 0,958 | 0,932 | 0,779 | 0,699 |
| paper | 0,972 | 0,960 | 0,902 | 0,800 |
| plastic | 0,961 | 0,918 | 0,816 | 0,583 |
| shoes | 0,977 | 0,970 | 0,872 | 0,760 |
| trash | 0,986 | 0,966 | 0,853 | 0,716 |
| white-glass | 0,961 | 0,926 | 0,821 | 0,682 |

Os relatórios completos (precisão, recall e F1) de cada modelo estão em [`resultados/`](resultados/).

### 3.3 Curvas de treino e matrizes de confusão

| Modelo | Curvas de acurácia e loss | Matriz de confusão |
|---|---|---|
| ResNet18 | ![](imagens/curvas_resnet18.png) | ![](imagens/matriz_resnet18.png) |
| ResNet18 do zero | ![](imagens/curvas_resnet18_do_zero.png) | ![](imagens/matriz_resnet18_do_zero.png) |
| ResNet50 | ![](imagens/curvas_resnet50.png) | ![](imagens/matriz_resnet50.png) |
| CNN simples | ![](imagens/curvas_cnn_simples.png) | ![](imagens/matriz_cnn_simples.png) |

### 3.4 Análise crítica

**1. O transfer learning é o fator mais importante.** A mesma ResNet18 passou de 90,36% (do zero) para 96,99% de acurácia (pré-treinada), ganho de cerca de 6,6 pontos, e o F1 macro subiu de 0,877 para 0,961. Os pesos da ImageNet já capturam bordas, texturas e formas úteis para distinguir materiais, e o treino partiu de uma base muito melhor, atingindo resultados superiores com menos épocas.

**2. A arquitetura maior ajuda, mas pouco.** A ResNet50 superou a ResNet18 pré-treinada em cerca de 1,2 ponto de acurácia (98,15% contra 96,99%) e 0,016 de F1 macro, com o dobro dos parâmetros e do tamanho do arquivo. Na prática, a ResNet18 já resolve bem o problema, e a ResNet50 só compensa quando a precisão máxima é prioridade. Como foi uma execução por modelo, a diferença entre os dois pré-treinados deve ser lida com cautela.

**3. Do zero, o desempenho cai bastante, mesmo com 40 épocas.** A ResNet18 do zero e a CNN simples chegaram a 90,4% e 82,6%. A CNN simples tem apenas 1,6 MB e 0,39 milhão de parâmetros, o que a torna a opção mais leve, mas com perda grande de qualidade, principalmente na classe plastic (F1 0,583).

**4. As classes mais difíceis são as mesmas em todos os modelos: plastic, metal e white-glass.** Esse padrão aparece até na ResNet50 (onde ainda são as classes de menor F1, embora acima de 0,95) e indica que a dificuldade está nas próprias imagens, e não só no modelo: plástico, metal e vidro podem ter aparência parecida (transparência, brilho e reflexos) e variam muito de forma. As matrizes de confusão confirmam que essas três classes se confundem **principalmente entre si**:

- ResNet18: 5 white-glass previstos como metal e 4 como plastic; 4 plastic previstos como white-glass e 3 como metal.
- ResNet50: os poucos erros dessas classes seguem o mesmo padrão (3 white-glass → metal, 3 plastic → metal, 2 plastic → white-glass, 2 metal → white-glass).
- Nos modelos do zero a confusão cresce e se espalha: na ResNet18 do zero, 12 white-glass viram plastic; na CNN simples, 16 white-glass viram plastic, e plastic também é confundido com trash (15) e paper (14).

Outro erro recorrente é entre **clothes e shoes** (9 roupas previstas como sapatos na ResNet18, 7 na ResNet50 e 35 sapatos previstos como roupas na CNN simples), provavelmente por serem objetos de tecido com cores e texturas parecidas.

**5. O desbalanceamento mascara parte dos problemas.** A classe clothes, a maior, tem F1 acima de 0,93 em todos os modelos e puxa a acurácia para cima. Por isso o F1 macro é a métrica mais informativa, e é nele que a diferença entre os modelos aparece com mais clareza.

**6. Tempo de treino.** O tempo por época ficou parecido entre os modelos (cerca de 1,2 a 1,4 min), mesmo com tamanhos muito diferentes, o que sugere que parte significativa do tempo é de carregamento e augmentation das imagens, e não só do cálculo da rede (hipótese não medida diretamente).

### 3.5 Limitações

- **Uma única execução e uma única semente por modelo.** Não há intervalo de confiança, e diferenças pequenas (como ResNet50 contra ResNet18) podem estar dentro da variação normal.
- **Treinos que não convergiram completamente.** ResNet50 (limitada a 12 épocas), ResNet18 do zero e CNN simples atingiram o limite de épocas com a validação ainda no melhor ponto ou próxima dele, então poderiam melhorar com mais treino. A comparação, portanto, é conservadora em relação a esses modelos.
- **Hiperparâmetros não otimizados por modelo.** Foi usada uma receita comum, sem busca sistemática (grid ou random search).
- **Dataset relativamente "limpo".** As imagens costumam ter um único objeto e fundo simples, bem diferente de lixo real misturado. O desempenho em fotos do mundo real tende a ser menor.
- **Só duplicatas exatas foram removidas.** Imagens quase idênticas (recortes ou versões redimensionadas) podem ter permanecido entre treino e teste e inflado levemente as métricas.

### 3.6 Conclusão

O melhor modelo foi a **ResNet50 com transfer learning (98,15% de acurácia e F1 macro de 0,977)**, mas a **ResNet18 pré-treinada (96,99%)** entrega quase o mesmo com metade do tamanho e seria a escolha equilibrada para uma aplicação prática. O principal aprendizado do experimento é que o **transfer learning vale mais do que aumentar a arquitetura**: a ResNet18 pré-treinada superou a ResNet18 do zero em mais de 6 pontos de acurácia.

Como trabalhos futuros: testar com fotos reais e fundos variados, treinar por mais épocas, tentar outras arquiteturas leves (como MobileNet e EfficientNet) e usar técnicas de explicabilidade (Grad-CAM) para entender os erros em plastic, metal e white-glass.

## 4. Como reproduzir

1. Abra o notebook [no Google Colab](https://colab.research.google.com/github/Ursineblock/Projeto-deep-learning/blob/main/classificacao_lixo_resnet18.ipynb) e ative a GPU (*Ambiente de execução → Alterar tipo de ambiente de execução → T4 GPU*).
2. Rode as células em ordem: instalação e download do dataset, dados e divisão, funções reutilizáveis e depois cada experimento (ResNet18, ResNet18 do zero, ResNet50, CNN simples).
3. A célula da tabela comparativa gera `comparacao_modelos.csv`; a última célula salva modelos, gráficos e relatórios no Google Drive.

**Dependências:** torch, torchvision, scikit-learn, pandas, matplotlib, seaborn, kagglehub.

Os pesos treinados (`.pth`) não estão no repositório por causa do tamanho; ficam na [pasta lixo_resultados do Google Drive](https://drive.google.com/drive/folders/1BgGRV8nv5ylvudB2AranGx1HVgT6p6Va?hl=pt-br) e na [release do GitHub](https://github.com/Ursineblock/Projeto-deep-learning/releases/latest) (veja [`modelos/`](modelos/)).

## 5. Demonstração interativa

### 5.1 Site (GitHub Pages)

**<https://ursineblock.github.io/Projeto-deep-learning/>**

Funciona no celular e no computador, sem instalar nada. Você escolhe ou tira uma foto e o modelo mostra as 5 classes mais prováveis. A rede roda **dentro do navegador**, com [onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/), então a foto não sai do aparelho. O modelo escolhido é baixado na primeira classificação (de 1,6 MB, a CNN simples, até 94 MB, a ResNet50) e depois fica em cache.

Como funciona: o workflow [`.github/workflows/pages.yml`](.github/workflows/pages.yml) baixa os pesos `.pth` da release mais recente, converte cada um para ONNX com [`site/exportar_onnx.py`](site/exportar_onnx.py) (conferindo se o ONNX dá a mesma resposta do PyTorch) e publica a pasta [`site/`](site/). O pré-processamento no navegador é o mesmo do teste no notebook: redimensiona para 224×224 e normaliza com a média e o desvio-padrão da ImageNet. A única diferença está no redimensionamento: o do navegador não é idêntico ao do PIL, então fotos grandes podem ter variações mínimas nas porcentagens.

**Para colocar no ar (uma vez só):**

1. *Settings → Pages → Build and deployment → Source:* escolha **GitHub Actions**.
2. Publique os pesos numa release, como explicado em [`modelos/`](modelos/). Isso dispara o workflow sozinho; em uns 3 minutos o site está no ar.

Se a release já existia antes do passo 1, rode o workflow à mão: *Actions → Site (GitHub Pages) → Run workflow*.

### 5.2 Gradio (Colab ou computador)

O arquivo [`app.py`](app.py) abre um site onde se envia uma foto (ou se usa a webcam) e cada modelo mostra as 5 classes mais prováveis, com a confiança de cada uma.

**No Colab (mais fácil):** abra [`demo_gradio.ipynb`](https://colab.research.google.com/github/Ursineblock/Projeto-deep-learning/blob/main/demo_gradio.ipynb) e use *Ambiente de execução → Executar tudo*. A última célula mostra um link público `https://....gradio.live`, que funciona em qualquer celular ou computador por até 72 horas, enquanto o Colab estiver aberto.

**No computador:**

```
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
python app.py --share    # também gera um link público
```

O app usa os pesos da pasta [`modelos/`](modelos/). Os que não estiverem lá são baixados automaticamente da release mais recente do repositório. Funciona melhor com um objeto por foto e fundo simples, como nas imagens do dataset.

## 6. Estrutura do repositório

```
├── README.md
├── classificacao_lixo_resnet18.ipynb   # código completo, com as saídas da execução
├── site/                               # site do GitHub Pages (HTML/JS + conversor para ONNX)
├── .github/workflows/pages.yml         # converte os modelos e publica o site
├── app.py                              # demonstração interativa (Gradio)
├── demo_gradio.ipynb                   # abre a demonstração no Colab com link público
├── requirements.txt                    # dependências do app
├── modelos/                            # pesos .pth (ou baixados da release)
├── imagens/                            # curvas de treino e matrizes de confusão
├── resultados/                         # comparacao_modelos.csv e relatórios por modelo
└── slides/                             # apresentação do trabalho (.pptx e .pdf)
```

## 7. Referências

- He, K.; Zhang, X.; Ren, S.; Sun, J. *Deep Residual Learning for Image Recognition*. CVPR, 2016.
- Deng, J. et al. *ImageNet: A Large-Scale Hierarchical Image Database*. CVPR, 2009.
- Dataset: *Garbage Classification (12 classes)*, Kaggle — <https://www.kaggle.com/datasets/mostafaabla/garbage-classification>
- Paszke, A. et al. *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS, 2019 (e a biblioteca torchvision).

## Licença

MIT — veja [LICENSE](LICENSE).
