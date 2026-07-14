# Classificação de Mamografias em Categorias BI-RADS

Trabalho da disciplina de Processamento e Análise de Imagens — PUC Minas.

Equipe: Daniel Valadares, Felipe Silva Faria.

## Descrição

Aplicação que classifica mamografias na incidência LMLO (Left
Mediolateral Oblique) em categorias BI-RADS, usando transfer learning com
DenseNet121 e InceptionV3. O trabalho compara duas arquiteturas, duas
granularidades de classificação (binária e quatro classes) e o efeito de uma
etapa de segmentação da mama no pré-processamento.

A aplicação cobre o fluxo completo: extração e organização do dataset,
pré-processamento, treinamento, avaliação e visualização das regiões de
interesse por Grad-CAM. Toda a lógica e os testes ficam em um único arquivo,
`main.py`, com interface gráfica em Tkinter.

## Dataset

O dataset LMLO agrupa mamografias em quatro classes BI-RADS:

| Origem (RAR)   | Classe     | Interpretação BI-RADS   |
| -------------- | ---------- | ----------------------- |
| D - left - MLO | BIRADS_I   | Negativo                |
| E - left - MLO | BIRADS_II  | Benigno                 |
| F - left - MLO | BIRADS_III | Provavelmente benigno   |
| G - left - MLO | BIRADS_IV  | Suspeito de malignidade |

Na classificação binária, as classes I e II são agrupadas como "não suspeito" e
III e IV como "suspeito".

Convenção de divisão treino/teste: imagens cujo número entre parênteses é
múltiplo de 4 vão para o conjunto de teste; as demais para treino.

As imagens do dataset e os pesos treinados (`.keras`) não estão versionados
neste repositório por questão de tamanho. Consulte a seção "Conteúdo do
repositório".

## Metodologia

Pipeline de processamento por imagem:

1. Normalização para 8 bits e aplicação de CLAHE para realce de contraste.
2. Segmentação opcional da mama por limiarização Multi-Otsu.
3. Aumento de dados por rotação (-20°, -10°, 0°, +10°, +20°).
4. Extração de características com DenseNet121 ou InceptionV3 pré-treinadas na
   ImageNet (transfer learning), seguidas de camadas densas de classificação.
5. Avaliação com acurácia, sensibilidade, especificidade, F1, AUC-ROC e matriz
   de confusão.
6. Grad-CAM sobre a última camada convolucional para inspeção das regiões que
   mais influenciam a predição.

Foram treinados oito modelos: duas arquiteturas × duas tarefas (2 e 4 classes)
× com e sem segmentação.

## Resultados

Métricas no conjunto de teste (arquivos em `resultados/`):

| Modelo                        | Acurácia | AUC-ROC |
| ----------------------------- | -------- | ------- |
| DenseNet121 · 2 classes · seg | 84,6%    | 0,939   |
| DenseNet121 · 2 classes · sem | 84,6%    | 0,934   |
| InceptionV3 · 2 classes · seg | 82,4%    | 0,928   |
| InceptionV3 · 2 classes · sem | 85,9%    | 0,942   |
| DenseNet121 · 4 classes · seg | 69,6%    | 0,889   |
| DenseNet121 · 4 classes · sem | 69,6%    | 0,913   |
| InceptionV3 · 4 classes · seg | 65,7%    | 0,882   |
| InceptionV3 · 4 classes · sem | 74,7%    | 0,918   |

Observações:

- O desempenho na tarefa binária (em torno de 82–86% de acurácia) é
  consistentemente superior ao da tarefa de quatro classes (66–75%), o que é
  esperado dado o maior número de classes e a sobreposição entre categorias
  BI-RADS adjacentes.
- A segmentação Multi-Otsu não trouxe ganho. No cenário binário os resultados
  ficaram iguais (DenseNet121) ou piores (InceptionV3), e no cenário de quatro
  classes a AUC-ROC caiu em ambas as arquiteturas. A conclusão prática é que,
  para este dataset e pipeline, treinar com a imagem sem segmentação é a opção
  preferível.

## Requisitos

- Python 3.10 ou superior (desenvolvido em 3.12).
- TensorFlow 2.13–2.15.
- 7-Zip instalado, apenas se for preparar o dataset a partir dos arquivos RAR
  originais.
- GPU com CUDA é opcional e acelera o treinamento.

O TensorFlow não está fixado em `requirements.txt` porque a build ideal depende
do hardware. Instale a variante adequada manualmente:

```
# CPU
pip install "tensorflow-cpu>=2.13,<2.16"

# GPU (CUDA)
pip install "tensorflow[and-cuda]>=2.13,<2.16"
```

## Instalação

```
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Execução

Interface gráfica:

```
python main.py
```

A interface tem cinco abas: preparação do dataset, visualização da segmentação,
treinamento, classificação de imagens individuais e consulta aos resultados.

Testes automatizados (85 testes em 19 classes de teste):

```
python main.py --test
# ou
python -m pytest main.py -v
```

## Conteúdo do repositório

```
main.py            Aplicação completa (GUI, pipeline e testes)
requirements.txt  Dependências (exceto TensorFlow)
run_app.bat       Atalho de execução no Windows
resultados/       Métricas dos 8 modelos em JSON
modelos/          Histórico e métricas de treino em JSON
documentacao/     Documentação do trabalho em PDF
```

Não versionados (excluídos via `.gitignore` por tamanho): o ambiente virtual
`venv/`, as pastas de dataset (`dataset_bruto/`, `dataset_org/`,
`dataset_organizado/`) e os pesos treinados (`modelos/*.keras`). Os JSONs de
métricas e histórico são mantidos para permitir consultar os resultados sem
retreinar.

## Limitações

- O dataset é de tamanho reduzido; os resultados servem para comparação entre as
  configurações testadas, não como validação clínica.
- Não há divisão de validação separada além do split treino/teste descrito.
- A ferramenta é acadêmica e não deve ser usada para diagnóstico.
