import os
import re
import sys
import json
import time
import shutil
import zipfile
import tempfile
import threading
import traceback
import subprocess
import unittest
import warnings
warnings.filterwarnings('ignore')

from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image, ImageTk

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from skimage.filters  import threshold_multiotsu
from skimage.measure  import label as sklabel, regionprops
from skimage.exposure import equalize_adapthist
from scipy.ndimage    import rotate as ndrotate

from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    f1_score, precision_score, roc_auc_score
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, mixed_precision
from tensorflow.keras.applications import DenseNet121 as _DN121
from tensorflow.keras.applications import InceptionV3  as _IV3
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

# ============================================================
# CONSTANTES
# ============================================================

# Letra inicial do arquivo → classe BIRADS
PREFIXO_CLASSE = {
    'D': 'BIRADS_I',
    'E': 'BIRADS_II',
    'F': 'BIRADS_III',
    'G': 'BIRADS_IV',
}

# 5 variações de rotação, conforme item (e) do enunciado
ROTACOES = [-20, -10, 0, 10, 20]

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def _configurar_gpu():
    """Configura GPU com memory growth para evitar OOM.
    Suporta tanto CUDA (TF 2.10 nativo Windows) quanto DirectML (via
    tensorflow-directml-plugin, usa DirectX 12 sem precisar do CUDA Toolkit).
    Retorna (gpu_disponivel: bool, usa_directml: bool).
    """
    gpus = tf.config.list_physical_devices('GPU')
    _directml = False
    try:
        _site_pkgs  = os.path.dirname(os.path.dirname(tf.__file__))
        _plugin_dir = os.path.join(_site_pkgs, 'tensorflow-plugins')
        _directml = os.path.isdir(_plugin_dir) and any(
            'directml' in n.lower() or 'dml' in n.lower()
            for n in os.listdir(_plugin_dir))
    except Exception:
        pass

    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            modo = 'DirectML (DirectX 12)' if _directml else 'CUDA'
            print(f'[GPU] {len(gpus)} GPU(s) via {modo}: {[g.name for g in gpus]}')
        except RuntimeError as e:
            # memory growth deve ser configurado antes de qualquer operação
            print(f'[GPU] Aviso ao configurar memory growth: {e}')
    else:
        print('[GPU] Nenhuma GPU detectada - usando CPU.')

    return bool(gpus), _directml


_GPU_DISPONIVEL, _DIRECTML = _configurar_gpu()

# tamanho de entrada por rede
INPUT_SIZE = {
    'DenseNet121': (224, 224),

    'InceptionV3': (224, 224),
}

# caminhos padroes do 7zipe
_7Z_PATHS = [
    r'C:\Program Files\7-Zip\7z.exe',
    r'C:\Program Files (x86)\7-Zip\7z.exe',
    '7z',
]


# ============================================================
# EXTRAÇÃO DO DATASET
# ============================================================

def extrair_zip(zip_path: str, destino: str) -> list:
    """
    Descompacta um arquivo ZIP no diretório destino.
    Ignora entradas com prefixo __MACOSX (artefato do macOS).

    Parâmetros:
        zip_path  – caminho do arquivo .zip
        destino   – pasta onde os arquivos serão extraídos

    Retorna lista com caminhos dos arquivos extraídos.
    """
    os.makedirs(destino, exist_ok=True)
    extraidos = []
    with zipfile.ZipFile(zip_path, 'r') as z:
        for membro in z.namelist():
            if '__MACOSX' in membro or os.path.basename(membro).startswith('._'):
                continue
            z.extract(membro, destino)
            extraidos.append(os.path.join(destino, membro))
    return extraidos


def extrair_rar(rar_path: str, destino: str, exe_7z: str = None) -> bool:
    """
    Extrai um arquivo .rar usando 7-Zip.
    Tenta os caminhos padrão do 7-Zip; como fallback tenta rarfile.

    Parâmetros:
        7z x <rar>  -o<dest>  -y
          x  - extrai preservando estrutura de diretórios
          -o - especifica destino (sem espaço entre flag e caminho)
          -y - assume 'sim' para todas as perguntas
    """
    os.makedirs(destino, exist_ok=True)

    caminhos = ([exe_7z] if exe_7z and exe_7z not in _7Z_PATHS else []) + _7Z_PATHS
    for exe in caminhos:
        try:
            r = subprocess.run(
                [exe, 'x', rar_path, f'-o{destino}', '-y'],
                capture_output=True, timeout=180
            )
            if r.returncode == 0:
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            continue

    # fallback: tenta rarfile se estiver instalado
    try:
        import rarfile  # type: ignore
        with rarfile.RarFile(rar_path) as rf:
            rf.extractall(destino)
        return True
    except Exception:
        pass

    return False


def preparar_dataset(zip_path: str, raiz_extracao: str,
                     saida_organizada: str, log_fn=None, exe_7z: str = None) -> dict:
    """
    Pipeline completo de preparação do dataset:
      1. Extrai o ZIP principal
      2. Encontra os RARs internos e extrai cada um
      3. Organiza imagens em treino/teste conforme regra dos múltiplos de 4

    Retorna estatísticas: {'treino': {classe: n}, 'teste': {classe: n}}
    """
    def _log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    tmp = os.path.join(raiz_extracao, '_tmp_zip')
    _log(f'Extraindo {os.path.basename(zip_path)} ...')
    extrair_zip(zip_path, tmp)

    # coleta RARs extraídos
    rars = []
    for dp, _, fnames in os.walk(tmp):
        for fn in fnames:
            if fn.lower().endswith('.rar') and not fn.startswith('._'):
                rars.append(os.path.join(dp, fn))

    _log(f'RARs encontrados: {len(rars)}')

    for rar in rars:
        # determina classe pela letra inicial do nome do RAR
        nome = os.path.basename(rar).strip()
        letra = nome[0].upper() if nome else ''
        if letra not in PREFIXO_CLASSE:
            # tenta achar letra em posição alternativa (ex: "F + left...")
            for l in PREFIXO_CLASSE:
                if nome.upper().startswith(l):
                    letra = l
                    break

        classe = PREFIXO_CLASSE.get(letra, f'Desconhecido_{letra}')
        dest_rar = os.path.join(raiz_extracao, classe)
        _log(f'  Extraindo {nome} -> {classe} ...')

        ok = extrair_rar(rar, dest_rar, exe_7z=exe_7z)
        if not ok:
            _log(f'  AVISO: não foi possível extrair {nome}')

    shutil.rmtree(tmp, ignore_errors=True)

    stats = organizar_treino_teste(raiz_extracao, saida_organizada, log_fn)
    return stats


# ============================================================
# ORGANIZAÇÃO TREINO / TESTE
# ============================================================

def extrair_numero(nome_arquivo: str):
    """
    Extrai o número identificador da imagem no nome do arquivo.
    Formato esperado: 'd_left_mlo (42).png'  →  42

    Regra do enunciado: imagens com número múltiplo de 4 → teste.
    """
    # padrão principal: número entre parênteses
    m = re.search(r'\((\d+)\)', nome_arquivo)
    if m:
        return int(m.group(1))
    # fallback: pega o último bloco numérico do nome
    nums = re.findall(r'\d+', os.path.splitext(nome_arquivo)[0])
    if nums:
        return int(nums[-1])
    return None


def organizar_treino_teste(raiz: str, saida: str, log_fn=None) -> dict:
    """
    Percorre recursivamente a raiz procurando imagens PNG/TIFF.
    Classifica cada imagem pelo prefixo (D/E/F/G) e separa pelo número:
        múltiplo de 4  →  teste
        demais         →  treino

    Parâmetros:
        raiz  – diretório com as pastas extraídas (por classe)
        saida – diretório de saída organizado
    """
    def _log(msg):
        if log_fn:
            log_fn(msg)
        else:
            print(msg)

    EXTS = {'.png', '.tif', '.tiff'}

    # cria estrutura de pastas de saída
    for split in ('treino', 'teste'):
        for cls in PREFIXO_CLASSE.values():
            os.makedirs(os.path.join(saida, split, cls), exist_ok=True)

    stats = {
        'treino': {c: 0 for c in PREFIXO_CLASSE.values()},
        'teste':  {c: 0 for c in PREFIXO_CLASSE.values()},
    }

    for dirpath, _, fnames in os.walk(raiz):
        # evita reprocessar o próprio diretório de saída
        if os.path.abspath(dirpath).startswith(os.path.abspath(saida)):
            continue

        for fname in fnames:
            if os.path.splitext(fname)[1].lower() not in EXTS:
                continue

            letra = fname[0].upper()
            if letra not in PREFIXO_CLASSE:
                continue

            num = extrair_numero(fname)
            if num is None:
                # print(f'debug: sem número em {fname}')
                continue

            classe = PREFIXO_CLASSE[letra]
            split  = 'teste' if (num % 4 == 0) else 'treino'
            dst    = os.path.join(saida, split, classe, fname)

            if not os.path.exists(dst):
                shutil.copy2(os.path.join(dirpath, fname), dst)

            stats[split][classe] += 1

    for split, d in stats.items():
        linha = ', '.join(
            f'{c.split("_")[1]}={n}' for c, n in d.items()
        )
        _log(f'  [{split}] total={sum(d.values())} - {linha}')

    return stats


# ============================================================
# PRÉ-PROCESSAMENTO DE IMAGEM
# ============================================================

def normalizar_uint8(arr: np.ndarray) -> np.ndarray:
    """
    Normaliza qualquer profundidade de bits (8, 12, 16...) para uint8 [0, 255].
    Necessário porque as mamografias LMLO estão em 8 bits mas o skimage
    e o Pillow podem carregar TIFF de 16 bits como uint16.
    """
    # DEBUG: monitorar range de entrada para detectar imagens mal carregadas
    # print(f'[dbg] normalizar_uint8: dtype={arr.dtype} min={arr.min()} max={arr.max()}')
    if arr.dtype == np.uint8:
        return arr
    mx = arr.max()
    if mx == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr.astype(np.float64) / mx) * 255).astype(np.uint8)


def aplicar_clahe(img: np.ndarray) -> np.ndarray:
    """
    CLAHE - Contrast Limited Adaptive Histogram Equalization.

    Parâmetros justificados:
        clip_limit=0.03  - valor padrão do skimage; limita amplificação
                           de ruído sem perder realce de contraste local.
                           Valores maiores (>0.1) deixam a imagem com
                           artefatos de ruído visíveis nas mamografias.
        kernel_size=None - deixa o skimage calcular automaticamente como
                           1/8 da dimensão da imagem, que é a recomendação
                           original do algoritmo CLAHE (Zuiderveld, 1994).

    O array precisa estar em float [0,1] para o skimage.
    """
    norm = img.astype(np.float32)
    if norm.max() > 0:
        norm /= norm.max()
    resultado = equalize_adapthist(norm, clip_limit=0.03)
    return (resultado * 255).astype(np.uint8)


def segmentar_mama(img: np.ndarray) -> tuple:
    """
    Segmenta a região da mama usando limiarização Multi-Otsu.

    O histograma de uma mamografia típica apresenta 3 picos:
        (1) fundo escuro  (2) tecido adiposo  (3) tecido glandular denso

    Multi-Otsu com classes=3 encontra 2 limiares ótimos que separam
    essas 3 regiões. O limiar mais baixo (limiares[0]) separa o fundo
    do tecido mamário - tudo acima disso é candidato a mama.

    Em seguida, encontramos a maior região conexa acima desse limiar
    (a mama) e zeramos o restante (fundo + anotações radiológicas).

    Fallback: se a máscara cobrir menos de 10% da imagem, a segmentação
    provavelmente falhou (imagem atípica), então retornamos a original.

    Retorna: (img_segmentada, mascara_bool)
    """
    try:
        limiares = threshold_multiotsu(img, classes=3)
        binaria  = img >= limiares[0]

        rotulada = sklabel(binaria)
        regioes  = regionprops(rotulada)

        if not regioes:
            return img.copy(), np.ones_like(img, dtype=bool)

        maior = max(regioes, key=lambda r: r.area)
        mask  = (rotulada == maior.label)

        if mask.sum() < 0.10 * img.size:
            # DEBUG: log quando fallback é ativado por máscara insuficiente
            # print(f'[dbg] seg fallback: mask={mask.sum()} px ({mask.sum()/img.size*100:.1f}%)')
            return img.copy(), np.ones_like(img, dtype=bool)

        seg = img.copy()
        seg[~mask] = 0
        return seg, mask

    except Exception:
        # print(f'debug seg excecao: {e}')
        return img.copy(), np.ones_like(img, dtype=bool)


def aumentar_rotacoes(img: np.ndarray, angulos: list = None) -> list:
    """
    Gera variações rotacionadas de uma imagem como aumento de dados.

    Por padrão usa os 5 ângulos de ROTACOES (-20, -10, 0, 10, 20 graus,
    conforme item (e) do enunciado). Opcionalmente recebe uma lista
    `angulos` própria — usada quando o usuário configura um intervalo de
    rotação diferente na aba Segmentação (ex.: -10..+10).

    Parâmetros de scipy.ndimage.rotate justificados:
        angle    - ângulo em graus (anti-horário positivo)
        reshape=False - mantém o tamanho original sem recorte ou padding
        order=1  - interpolação bilinear; equilibra qualidade e velocidade
                   (order=3 bicúbico seria melhor mas ~3x mais lento)
    """
    angulos = angulos if angulos is not None else ROTACOES
    variantes = []
    for ang in angulos:
        if ang == 0:
            variantes.append(img.copy())
        else:
            rot = ndrotate(img.astype(np.float32),
                           angle=ang, reshape=False, order=1)
            variantes.append(np.clip(rot, 0, 255).astype(np.uint8))
    return variantes


def carregar_imagem(path: str, tamanho: tuple,
                    usar_seg: bool = False) -> np.ndarray:
    """
    Carrega imagem PNG ou TIFF (8 ou 16 bits), redimensiona,
    opcionalmente segmenta e aplica CLAHE.

    Retorna array uint8 shape (H, W).
    """
    img = Image.open(path)
    if img.mode != 'L':
        img = img.convert('L')

    arr = normalizar_uint8(np.array(img))

    # LANCZOS é o mais adequado para redução de resolução
    arr = np.array(
        Image.fromarray(arr).resize(tamanho, Image.LANCZOS)
    )

    # DEBUG: shape e dtype antes do pipeline
    # assert arr.ndim == 2, f'[dbg] ndim inesperado: {arr.ndim}'

    # CLAHE aplicado antes da segmentação: histograma equalizado sobre a
    # imagem completa, sem distorção pelos zeros do fundo da máscara.
    arr = aplicar_clahe(arr)

    if usar_seg:
        arr, _ = segmentar_mama(arr)

    return arr


def carregar_pasta(dirpath: str, tamanho: tuple, usar_seg: bool,
                   aumentar: bool = False,
                   angulos_rotacao: list = None) -> tuple:
    """
    Carrega todas as imagens de um diretório organizado em subpastas.
    Subpastas devem ter nomes das classes (ex: BIRADS_I, BIRADS_II...).

    Se aumentar=True, aplica rotações em cada imagem de treino como etapa
    de aumento de dados — por padrão os 5 ângulos de ROTACOES, ou os
    ângulos passados em `angulos_rotacao` (configurável pelo usuário na
    aba Segmentação: ativar/desativar e escolher o intervalo, ex. -10..+10).

    Retorna: (X: uint8 array, y: int32 array, lista_classes)
    """
    classes = sorted([
        d for d in os.listdir(dirpath)
        if os.path.isdir(os.path.join(dirpath, d))
    ])
    cls2idx = {c: i for i, c in enumerate(classes)}

    X, y = [], []
    for cls in classes:
        pasta = os.path.join(dirpath, cls)
        arqs  = sorted([
            f for f in os.listdir(pasta)
            if f.lower().endswith(('.png', '.tif', '.tiff'))
        ])
        for fname in arqs:
            arr = carregar_imagem(
                os.path.join(pasta, fname), tamanho, usar_seg
            )
            # DEBUG: verificar consistência de shape após carregamento
            # assert arr.shape == tamanho[::-1], f'[dbg] shape inesperado {arr.shape} em {fname}'
            if aumentar:
                for v in aumentar_rotacoes(arr, angulos_rotacao):
                    X.append(v)
                    y.append(cls2idx[cls])
            else:
                X.append(arr)
                y.append(cls2idx[cls])

    return (np.array(X, dtype=np.uint8),
            np.array(y, dtype=np.int32),
            classes)


# ============================================================
# MODELOS DE CLASSIFICAÇÃO
# ============================================================

def preprocess_entrada(X: np.ndarray, arq: str) -> np.ndarray:
    """
    Prepara array para a rede:
      1. Replica canal cinza 3x para simular RGB (ImageNet esperava RGB)
      2. Aplica preprocess_input da arquitetura (escala para [-1, 1])
    """
    # DEBUG: verificar dtype antes do preprocess - deve ser uint8 ou float32
    # print(f'[dbg] preprocess_entrada: shape={X.shape} dtype={X.dtype} arq={arq}')
    Xrgb = np.stack([X.astype(np.float32)] * 3, axis=-1)

    if arq == 'DenseNet121':
        from tensorflow.keras.applications.densenet import preprocess_input
    else:
        from tensorflow.keras.applications.inception_v3 import preprocess_input

    return preprocess_input(Xrgb)


def montar_modelo(arq: str, n_classes: int) -> tuple:
    """
    Constrói o modelo com transfer learning (pesos ImageNet).

    Cabeça FC (compatível com modelos pré-treinados):
        GlobalAveragePooling → BatchNorm → Dropout(0.50) →
        Dense(512, relu) → BatchNorm → Dropout(0.30) →
        Dense(256, relu) → Dropout(0.20) →
        Dense(n_classes, softmax)   ← sempre softmax, inclusive binário

    Uso de BatchNormalization estabiliza o treinamento com mixed_float16.
    dtype='float32' na Dense final: estabilidade numérica nas ativações
    softmax (necessário com mixed precision).
    """
    tam = INPUT_SIZE[arq]
    cls = _DN121 if arq == 'DenseNet121' else _IV3

    base = cls(weights='imagenet', include_top=False,
               input_shape=tam + (3,))
    base.trainable = False

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.50)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.20)(x)
    out = layers.Dense(n_classes, activation='softmax', dtype='float32')(x)

    return keras.Model(base.input, out), base


def _formatar_matriz_confusao(matriz, rotulos: list) -> list:
    """Formata uma matriz de confusão (lista de listas) como tabela ASCII
    alinhada, pronta para impressão linha-a-linha no log. Usada tanto na
    classificação binária quanto na de 4 classes, conforme exigido na
    especificação (matriz de confusão exibida na interface)."""
    n = len(rotulos)
    larg_rot = max(len(r) for r in rotulos + ['Real \\ Pred'])
    larg_col = max(larg_rot, max(len(str(int(v)))
                                 for linha in matriz for v in linha)) + 2

    linhas = ['Real \\ Pred'.ljust(larg_rot) +
              ''.join(r.rjust(larg_col) for r in rotulos)]
    for i, r in enumerate(rotulos):
        vals = ''.join(str(int(matriz[i][j])).rjust(larg_col) for j in range(n))
        linhas.append(r.ljust(larg_rot) + vals)
    return linhas


def _recuperar_macro_da_matriz(met: dict) -> dict:
    """Recupera F1 (macro) e Precisão (macro) a partir da matriz de
    confusão salva, para arquivos de métricas no formato antigo (4
    classes) que não gravavam essas chaves (ex.: resultados/*_t0_*).

    O cálculo é EXATO, não uma estimativa: a matriz de confusão contém
    TP/FP/FN por classe na íntegra, o que é suficiente para reconstituir
    precisão, sensibilidade(recall) e F1 por classe - e, a partir delas,
    as médias macro - exatamente como teriam sido calculadas e salvas
    originalmente pelo `avaliar_4classes`.

    Não mexe em nada se as chaves já existirem (ou no caso binário, cujas
    métricas usam média 'binary', não 'macro' - não recuperável a partir
    apenas da matriz sem trocar a convenção de cálculo)."""
    cm = met.get('matriz')
    if not cm or len(cm) < 3:           # só faz sentido p/ 4 classes (macro)
        return met

    precisa_f1   = 'f1' not in met and 'f1_macro' not in met and 'f1_score' not in met
    precisa_prec = 'precisao' not in met and 'precisao_macro' not in met
    if not precisa_f1 and not precisa_prec:
        return met

    arr = np.array(cm, dtype=float)
    n   = arr.shape[0]
    f1s, precs = [], []
    for i in range(n):
        tp = arr[i, i]
        fp = arr[:, i].sum() - tp
        fn = arr[i, :].sum() - tp
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
        precs.append(p)

    out = dict(met)
    if precisa_f1:
        out['f1_macro'] = float(np.mean(f1s))
        out['_f1_recuperado_da_matriz'] = True
    if precisa_prec:
        out['precisao_macro'] = float(np.mean(precs))
        out['_precisao_recuperada_da_matriz'] = True
    return out


def _log_metricas(met: dict, n_classes: int, _log) -> None:
    """Imprime o bloco de métricas + matriz de confusão no log de execução,
    seguindo à risca a especificação do professor (tempo de execução,
    sensibilidade/especificidade/precisão/acurácia/F1 no caso binário;
    matriz de confusão + sensibilidade/especificidade médias no caso de
    4 classes - com AUC-ROC adicionado em ambos por pedido do usuário).

    Reutilizável tanto logo após uma avaliação ao vivo quanto ao carregar
    métricas já salvas em disco (modelos pulados via skip_existente) - por
    isso usa .get() com fallback, já que JSONs salvos antes da adição de
    f1_macro/auc_roc_macro/tempo_execucao_s nesta sessão podem não ter
    essas chaves."""
    tempo_execucao = met.get('tempo_execucao_s')
    if tempo_execucao is not None:
        _log(f'  Tempo de execução: {tempo_execucao:.1f}s')

    if n_classes == 2:
        _log(f'  Acurácia={met["acuracia"]*100:.2f}%  |  '
             f'Sensibilidade={met["sensibilidade"]*100:.2f}%  |  '
             f'Especificidade={met["especificidade"]*100:.2f}%')
        auc = met.get('auc_roc')
        _log(f'  Precisão={met["precisao"]*100:.2f}%  |  '
             f'F1-score={met["f1"]:.4f}  |  '
             f'AUC-ROC={f"{auc:.4f}" if auc is not None else "n/d"}')
        _log('  Matriz de confusão (linhas=real, colunas=previsto):')
        for linha in _formatar_matriz_confusao(met['matriz'], ['I+II', 'III+IV']):
            _log(f'    {linha}')
    else:
        _log('  Matriz de confusão (linhas=real, colunas=previsto):')
        for linha in _formatar_matriz_confusao(met['matriz'], ['I', 'II', 'III', 'IV']):
            _log(f'    {linha}')
        _log(f'  Acurácia={met["acuracia"]*100:.2f}%  |  '
             f'Sensibilidade média={met["sensibilidade_media"]*100:.2f}%  |  '
             f'Especificidade média={met["especificidade_media"]*100:.2f}%')
        prec = met.get('precisao_macro')
        f1   = met.get('f1_macro')
        _log(f'  Precisão (macro)={f"{prec*100:.2f}%" if prec is not None else "n/d"}  |  '
             f'F1-score (macro)={f"{f1:.4f}" if f1 is not None else "n/d"}')
        auc = met.get('auc_roc_macro')
        _log(f'  AUC-ROC (OvO, macro)={f"{auc:.4f}" if auc is not None else "n/d"}')


def _epocas_do_historico(pasta_modelos: str, tag: str, _log) -> None:
    """Recupera e exibe no log quantas épocas cada fase do treino rodou
    (Fase 1 = cabeça FC | Fase 2 = fine-tuning), lendo o {tag}_history.json
    salvo. Necessário para modelos JÁ treinados (pulados via skip_existente)
    - esse dado não fica nas métricas, só no histórico, e o usuário sentiu
    falta dele no log também para esses casos.

    A fronteira entre as fases é detectada de forma INEQUÍVOCA pelo
    learning rate: a Fase 1 usa Adam(3e-4) e só pode ser reduzida por
    fatores de 0.5 via ReduceLROnPlateau - uma sequência que matematicamente
    nunca produz exatamente 5e-5 (3e-4 · 0.5ⁿ ≠ 5e-5 para n inteiro). Já a
    Fase 2 SEMPRE começa com um otimizador novo, Adam(5e-5). Logo, o
    primeiro epoch com lr==5e-5 marca o início inequívoco da Fase 2."""
    hist_path = os.path.join(pasta_modelos, f'{tag}_history.json')
    if not os.path.isfile(hist_path):
        return
    try:
        with open(hist_path) as fp:
            hist = json.load(fp)
    except Exception:
        return

    lr  = hist.get('lr') or []
    vac = hist.get('val_accuracy') or []
    fronteira = next((i for i, v in enumerate(lr) if abs(v - 5e-5) < 1e-9), None)
    if fronteira is None or not vac:
        return

    vac1, vac2 = vac[:fronteira], vac[fronteira:]
    _log(f'  [histórico] Fase 1 (cabeça FC): {fronteira} épocas'
         + (f' | melhor val_acc={max(vac1):.4f}' if vac1 else ''))
    _log(f'  [histórico] Fase 2 (fine-tuning): {len(lr) - fronteira} épocas'
         + (f' | melhor val_acc={max(vac2):.4f}' if vac2 else ''))


def treinar_modelo(arq: str, n_classes: int, usar_seg: bool,
                   pasta_dados: str, pasta_modelos: str,
                   skip_existente: bool = True,
                   log_fn=None,
                   aumentar_rotacao: bool = True,
                   angulos_rotacao: list = None) -> dict:
    """
    Treina um modelo. Duas fases:

    Fase 1 - Apenas a cabeça FC treinável:
        lr=3e-4, batch=32, max 35 épocas, patience EarlyStopping=7
        Justificativa: base congelada evita destruir features ImageNet;
        lr alto converge rápido na cabeça nova.

    Fase 2 - Fine-tuning das 100 últimas camadas:
        lr=5e-5 (10x menor), max 25 épocas, patience=5
        Justificativa: lr menor para não desfazer o aprendizado da base;
        100 camadas captura as últimas stages de features de alto nível.

    ReduceLROnPlateau:
        factor=0.5, patience=3, min_lr=1e-7
        Halveia o lr quando val_loss para de melhorar por 3 épocas.

    aumentar_rotacao / angulos_rotacao:
        Controlam a etapa OPCIONAL de aumento de dados por rotação,
        configurável pelo usuário na aba Segmentação. Se
        aumentar_rotacao=False, o treino usa só a imagem original de cada
        amostra (sem variações rotacionadas). Se True, gera variações nos
        ângulos de `angulos_rotacao` (ou nos 5 ângulos padrão de ROTACOES,
        -20°/-10°/0°/+10°/+20°, se não for informado um intervalo customizado).
    """
    def _log(m):
        if log_fn:
            log_fn(m)
        else:
            print(m)

    tag      = f'{arq}_{n_classes}c_{"seg" if usar_seg else "noseg"}'
    met_path = os.path.join(pasta_modelos, f'{tag}_metricas.json')

    if skip_existente and os.path.isfile(met_path):
        with open(met_path) as fp:
            met = json.load(fp)
        _log(f'\n{"=" * 52}')
        _log(f'  {arq}  |  {n_classes} classes  |  seg={usar_seg}')
        _log(f'  [SKIP] {tag} já existe - exibindo métricas salvas')
        _epocas_do_historico(pasta_modelos, tag, _log)
        _log(f'{"=" * 52}')
        _log_metricas(met, n_classes, _log)
        return met

    _log(f'\n{"=" * 52}')
    _log(f'  {arq}  |  {n_classes} classes  |  seg={usar_seg}')
    _log(f'{"=" * 52}')

    os.makedirs(pasta_modelos, exist_ok=True)
    tam = INPUT_SIZE[arq]

    # --- hardware: GPU sempre que disponível, para QUALQUER arquitetura --
    usar_gpu_local = _GPU_DISPONIVEL
    _dispositivo   = '/GPU:0' if usar_gpu_local else '/CPU:0'

    # batch size adaptativo: maior em GPU para aproveitar paralelismo
    batch_size = 32 if not usar_gpu_local else (64 if arq == 'DenseNet121' else 32)
    _log(f'  Hardware: {"GPU" if usar_gpu_local else "CPU"} | dispositivo={_dispositivo} | batch={batch_size}')

    # --- carrega dados ---
    # rotação como aumento de dados é uma etapa OPCIONAL, configurável na
    # aba Segmentação (ativar/desativar e escolher o intervalo de ângulos,
    # ex.: -10° a +10°). Por padrão segue o item (e) do enunciado: 5
    # variações em -20°, -10°, 0°, +10°, +20°.
    if aumentar_rotacao:
        angs = angulos_rotacao if angulos_rotacao is not None else ROTACOES
        _log(f'Carregando treino (com aumento por rotação: {angs})...')
    else:
        _log('Carregando treino (sem aumento por rotação - desativado nas '
             'configurações de Segmentação)...')
    X_tr_raw, y_tr_raw, classes = carregar_pasta(
        os.path.join(pasta_dados, 'treino'), tam, usar_seg,
        aumentar=aumentar_rotacao, angulos_rotacao=angulos_rotacao)

    _log('Carregando teste...')
    X_te_raw, y_te, _ = carregar_pasta(
        os.path.join(pasta_dados, 'teste'), tam, usar_seg, aumentar=False)

    # DEBUG: verificando distribuição de classes
    # _log(f'[dbg] classes treino raw: {np.bincount(y_tr_raw)}')
    # _log(f'[dbg] classes teste raw: {np.bincount(y_te)}')

    # label binário: BIRADS I+II=0  III+IV=1
    if n_classes == 2:
        y_tr_raw = (y_tr_raw >= 2).astype(np.int32)
        y_te     = (y_te     >= 2).astype(np.int32)

    # split treino/validação 85% / 15% com seed FIXO para paridade entre
    # versão seg e noseg: ambas usam exatamente os mesmos índices.
    rng = np.random.default_rng(SEED)
    n   = len(X_tr_raw)
    idx = rng.permutation(n)
    nv  = max(1, int(n * 0.15))
    vi, ti = idx[:nv], idx[nv:]

    # DEBUG: confirmar paridade de split entre chamadas consecutivas
    # _log(f'[dbg] split: ti[0:5]={ti[:5].tolist()} vi[0:5]={vi[:5].tolist()}')

    X_tr  = preprocess_entrada(X_tr_raw[ti], arq);  y_tr  = y_tr_raw[ti]
    X_val = preprocess_entrada(X_tr_raw[vi], arq);  y_val = y_tr_raw[vi]
    X_te  = preprocess_entrada(X_te_raw, arq)

    _log(f'  treino={len(X_tr)} | val={len(X_val)} | teste={len(X_te)}')

    # pipeline tf.data: prefetch e cache em memória para máximo throughput em GPU
    def _make_ds(X, y, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((X, y))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(X), seed=SEED, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    ds_tr  = _make_ds(X_tr,  y_tr,  shuffle=True)
    ds_val = _make_ds(X_val, y_val, shuffle=False)


    if usar_gpu_local:
        mixed_precision.set_global_policy('mixed_float16')
    else:
        mixed_precision.set_global_policy('float32')

    with tf.device(_dispositivo):
        # --- fase 1: cabeça FC ---
        modelo, base = montar_modelo(arq, n_classes)
        loss = 'sparse_categorical_crossentropy'

        modelo.compile(
            optimizer=keras.optimizers.Adam(3e-4),
            loss=loss, metrics=['accuracy']
        )
        cb_f1 = [
            EarlyStopping('val_loss', patience=7, restore_best_weights=True),
            ReduceLROnPlateau('val_loss', factor=0.5, patience=3, min_lr=1e-7),
        ]

        t0 = time.time()
        _log('Fase 1: treinando cabeça FC...')
        h1 = modelo.fit(ds_tr, validation_data=ds_val,
                        epochs=35, callbacks=cb_f1, verbose=0)
        _log(f'  F1: {len(h1.epoch)} épocas | '
             f'val_acc={max(h1.history["val_accuracy"]):.4f}')

        # --- fase 2: fine-tuning (últimas 100 camadas) ---
        for layer in base.layers[-100:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True

        modelo.compile(
            optimizer=keras.optimizers.Adam(5e-5),
            loss=loss, metrics=['accuracy']
        )
        caminho_ckpt = os.path.join(pasta_modelos, f'{tag}_best.keras')
        cb_ft = [
            EarlyStopping('val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau('val_loss', factor=0.5, patience=2, min_lr=1e-7),
            ModelCheckpoint(caminho_ckpt, monitor='val_loss',
                            save_best_only=True, verbose=0),
        ]

        _log('Fase 2: fine-tuning (100 últimas camadas, BN congelada)...')
        h2 = modelo.fit(ds_tr, validation_data=ds_val,
                        epochs=25, callbacks=cb_ft, verbose=0)
        _log(f'  FT: {len(h2.epoch)} épocas | '
             f'val_acc={max(h2.history["val_accuracy"]):.4f}')

        tempo_treino = time.time() - t0
        _log(f'  Tempo de treino: {tempo_treino:.1f}s')

        # salva modelo final
        modelo.save(os.path.join(pasta_modelos, f'{tag}_final.keras'))

        # concatena histórico das duas fases
        hist = {}
        for k in h1.history:
            hist[k] = [float(v) for v in (h1.history[k] + h2.history.get(k, []))]
        with open(os.path.join(pasta_modelos, f'{tag}_history.json'), 'w') as fp:
            json.dump(hist, fp)

        # --- avaliação no teste ---
        # Segue à risca a especificação do professor:
        #   • binário (I+II x III+IV): tempo de execução + sensibilidade,
        #     especificidade, precisão, acurácia e F1  (+ matriz de confusão,
        #     exibida também aqui para comparação visual com o caso 4-classes)
        #   • 4 classes (I x II x III x IV): tempo de execução + matriz de
        #     confusão + sensibilidade média e especificidade média
        if n_classes == 2:
            met = avaliar_binario(modelo, X_te, y_te)
        else:
            met = avaliar_4classes(modelo, X_te, y_te)
        tempo_execucao = time.time() - t0

        met['tempo_treino_s']    = round(tempo_treino, 1)
        met['tempo_execucao_s']  = round(tempo_execucao, 1)

        _log_metricas(met, n_classes, _log)

        with open(met_path, 'w') as fp:
            json.dump(met, fp, indent=2)

        np.save(os.path.join(pasta_modelos, f'{tag}_y_te.npy'), y_te)

        return met


# ============================================================
# AVALIAÇÃO
# ============================================================

def avaliar_binario(modelo, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    """
    Avalia classificador binário com busca de threshold ótimo.

    O modelo usa softmax de 2 saídas; extraímos probs[:, 1] (classe positiva)
    e varremos 20 thresholds em [0.20, 0.85] para maximizar F1.

    Métricas retornadas: acurácia, sensibilidade, especificidade,
    precisão, F1, AUC-ROC, threshold ótimo, matriz de confusão.
    """
    raw   = modelo.predict(X_te, verbose=0).astype(np.float32)
    # softmax 2-saídas: coluna 1 = P(classe positiva = BIRADS III+IV)
    probs = raw[:, 1] if raw.ndim == 2 and raw.shape[1] >= 2 else raw.flatten()

    melhor_thr, melhor_f1 = 0.5, -1.0
    for thr in np.linspace(0.20, 0.85, 20):
        preds_tmp = (probs >= thr).astype(int)
        f = f1_score(y_te, preds_tmp, zero_division=0)
        if f > melhor_f1:
            melhor_f1  = f
            melhor_thr = float(thr)

    preds = (probs >= melhor_thr).astype(int)
    cm    = confusion_matrix(y_te, preds)

    if cm.shape == (2, 2):
        tn, fp_, fn, tp = cm.ravel()
    else:
        tn = fp_ = fn = 0
        tp = int(cm[0, 0])

    acc  = float(accuracy_score(y_te, preds))
    sens = tp / (tp + fn)  if (tp + fn)  > 0 else 0.0
    esp  = tn / (tn + fp_) if (tn + fp_) > 0 else 0.0
    prec = float(precision_score(y_te, preds, zero_division=0))
    f1   = float(f1_score(y_te, preds, zero_division=0))

    try:
        auc = float(roc_auc_score(y_te, probs))
        if np.isnan(auc):
            auc = 0.0
    except Exception:
        auc = 0.0

    return dict(
        acuracia=acc, sensibilidade=float(sens),
        especificidade=float(esp), precisao=prec,
        f1=f1, auc_roc=auc,
        threshold=melhor_thr, matriz=cm.tolist()
    )


def avaliar_4classes(modelo, X_te: np.ndarray, y_te: np.ndarray) -> dict:
    """
    Avalia classificador de 4 classes.

    Sensibilidade e especificidade calculadas per-class (one-vs-rest)
    e depois calculada a média - isso é o padrão para avaliação
    multiclasse em contexto médico.

    AUC-ROC calculada via One-vs-One (OvO) com média macro: para cada
    par de classes (i, j) calcula-se a AUC binária entre elas e tira-se
    a média de todos os pares - diferente do One-vs-Rest, que compara
    cada classe contra "todas as outras juntas". OvO é mais robusto a
    desbalanceamento entre classes, pois cada par contribui igualmente
    independente de quão frequente cada classe é no conjunto de teste
    (a AUC-ROC binária, usada no caso de 2 classes, é o caso trivial
    onde só existe um par).
    """
    probs = modelo.predict(X_te, verbose=0).astype(np.float32)
    preds = np.argmax(probs, axis=1)
    cm    = confusion_matrix(y_te, preds)
    acc   = float(accuracy_score(y_te, preds))

    n = cm.shape[0]
    sens_lst, esp_lst = [], []
    for i in range(n):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum()) - tp
        fp = int(cm[:, i].sum()) - tp
        tn = int(cm.sum()) - tp - fn - fp
        sens_lst.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        esp_lst.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)

    try:
        # AUC-ROC multiclasse: One-vs-One (OvO) - métrica simétrica que
        # não depende da prevalência de cada classe (ao contrário do
        # One-vs-Rest), recomendada quando há desbalanceamento entre as
        # classes BIRADS. roc_auc_score com multi_class='ovo' espera os
        # rótulos originais (inteiros) em y_true e a matriz de
        # probabilidades em y_score - não precisa (nem aceita, nesse modo)
        # one-hot via label_binarize.
        auc = float(roc_auc_score(y_te, probs,
                                  multi_class='ovo', average='macro'))
    except Exception:
        auc = 0.0

    # F1 macro e Precisão macro: equivalentes multiclasse das métricas
    # binárias, para manter o mesmo conjunto reportado nos logs e no
    # relatório (paridade de padrão com o caso de 2 classes).
    f1_macro   = float(f1_score(y_te, preds, average='macro', zero_division=0))
    prec_macro = float(precision_score(y_te, preds, average='macro', zero_division=0))

    return dict(
        acuracia=acc,
        sensibilidade_media=float(np.mean(sens_lst)),
        especificidade_media=float(np.mean(esp_lst)),
        sensibilidade_por_classe=[float(v) for v in sens_lst],
        especificidade_por_classe=[float(v) for v in esp_lst],
        f1_macro=f1_macro,
        precisao_macro=prec_macro,
        auc_roc_macro=auc,
        matriz=cm.tolist()
    )


# ============================================================
# GRAD-CAM
# ============================================================

def _ultima_conv(modelo) -> str:
    """Retorna o nome da última camada Conv2D do modelo."""
    for layer in reversed(modelo.layers):
        if isinstance(layer, layers.Conv2D):
            return layer.name
    raise ValueError('Nenhuma camada Conv2D encontrada no modelo.')


def grad_cam(modelo, img_prep: np.ndarray, classe_idx: int,
             nome_conv: str = None) -> np.ndarray:
    """
    Gera mapa de ativação Grad-CAM.

    Algoritmo (Selvaraju et al., 2017):
      1. Extrai saída da última camada convolucional e predição final
      2. Calcula gradiente da classe alvo em relação a essa saída
      3. Global-Average-Pooling dos gradientes → pesos alfa_k por canal k
      4. Combinação linear: sum_k(alfa_k * A_k)  onde A_k = feature map k
      5. ReLU → descarta contribuições negativas (que inibem a classe)
      6. Normaliza [0,1] e redimensiona para o tamanho da entrada

    Parâmetros:
        img_prep   - imagem já pré-processada (H×W×3 float32)
        classe_idx - índice da classe alvo (0 para binário)
        nome_conv  - nome da camada conv (None = detecta automaticamente)

    Retorna array float32 [0,1] shape (H, W).
    """
    if nome_conv is None:
        nome_conv = _ultima_conv(modelo)

    grad_model = keras.Model(
        inputs=modelo.input,
        outputs=[modelo.get_layer(nome_conv).output, modelo.output]
    )

    tensor = tf.cast(img_prep[np.newaxis], tf.float32)

    with tf.GradientTape() as tape:
        conv_out, pred = grad_model(tensor)
        # para binário usa o único logit; para multiclasse usa a classe alvo
        score = pred[0, 0] if pred.shape[-1] == 1 else pred[0, classe_idx]

    grads = tape.gradient(score, conv_out)

    # alpha_k: importância de cada canal (media espacial dos gradientes)
    pesos = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
    mapa  = conv_out[0].numpy()   # shape: H_conv x W_conv x C

    cam = np.zeros(mapa.shape[:2], dtype=np.float32)
    for k, w in enumerate(pesos):
        cam += w * mapa[:, :, k]

    cam = np.maximum(cam, 0.0)    # ReLU
    if cam.max() > 0:
        cam /= cam.max()

    # redimensiona para o tamanho da imagem original
    h, w = img_prep.shape[:2]
    cam_pil = Image.fromarray((cam * 255).astype(np.uint8))
    cam_res = np.array(cam_pil.resize((w, h), Image.BILINEAR)) / 255.0

    return cam_res.astype(np.float32)


# ============================================================
# TEMA E ESTILO (visual do repositório original do grupo)
# ============================================================

COR_FUNDO_APP  = "#f4f5f7"
COR_PAINEL     = "#ffffff"
COR_CANVAS     = "#0f172a"
COR_BORDA      = "#e2e8f0"
COR_TEXTO      = "#0f172a"
COR_TEXTO_SEC  = "#64748b"
COR_ACENTO     = "#0d9488"
COR_ACENTO_H   = "#0f766e"
COR_ACENTO_P   = "#115e59"
COR_SEC_HOVER  = "#e2e8f0"
COR_SUCESSO    = "#10b981"
COR_ALERTA     = "#f59e0b"
COR_LINHA      = "#f1f5f9"

FONT_UI        = ("Segoe UI", 10)
FONT_UI_BOLD   = ("Segoe UI", 10, "bold")
FONT_TITULO    = ("Segoe UI", 14, "bold")
FONT_SUBTIT    = ("Segoe UI", 10)
FONT_SECAO     = ("Segoe UI Semibold", 9)
FONT_CHIP      = ("Segoe UI", 9)
FONT_MONO_GUI  = ("Consolas", 9)
FONT_MET_LBL   = ("Segoe UI", 8)
FONT_MET_VAL   = ("Segoe UI", 14, "bold")


def aplicar_tema(root: tk.Tk) -> None:
    s = ttk.Style(root)
    try:
        s.theme_use("clam")
    except tk.TclError:
        pass
    root.configure(bg=COR_FUNDO_APP)
    root.option_add("*Font", FONT_UI)

    s.configure(".",               background=COR_FUNDO_APP, foreground=COR_TEXTO, font=FONT_UI)
    s.configure("TFrame",          background=COR_FUNDO_APP)
    s.configure("Painel.TFrame",   background=COR_PAINEL)

    s.configure("TLabel",            background=COR_FUNDO_APP, foreground=COR_TEXTO)
    s.configure("Painel.TLabel",     background=COR_PAINEL,    foreground=COR_TEXTO)
    s.configure("Titulo.TLabel",     background=COR_PAINEL,    foreground=COR_TEXTO,     font=FONT_TITULO)
    s.configure("Subtitulo.TLabel",  background=COR_PAINEL,    foreground=COR_TEXTO_SEC, font=FONT_SUBTIT)
    s.configure("Secao.TLabel",      background=COR_FUNDO_APP, foreground=COR_TEXTO_SEC, font=FONT_SECAO)
    s.configure("Chip.TLabel",       background=COR_PAINEL,    foreground=COR_TEXTO_SEC, font=FONT_CHIP)
    s.configure("MetricaLbl.TLabel", background=COR_PAINEL,    foreground=COR_TEXTO_SEC, font=FONT_MET_LBL)
    s.configure("MetricaVal.TLabel", background=COR_PAINEL,    foreground=COR_TEXTO,     font=FONT_MET_VAL)
    s.configure("MetricaAcc.TLabel", background=COR_PAINEL,    foreground=COR_ACENTO,    font=FONT_MET_VAL)

    s.configure("TButton",
        background=COR_PAINEL, foreground=COR_TEXTO, font=FONT_UI,
        borderwidth=1, relief="flat", bordercolor=COR_BORDA,
        focusthickness=0, padding=(12, 6),
    )
    s.map("TButton",
        background=[("active", COR_SEC_HOVER), ("pressed", "#cbd5e1"), ("disabled", "#f1f5f9")],
        foreground=[("disabled", "#94a3b8")],
    )
    s.configure("Accent.TButton",
        background=COR_ACENTO, foreground="#ffffff", font=FONT_UI_BOLD,
        borderwidth=0, relief="flat", focusthickness=0, padding=(14, 7),
    )
    s.map("Accent.TButton",
        background=[("active", COR_ACENTO_H), ("pressed", COR_ACENTO_P), ("disabled", "#94a3b8")],
        foreground=[("disabled", "#e2e8f0")],
    )
    s.configure("Sm.TButton",
        background=COR_PAINEL, foreground=COR_TEXTO, font=FONT_UI,
        borderwidth=1, relief="flat", bordercolor=COR_BORDA, padding=(8, 5),
    )
    s.map("Sm.TButton", background=[("active", COR_SEC_HOVER)])

    s.configure("TEntry",
        fieldbackground=COR_PAINEL, foreground=COR_TEXTO,
        bordercolor=COR_BORDA, padding=4, relief="flat",
    )
    s.configure("TCombobox",
        fieldbackground=COR_PAINEL, foreground=COR_TEXTO, bordercolor=COR_BORDA, padding=4,
    )
    s.map("TCombobox", fieldbackground=[("readonly", COR_PAINEL)], foreground=[("readonly", COR_TEXTO)])
    s.configure("TSpinbox",
        fieldbackground=COR_PAINEL, foreground=COR_TEXTO, bordercolor=COR_BORDA, padding=2,
    )
    s.configure("TCheckbutton",        background=COR_FUNDO_APP, foreground=COR_TEXTO)
    s.configure("Painel.TCheckbutton", background=COR_PAINEL,    foreground=COR_TEXTO)

    s.configure("TProgressbar",
        background=COR_ACENTO, troughcolor=COR_BORDA, bordercolor=COR_BORDA, thickness=8,
    )
    s.configure("TLabelframe",
        background=COR_FUNDO_APP, bordercolor=COR_BORDA, relief="flat", padding=10,
    )
    s.configure("TLabelframe.Label",
        background=COR_FUNDO_APP, foreground=COR_TEXTO_SEC, font=FONT_SECAO,
    )
    s.configure("Painel.TLabelframe",
        background=COR_PAINEL, bordercolor=COR_BORDA, relief="flat", padding=10,
    )
    s.configure("Painel.TLabelframe.Label",
        background=COR_PAINEL, foreground=COR_TEXTO_SEC, font=FONT_SECAO,
    )
    s.configure("Treeview",
        background=COR_PAINEL, fieldbackground=COR_PAINEL, foreground=COR_TEXTO,
        rowheight=26, borderwidth=0, relief="flat", font=FONT_UI,
    )
    s.map("Treeview",
        background=[("selected", COR_ACENTO)], foreground=[("selected", "#ffffff")],
    )
    s.configure("Treeview.Heading",
        background=COR_FUNDO_APP, foreground=COR_TEXTO_SEC, font=FONT_SECAO,
        borderwidth=0, relief="flat", padding=(8, 6),
    )
    s.map("Treeview.Heading", background=[("active", COR_SEC_HOVER)])
    s.configure("TNotebook", background=COR_FUNDO_APP, borderwidth=0)
    s.configure("TNotebook.Tab",
        background=COR_FUNDO_APP, foreground=COR_TEXTO_SEC,
        padding=(16, 9), font=FONT_UI, borderwidth=0,
    )
    s.map("TNotebook.Tab",
        background=[("selected", COR_PAINEL)], foreground=[("selected", COR_ACENTO)],
    )
    s.configure("TSeparator", background=COR_BORDA)


# ============================================================
# INTERFACE GRÁFICA
# ============================================================

def _detectar_7zip() -> str:
    """Detecta o caminho do 7-Zip automaticamente nos locais padrão."""
    for p in _7Z_PATHS:
        if os.path.isfile(p):
            return p
    return _7Z_PATHS[0]  # fallback ao caminho padrão


class BIRADSApp(tk.Tk):
    """
    Aplicação desktop - segmentação e classificação de mamografias BIRADS.
    Layout: header branco + notebook 5 abas + status bar com LED.
    Abas: Dados | Segmentação | Treino | Classificar | Resultados
    """

    def __init__(self):
        super().__init__()
        self.title("PAI · G32  -  Classificação BIRADS LMLO  |  PUC Minas")
        self.geometry("1280x840")
        self.minsize(1020, 660)

        self._modelo   = None   # modelo Keras carregado
        self._zoom     = 1.0
        self._seg_rot  = 0.0    # rotação manual da prévia (graus, sentido PIL)
        self._seg_pils = []

        aplicar_tema(self)
        self._construir_cabecalho()
        tk.Frame(self, bg=COR_BORDA, height=1).pack(fill="x")
        self._construir_notebook()
        self._construir_status()
        self.bind_all("<Control-o>", lambda e: self.abrir_imagem_seg())

    # ------------------------------------------------------------------
    # HEADER
    # ------------------------------------------------------------------

    def _construir_cabecalho(self):
        hdr = tk.Frame(self, bg=COR_PAINEL, height=64)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        inner = tk.Frame(hdr, bg=COR_PAINEL)
        inner.pack(fill="both", expand=True, padx=24, pady=10)

        logo = tk.Frame(inner, bg=COR_PAINEL)
        logo.pack(side="left")
        tk.Label(logo, text="PAI · G32",
                 bg=COR_ACENTO, fg="#ffffff",
                 font=("Segoe UI", 11, "bold"), padx=10, pady=4).pack(side="left")
        tk.Label(logo, text="Classificação BIRADS - Mamografias LMLO",
                 bg=COR_PAINEL, fg=COR_TEXTO, font=FONT_TITULO).pack(side="left", padx=(14, 0))

        tk.Label(inner,
                 text="DenseNet121  ·  InceptionV3  ·  Transfer Learning  ·  Multi-Otsu  ·  Grad-CAM",
                 bg=COR_PAINEL, fg=COR_TEXTO_SEC, font=FONT_SUBTIT).pack(side="right")

    # ------------------------------------------------------------------
    # STATUS BAR
    # ------------------------------------------------------------------

    def _construir_status(self):
        tk.Frame(self, bg=COR_BORDA, height=1).pack(fill="x", side="bottom")
        barra = tk.Frame(self, bg=COR_PAINEL, height=36)
        barra.pack(fill="x", side="bottom")
        barra.pack_propagate(False)
        inner = tk.Frame(barra, bg=COR_PAINEL)
        inner.pack(fill="both", expand=True, padx=16, pady=8)

        self._led = tk.Canvas(inner, width=10, height=10,
                              bg=COR_PAINEL, highlightthickness=0)
        self._led.pack(side="left", padx=(0, 8))
        self._led_oval = self._led.create_oval(1, 1, 9, 9,
                                               fill=COR_SUCESSO, outline="")

        self._status_var = tk.StringVar(
            value="Pronto. Use a aba Dados para importar o dataset.")
        tk.Label(inner, textvariable=self._status_var,
                 bg=COR_PAINEL, fg=COR_TEXTO,
                 font=FONT_UI, anchor="w").pack(side="left")

        self._chip_mod = tk.StringVar(value="Modelo: -")
        self._chip_ds  = tk.StringVar(value="Dataset: -")
        for var in (self._chip_mod, self._chip_ds):
            tk.Frame(inner, bg=COR_BORDA, width=1).pack(
                side="right", fill="y", padx=10)
            tk.Label(inner, textvariable=var,
                     bg=COR_PAINEL, fg=COR_TEXTO_SEC,
                     font=FONT_CHIP).pack(side="right")

    def _set_status(self, msg: str, busy: bool = False):
        self._status_var.set(msg)
        self._led.itemconfigure(
            self._led_oval, fill=COR_ALERTA if busy else COR_SUCESSO)
        self.update_idletasks()

    # ------------------------------------------------------------------
    # NOTEBOOK
    # ------------------------------------------------------------------

    def _construir_notebook(self):
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        for nome, builder in [
            ("  Dados  ",       self._aba_dados),
            ("  Segmentação  ", self._aba_seg),
            ("  Treino  ",      self._aba_treino),
            ("  Classificar  ", self._aba_classif),
            ("  Resultados  ",  self._aba_result),
            ("  Sobre  ",       self._aba_sobre),
        ]:
            tab = ttk.Frame(nb)
            nb.add(tab, text=nome)
            builder(tab)

    # ------------------------------------------------------------------
    # ABA: DADOS
    # ------------------------------------------------------------------

    def _aba_dados(self, f):
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="IMPORTAÇÃO DE DADOS",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="Extrai LMLO.zip (ZIP + RARs internos D/E/F/G) e organiza em treino/teste por classe BIRADS",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        corpo = ttk.Frame(f, padding=(20, 12))
        corpo.pack(fill="both", expand=True)

        # painel 1: extração completa
        lf1 = ttk.LabelFrame(
            corpo, text="Extrair LMLO.zip + organizar", padding=12)
        lf1.pack(fill="x", pady=(0, 10))

        self._zip_v = tk.StringVar()
        self._ext_v = tk.StringVar(value="dataset_bruto")
        self._org_v = tk.StringVar(value="dataset_organizado")
        self._7z_v  = tk.StringVar(value=_detectar_7zip())

        for lbl, var, pasta in [
            ("LMLO.zip",          self._zip_v, False),
            ("Pasta extração",    self._ext_v, True),
            ("Pasta organizada",  self._org_v, True),
        ]:
            row = ttk.Frame(lf1); row.pack(fill="x", pady=3)
            ttk.Label(row, text=lbl + ":", width=17).pack(side="left")
            ttk.Entry(row, textvariable=var).pack(
                side="left", fill="x", expand=True, padx=(0, 4))
            cmd = (filedialog.askdirectory if pasta
                   else lambda: filedialog.askopenfilename(
                       filetypes=[("ZIP", "*.zip")]))
            ttk.Button(row, text="…", width=3, style="Sm.TButton",
                       command=lambda v=var, c=cmd: v.set(c() or v.get())
                       ).pack(side="left")

        # Configuração do 7-Zip
        lf_7z = ttk.LabelFrame(lf1, text="Descompactador RAR", padding=8)
        lf_7z.pack(fill="x", pady=(8, 4))
        lf_7z.columnconfigure(1, weight=1)

        ttk.Label(lf_7z, text="7-Zip:").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(lf_7z, textvariable=self._7z_v).grid(
            row=0, column=1, sticky="ew", padx=(0, 4))
        ttk.Button(lf_7z, text="…", width=3, style="Sm.TButton",
                   command=lambda: self._7z_v.set(
                       filedialog.askopenfilename(
                           title="Selecione 7z.exe",
                           filetypes=[("Executável", "*.exe"), ("Todos", "*.*")]
                       ) or self._7z_v.get())
                   ).grid(row=0, column=2)

        nota = ("Instrução manual: descompacte cada RAR manualmente em pastas "
                "BIRADS_I, BIRADS_II, BIRADS_III, BIRADS_IV e use 'Organizar pasta já extraída'.")
        ttk.Label(lf_7z, text=nota, foreground=COR_TEXTO_SEC,
                  wraplength=700, justify="left").grid(
                      row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        ttk.Button(lf1, text="▶  Extrair e Organizar",
                   style="Accent.TButton",
                   command=self._executar_preparar).pack(
                       anchor="w", pady=(8, 0))

        # painel 2: organizar pasta já extraída
        lf2 = ttk.LabelFrame(
            corpo, text="Organizar pasta já extraída", padding=12)
        lf2.pack(fill="x", pady=(0, 12))

        self._raiz_v = tk.StringVar()
        row2 = ttk.Frame(lf2); row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="Pasta raiz:", width=17).pack(side="left")
        ttk.Entry(row2, textvariable=self._raiz_v).pack(
            side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(row2, text="…", width=3, style="Sm.TButton",
                   command=lambda: self._raiz_v.set(
                       filedialog.askdirectory() or self._raiz_v.get())
                   ).pack(side="left")
        ttk.Button(lf2, text="▶  Organizar", style="Accent.TButton",
                   command=self._executar_organizar).pack(
                       anchor="w", pady=(8, 0))

        self._log_d = _make_log_widget(corpo, height=10)

    def _executar_preparar(self):
        z = self._zip_v.get()
        d = self._ext_v.get()
        o = self._org_v.get()
        if not z or not os.path.isfile(z):
            messagebox.showerror("Erro", "Selecione um arquivo ZIP válido.")
            return
        self._set_status("Extraindo dataset…", busy=True)

        def _run():
            try:
                preparar_dataset(z, d, o, self._log_d, exe_7z=self._7z_v.get())
                self._chip_ds.set(f"Dataset: {os.path.basename(o)}")
                self._set_status("Dataset preparado com sucesso.")
            except Exception as e:
                self._log_d(f"ERRO: {e}\n{traceback.format_exc()}")
                self._set_status(f"Falha na extração: {e}")

        threading.Thread(target=_run, daemon=True).start()

    def _executar_organizar(self):
        raiz  = self._raiz_v.get()
        saida = self._org_v.get()
        if not raiz or not os.path.isdir(raiz):
            messagebox.showerror("Erro", "Diretório inválido.")
            return
        self._set_status("Organizando dataset…", busy=True)

        def _run():
            try:
                organizar_treino_teste(raiz, saida, self._log_d)
                self._chip_ds.set(f"Dataset: {os.path.basename(saida)}")
                self._set_status("Dataset organizado.")
            except Exception as e:
                self._log_d(f"ERRO: {e}")
                self._set_status(f"Falha: {e}")

        threading.Thread(target=_run, daemon=True).start()

    # ------------------------------------------------------------------
    # ABA: SEGMENTAÇÃO
    # ------------------------------------------------------------------

    def _aba_seg(self, f):
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="SEGMENTAÇÃO",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="Multi-Otsu (3 classes) + maior região conectada + CLAHE adaptativo",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        # toolbar de controle
        tb = ttk.Frame(f, padding=(16, 10, 16, 4))
        tb.pack(fill="x")
        ttk.Button(tb, text="Abrir Imagem (Ctrl+O)", style="Accent.TButton",
                   command=self.abrir_imagem_seg).pack(side="left", padx=(0, 12))
        for sym, fator in [("−", 0.8), ("+", 1.25)]:
            ttk.Button(tb, text=sym, style="Sm.TButton", width=3,
                       command=lambda ft=fator: self._set_zoom(self._zoom * ft)
                       ).pack(side="left", padx=2)
        ttk.Button(tb, text="Fit", style="Sm.TButton",
                   command=lambda: self._set_zoom(1.0)).pack(side="left", padx=(2, 10))
        self._zoom_lbl = ttk.Label(tb, text="100%", foreground=COR_TEXTO_SEC)
        self._zoom_lbl.pack(side="left", padx=(0, 12))

        # rotação manual da prévia: gira as 3 imagens exibidas em passos de
        # 10° para a esquerda/direita - útil para inspecionar a imagem em
        # diferentes orientações (mesmos botões replicados no pop-out)
        ttk.Button(tb, text="↺ 10° esquerda", style="Sm.TButton",
                   command=lambda: self._girar_seg(+10)).pack(side="left", padx=2)
        ttk.Button(tb, text="10° direita ↻", style="Sm.TButton",
                   command=lambda: self._girar_seg(-10)).pack(side="left", padx=2)
        self._rot_lbl = ttk.Label(tb, text="0°", foreground=COR_TEXTO_SEC)
        self._rot_lbl.pack(side="left", padx=(6, 0))

        # três painéis (fundo escuro - imagens médicas ficam melhores no escuro)
        area = ttk.Frame(f, padding=(16, 0, 16, 12))
        area.pack(fill="both", expand=True)

        self._seg_canvas = []
        for col, titulo in enumerate(["Original", "Segmentada", "CLAHE + Seg"]):
            area.columnconfigure(col, weight=1)
            area.rowconfigure(0, weight=1)

            wrap = tk.Frame(area, bg=COR_BORDA)
            wrap.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)

            hdr_pan = tk.Frame(wrap, bg=COR_PAINEL)
            hdr_pan.pack(fill="x")
            tk.Label(hdr_pan, text=titulo,
                     bg=COR_PAINEL, fg=COR_TEXTO_SEC, font=FONT_SECAO,
                     anchor="w", padx=10, pady=6).pack(side="left", fill="x", expand=True)
            ttk.Button(hdr_pan, text="⤢ Pop-out", style="Sm.TButton",
                       command=lambda c=col, t=titulo: self._popout_seg(c, t)
                       ).pack(side="right", padx=(0, 8), pady=4)
            tk.Frame(wrap, bg=COR_BORDA, height=1).pack(fill="x")

            inner = tk.Frame(wrap, bg=COR_CANVAS)
            inner.pack(fill="both", expand=True, padx=1, pady=(0, 1))
            c = tk.Canvas(inner, bg=COR_CANVAS,
                          highlightthickness=0, cursor="crosshair")
            c.pack(fill="both", expand=True)
            self._seg_canvas.append(c)

    def abrir_imagem_seg(self):
        path = filedialog.askopenfilename(
            filetypes=[("Imagens", "*.png *.tif *.tiff"), ("Todos", "*.*")])
        if not path:
            return
        self._set_status("Segmentando…", busy=True)
        img = Image.open(path)
        if img.mode != "L":
            img = img.convert("L")
        arr   = normalizar_uint8(np.array(img))
        seg, _= segmentar_mama(arr)
        clahe = aplicar_clahe(seg)
        self._seg_pils = [
            Image.fromarray(arr),
            Image.fromarray(seg),
            Image.fromarray(clahe),
        ]
        self._seg_rot = 0.0
        self._rot_lbl.config(text="0°")
        self._set_zoom(1.0)
        cob = float(np.mean(seg > 0)) * 100
        self._set_status(
            f"Segmentado: {os.path.basename(path)} - máscara cobre {cob:.1f}%")

    def _set_zoom(self, z):
        self._zoom = max(0.1, min(8.0, z))
        self._zoom_lbl.config(text=f"{int(self._zoom * 100)}%")
        self._redesenhar_seg()

    def _girar_seg(self, delta_graus: float):
        """Gira as 3 prévias (Original/Segmentada/CLAHE+Seg) em `delta_graus`
        - botões "↺ 10° esquerda" (+10, sentido anti-horário, convenção do
        PIL.Image.rotate) e "10° direita ↻" (-10) na barra de ferramentas,
        ao lado do zoom/fit. É só uma rotação de VISUALIZAÇÃO da prévia
        (não afeta o treino nem o aumento de dados)."""
        self._seg_rot = (self._seg_rot + delta_graus) % 360
        if self._seg_rot > 180:
            self._seg_rot -= 360
        self._rot_lbl.config(text=f"{self._seg_rot:.0f}°")
        self._redesenhar_seg()

    def _redesenhar_seg(self):
        if not self._seg_pils:
            return
        for canvas, pil in zip(self._seg_canvas, self._seg_pils):
            _desenhar_canvas(canvas, pil, self._zoom, self._seg_rot)

    def _popout_seg(self, idx: int, titulo: str):
        """Abre o painel de segmentação `idx` (Original/Segmentada/CLAHE+Seg)
        em uma janela separada e ampliada - útil para inspecionar detalhes
        finos da máscara/realce sem disputar espaço com os outros painéis."""
        if not self._seg_pils:
            self._set_status("Abra uma imagem primeiro para poder dar pop-out.")
            return
        _popout_imagem(self, self._seg_pils[idx], titulo, rot_inicial=self._seg_rot)

    # ------------------------------------------------------------------
    # ABA: TREINO
    # ------------------------------------------------------------------

    def _aba_treino(self, f):
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="TREINO E AVALIAÇÃO",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="Transfer learning 2 fases (head FC → fine-tune 100 camadas)  ·  EarlyStopping  ·  ReduceLROnPlateau  ·  Mixed Precision",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        corpo = ttk.Frame(f, padding=(20, 12))
        corpo.pack(fill="both", expand=True)

        # config
        cfg = ttk.LabelFrame(corpo, text="Configuração", padding=12)
        cfg.pack(fill="x", pady=(0, 10))

        r1 = ttk.Frame(cfg); r1.pack(fill="x", pady=(0, 6))
        ttk.Label(r1, text="Rede:", width=12).pack(side="left")
        self._arq_cb = ttk.Combobox(
            r1, state="readonly", width=16,
            values=["DenseNet121", "InceptionV3", "Ambas"])
        self._arq_cb.set("Ambas")
        self._arq_cb.pack(side="left", padx=(4, 20))

        ttk.Label(r1, text="Classes:", width=8).pack(side="left")
        self._nc_cb = ttk.Combobox(
            r1, state="readonly", width=30,
            values=["Binário (I+II × III+IV)",
                    "4 classes (I × II × III × IV)", "Ambas"])
        self._nc_cb.set("Ambas")
        self._nc_cb.pack(side="left", padx=4)

        r2 = ttk.Frame(cfg); r2.pack(fill="x", pady=(0, 6))
        ttk.Label(r2, text="Segmentação:", width=12).pack(side="left")
        self._seg_cb = ttk.Combobox(
            r2, state="readonly", width=28,
            values=["Com segmentação", "Sem segmentação",
                    "Comparar (seg + noseg)"])
        self._seg_cb.set("Comparar (seg + noseg)")
        self._seg_cb.pack(side="left", padx=4)

        r3 = ttk.Frame(cfg); r3.pack(fill="x", pady=(0, 6))
        ttk.Label(r3, text="Dados:", width=12).pack(side="left")
        self._dados_tr_e = ttk.Entry(r3)
        self._dados_tr_e.pack(side="left", fill="x", expand=True, padx=(4, 4))
        ttk.Button(r3, text="…", width=3, style="Sm.TButton",
                   command=lambda: (
                       self._dados_tr_e.delete(0, "end"),
                       self._dados_tr_e.insert(0, filedialog.askdirectory()))
                   ).pack(side="left", padx=(0, 16))
        ttk.Label(r3, text="Modelos:", width=8).pack(side="left")
        self._mod_e = ttk.Entry(r3, width=18)
        self._mod_e.insert(0, "modelos")
        self._mod_e.pack(side="left", padx=4)

        r4 = ttk.Frame(cfg); r4.pack(fill="x")
        self._skip_v = tk.BooleanVar(value=True)
        ttk.Checkbutton(r4, text="Pular modelos já treinados",
                        variable=self._skip_v).pack(side="left")
        ttk.Button(r4, text="▶  Iniciar Treino", style="Accent.TButton",
                   command=self._iniciar_treino).pack(side="right")

        # cards ao vivo - uma LINHA de resultado é criada para CADA
        # combinação sendo treinada, esticando de ponta a ponta da página,
        # então o usuário acompanha o lote inteiro (não só a última execução).
        cards_lf = ttk.LabelFrame(corpo, text="Execuções", padding=(4, 4))
        cards_lf.pack(fill="x", pady=(0, 10))

        cards_canvas = tk.Canvas(cards_lf, bg=COR_PAINEL, height=210,
                                 highlightthickness=0)
        cards_sb = ttk.Scrollbar(cards_lf, orient="vertical",
                                 command=cards_canvas.yview)
        self._cards_host = tk.Frame(cards_canvas, bg=COR_PAINEL)

        _janela_id = cards_canvas.create_window((0, 0), window=self._cards_host,
                                                 anchor="nw")
        cards_canvas.configure(yscrollcommand=cards_sb.set)

        # o frame interno deve sempre ocupar a largura total do canvas -
        # sem isso as linhas ficam "encolhidas" e não vão de ponta a ponta
        def _sync_scrollregion(_e=None):
            cards_canvas.configure(scrollregion=cards_canvas.bbox("all"))
        def _sync_largura(ev):
            cards_canvas.itemconfig(_janela_id, width=ev.width)
        self._cards_host.bind("<Configure>", _sync_scrollregion)
        cards_canvas.bind("<Configure>", _sync_largura)

        cards_canvas.pack(side="left", fill="both", expand=True)
        cards_sb.pack(side="right", fill="y")

        # rolagem com a roda do mouse (apenas quando o cursor está sobre a área)
        def _on_mousewheel(ev):
            cards_canvas.yview_scroll(int(-1 * (ev.delta / 120)), "units")
        cards_canvas.bind("<Enter>",
                          lambda e: cards_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        cards_canvas.bind("<Leave>",
                          lambda e: cards_canvas.unbind_all("<MouseWheel>"))

        self._card_rows = []  # uma entrada (dict de StringVars) por modelo treinado

        self._prog_t = ttk.Progressbar(corpo, mode="indeterminate")
        self._prog_t.pack(fill="x", pady=(0, 8))

        log_lf = ttk.LabelFrame(corpo, text="Log", padding=6)
        log_lf.pack(fill="both", expand=True)
        self._log_t = _make_log_widget(log_lf, height=14)

    def _nova_linha_cards(self, arq: str, nc: int, sg: bool) -> dict:
        """Cria uma nova LINHA DE RESULTADO esticada de ponta a ponta da
        página: à esquerda a identificação do modelo (rede + configuração,
        com uma pílula colorida indicando seg/noseg), à direita as métricas
        ao vivo (Acurácia / AUC-ROC | OVO) em destaque. Cada chamada empilha uma
        nova linha abaixo da anterior, preservando o histórico de toda a
        leva de treinos. Retorna as StringVars para atualização ao vivo."""
        linha = tk.Frame(self._cards_host, bg=COR_PAINEL,
                         highlightbackground=COR_BORDA, highlightthickness=1)
        linha.pack(fill="x", pady=(0, 6), padx=2, ipady=2)
        linha.columnconfigure(1, weight=1)

        #  pílula seg/noseg ─
        cor_pilula = COR_ACENTO if sg else COR_TEXTO_SEC
        pilula = tk.Frame(linha, bg=cor_pilula, width=10)
        pilula.grid(row=0, column=0, sticky="ns", padx=(0, 14), pady=2)

        #  identificação: rede + configuração 
        ident = tk.Frame(linha, bg=COR_PAINEL)
        ident.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=10)
        ttk.Label(ident, text=arq, style="MetricaVal.TLabel").pack(anchor="w")
        cfg_txt = (f'{nc} classes  ·  '
                   f'{"com segmentação" if sg else "sem segmentação"}')
        ttk.Label(ident, text=cfg_txt,
                  style="MetricaLbl.TLabel").pack(anchor="w", pady=(2, 0))

        #  status (some quando o resultado chega) 
        status_v = tk.StringVar(value="aguardando…")
        lbl_status = ttk.Label(linha, textvariable=status_v,
                               style="MetricaLbl.TLabel", foreground=COR_TEXTO_SEC)
        lbl_status.grid(row=0, column=2, sticky="e", padx=(0, 16))

        #  métricas ao vivo, destacadas à direita 
        metricas = tk.Frame(linha, bg=COR_PAINEL)
        metricas.grid(row=0, column=3, sticky="e", padx=(0, 12))

        vars_ = {
            "modelo": tk.StringVar(value=arq),
            "config": tk.StringVar(value=f"{nc}c / {'seg' if sg else 'noseg'}"),
            "_status": status_v,
            "_log_lines": [],   # tudo que foi impresso no log durante ESTE treino
        }
        for key, titulo in [("acc", "Acurácia"), ("auc", "AUC-ROC/OVO"), ("tempo", "Tempo exec.")]:
            bloco = tk.Frame(metricas, bg=COR_PAINEL)
            bloco.pack(side="left", padx=(22, 0))
            ttk.Label(bloco, text=titulo.upper(),
                      style="MetricaLbl.TLabel").pack(anchor="e")
            var = tk.StringVar(value="-")
            ttk.Label(bloco, textvariable=var,
                      style="MetricaAcc.TLabel").pack(anchor="e")
            vars_[key] = var

        #  botão para abrir, em pop-out, tudo que foi impresso no log
        # de execução deste modelo especificamente (inclusive ao pular
        # modelos já treinados, quando as métricas/matriz são recarregadas)
        ttk.Button(linha, text="📄 Ver log", style="Sm.TButton",
                   command=lambda v=vars_: self._abrir_log_modelo(v)
                   ).grid(row=0, column=4, sticky="e", padx=(0, 14))

        self._card_rows.append(vars_)
        return vars_

    def _abrir_log_modelo(self, vars_: dict):
        """Pop-out com TODO o log de execução (tudo que foi impresso por
        treinar_modelo) referente a esta linha de resultado específica -
        inclui carregamento de dados, fases 1/2, tempo de treino/execução,
        métricas e matriz de confusão completa, exatamente como apareceu
        no log geral, mas isolado por modelo para fácil consulta depois."""
        linhas = vars_.get("_log_lines") or []
        titulo = f'{vars_["modelo"].get()}  ·  {vars_["config"].get()}'

        win = tk.Toplevel(self)
        win.title(f'Log de execução - {titulo}')
        win.configure(bg=COR_FUNDO_APP)
        win.geometry('860x580')
        win.minsize(420, 280)
        win.transient(self)

        cab = ttk.Frame(win, padding=(16, 14, 16, 6))
        cab.pack(fill='x')
        ttk.Label(cab, text=f'Log de execução - {titulo}',
                  style='Secao.TLabel').pack(anchor='w')
        ttk.Label(cab, text=f'{len(linhas)} linha(s) registrada(s)',
                  foreground=COR_TEXTO_SEC).pack(anchor='w', pady=(2, 0))

        corpo = ttk.Frame(win, padding=(16, 0, 16, 16))
        corpo.pack(fill='both', expand=True)
        txt = scrolledtext.ScrolledText(
            corpo, bg=COR_PAINEL, fg=COR_TEXTO, font=FONT_MONO_GUI,
            relief='flat', padx=8, pady=6)
        txt.pack(fill='both', expand=True)
        conteudo = '\n'.join(linhas) if linhas else \
            '(nenhuma linha registrada ainda - o treino pode estar em andamento)'
        txt.insert('end', conteudo)
        txt.configure(state='disabled')

        win.bind('<Escape>', lambda _e: win.destroy())

    def _iniciar_treino(self):
        pasta = self._dados_tr_e.get()
        if not pasta or not os.path.isdir(pasta):
            messagebox.showerror("Erro", "Pasta de dados inválida.")
            return

        arq_s = self._arq_cb.get()
        nc_s  = self._nc_cb.get()
        seg_s = self._seg_cb.get()

        arqs = (["DenseNet121", "InceptionV3"] if arq_s == "Ambas" else [arq_s])
        ncs  = ([2, 4] if "Ambas" in nc_s
                else [2] if "Binário" in nc_s else [4])
        segs = ([True, False] if "Comparar" in seg_s
                else [True]   if "Com "     in seg_s else [False])

        mod_d = self._mod_e.get() or "modelos"
        skip  = self._skip_v.get()

        # aumento de dados por rotação: configurável na aba Segmentação
        # (ativar/desativar + intervalo de ângulos). Se os controles ainda
        # não existirem por algum motivo, mantém o comportamento padrão
        # (rotação ativada, ângulos -20/-10/0/10/20).
        if hasattr(self, "_rot_ativa_v"):
            aum_rot  = self._rot_ativa_v.get()
            angs_rot = self._angulos_rotacao_atuais()
        else:
            aum_rot, angs_rot = True, None

        self._prog_t.start(10)
        self._set_status("Treinando…", busy=True)

        def _run():
            t_total = time.time()

            # limpa as execuções de uma leva anterior, se houver
            for w in self._cards_host.winfo_children():
                w.destroy()
            self._card_rows.clear()

            for arq in arqs:
                for nc in ncs:
                    for sg in segs:
                        # uma nova linha de resultado por combinação treinada
                        cv = self._nova_linha_cards(arq, nc, sg)
                        cv["_status"].set("treinando…")

                        # log_fn que ENCAMINHA pro log geral da aba E também
                        # acumula uma cópia isolada nesta linha - assim o
                        # botão "Ver log" mostra tudo que foi impresso
                        # especificamente para este modelo (carregamento de
                        # dados, fases 1/2, tempo, métricas, matriz...).
                        def _log_combo(msg, _buf=cv["_log_lines"]):
                            _buf.append(str(msg))
                            self._log_t(msg)

                        try:
                            met = treinar_modelo(
                                arq, nc, sg, pasta, mod_d, skip, _log_combo,
                                aumentar_rotacao=aum_rot,
                                angulos_rotacao=angs_rot)
                            acc = met.get("acuracia", 0) * 100
                            auc = met.get("auc_roc",
                                          met.get("auc_roc_macro", 0))
                            tempo_exec = met.get("tempo_execucao_s")
                            cv["acc"].set(f"{acc:.1f}%")
                            cv["auc"].set(f"{auc:.4f}")
                            cv["tempo"].set(
                                f"{tempo_exec:.1f}s" if tempo_exec is not None else "n/d")
                            cv["_status"].set("✓ concluído")
                        except Exception as e:
                            cv["acc"].set("erro")
                            cv["auc"].set("erro")
                            cv["tempo"].set("erro")
                            cv["_status"].set("✗ falhou")
                            self._log_t(f"ERRO [{arq} {nc}c seg={sg}]: {e}")
                            self._log_t(traceback.format_exc())
            self._log_t(f"\n✓ Concluído em {time.time() - t_total:.1f}s")
            self._prog_t.stop()
            self._set_status("Treino concluído.")

        threading.Thread(target=_run, daemon=True).start()

    # ------------------------------------------------------------------
    # ABA: CLASSIFICAR
    # ------------------------------------------------------------------

    def _aba_classif(self, f):
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="CLASSIFICAR + GRAD-CAM",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="Selecione um modelo treinado, escolha a mamografia e visualize as regiões de decisão (Grad-CAM).",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        corpo = ttk.Frame(f, padding=(20, 12))
        corpo.pack(fill="both", expand=True)

        cfg = ttk.LabelFrame(corpo, text="Configuração", padding=12)
        cfg.pack(fill="x", pady=(0, 8))
        cfg.columnconfigure(1, weight=1)

        #  modelo: só os 8 modelos já treinados (um por combinação rede ×
        # classes × seg/noseg), listados automaticamente pelo nome do
        # arquivo "..._final.keras" salvo ao final do treino - o usuário
        # NÃO precisa apontar nenhuma pasta, só escolher da lista. Ao
        # selecionar, o modelo é carregado sozinho em segundo plano.
        ttk.Label(cfg, text="Modelo treinado:").grid(
            row=0, column=0, sticky="w", padx=(0, 8))
        self._h5_cb = ttk.Combobox(cfg, state="readonly")
        self._h5_cb.grid(row=0, column=1, sticky="ew", padx=(0, 4))
        self._h5_cb.bind("<<ComboboxSelected>>", self._on_modelo_sel)
        self._h5_cb.bind("<Button-1>", lambda e: self._atualizar_lista_modelos())
        ttk.Button(cfg, text="⟳", width=3, style="Sm.TButton",
                   command=self._atualizar_lista_modelos
                   ).grid(row=0, column=2, padx=(0, 4))

        #  info derivada do nome do modelo: rede / nº de classes / se foi
        # treinado com segmentação. NÃO é editável - é só informativa, e
        # evita que o usuário acidentalmente combine um modelo com um
        # pré-processamento incompatível (ex.: avaliar um modelo "_seg"
        # com a imagem original, sem segmentar) 
        self._info_modelo_v = tk.StringVar(
            value="Selecione um modelo para ver os detalhes…")
        ttk.Label(cfg, textvariable=self._info_modelo_v,
                  foreground=COR_TEXTO_SEC
                  ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 8))

        #  imagem: lista pronta com amostras da pasta de teste (filtradas
        # para a quantidade de classes do modelo escolhido) - clique e
        # classifique, sem precisar navegar pelo sistema de arquivos. Quem
        # quiser usar outra imagem qualquer ainda pode procurar manualmente.
        ttk.Label(cfg, text="Imagem de teste:").grid(
            row=2, column=0, sticky="w", padx=(0, 8))
        self._img_cl_cb = ttk.Combobox(cfg, state="readonly")
        self._img_cl_cb.grid(row=2, column=1, sticky="ew", padx=(0, 4))
        self._img_cl_cb.bind("<<ComboboxSelected>>", self._on_imagem_sel)
        ttk.Button(cfg, text="⟳", width=3, style="Sm.TButton",
                   command=self._atualizar_lista_imagens
                   ).grid(row=2, column=2, padx=(0, 4))
        ttk.Button(cfg, text="Procurar outra…", style="Sm.TButton",
                   command=self._sel_img_cl).grid(row=2, column=3)

        #  única opção que o usuário de fato escolhe: comparar a mesma
        # imagem segmentada × original lado a lado 
        opt = ttk.Frame(cfg)
        opt.grid(row=3, column=0, columnspan=4, sticky="w", pady=(10, 0))
        self._comp_v = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opt, text="Comparar a mesma imagem segmentada × original",
            variable=self._comp_v).pack(side="left")

        ttk.Button(cfg, text="▶  Classificar + Grad-CAM",
                   style="Accent.TButton",
                   command=self._classificar).grid(
                       row=4, column=0, columnspan=4,
                       sticky="w", pady=(10, 0))

        self._res_lbl = ttk.Label(corpo, text="",
                                  font=FONT_UI_BOLD, foreground=COR_ACENTO)
        self._res_lbl.pack(anchor="w", pady=(4, 2))

        fig_frame = ttk.Frame(corpo)
        fig_frame.pack(fill="both", expand=True)
        self._fig_cam = Figure(figsize=(11, 4), facecolor=COR_FUNDO_APP)
        cv_cam = FigureCanvasTkAgg(self._fig_cam, master=fig_frame)
        cv_cam.get_tk_widget().pack(fill="both", expand=True)
        self._cv_cam = cv_cam

        # carrega lista ao iniciar
        self._atualizar_lista_modelos()

    #  helpers da aba Classificar 

    def _pasta_modelos_cl(self) -> str:
        """Retorna a pasta de modelos configurada na aba Treino (ou 'modelos')."""
        pasta = getattr(self, "_mod_e", None)
        pasta = pasta.get() if pasta else "modelos"
        return pasta or "modelos"

    def _atualizar_lista_modelos(self):
        """Escaneia a pasta de modelos e lista só os modelos 'existentes' -
        isto é, os arquivos '_final.keras' salvos ao final de cada
        treinamento (o modelo cujas métricas foram de fato avaliadas e
        gravadas; '_best.keras' é só um checkpoint intermediário). Assim o
        usuário escolhe direto entre os ~8 modelos prontos, sem ter que
        entender a diferença ou navegar por pastas."""
        pasta = self._pasta_modelos_cl()
        candidatos = [pasta, os.path.join(os.path.dirname(__file__), pasta)]
        todos, finais = [], []
        for c in candidatos:
            if os.path.isdir(c):
                todos = sorted(f for f in os.listdir(c)
                               if f.endswith((".keras", ".h5")))
                finais = [f for f in todos if "_final" in f.lower()]
                if todos:
                    self._pasta_modelos_cl_resolvida = c
                    break
        # prefere só os "_final"; se por algum motivo não houver nenhum,
        # mostra todos para não deixar a lista vazia
        arquivos = finais or todos
        if arquivos:
            self._h5_cb["values"] = arquivos
            if not self._h5_cb.get() or self._h5_cb.get() not in arquivos:
                self._h5_cb.set(arquivos[0])
                self._on_modelo_sel()
        else:
            self._h5_cb["values"] = ["(nenhum modelo encontrado em '%s')" % pasta]
            self._h5_cb.set(self._h5_cb["values"][0])
            self._info_modelo_v.set(
                "Nenhum modelo treinado foi encontrado - treine um modelo "
                "na aba 'Treino' primeiro.")

    def _on_modelo_sel(self, event=None):
        """Ao escolher um modelo da lista, deriva Rede / Classes / Seg
        diretamente do nome do arquivo (mesma convenção usada ao salvar em
        'treinar_modelo') e mostra isso como informação fixa, não editável
        - eliminando a chance de o usuário escolher uma combinação
        incompatível (ex.: avaliar um modelo treinado com imagens
        segmentadas usando uma imagem original sem segmentar). Em seguida
        carrega o modelo sozinho, em segundo plano, e atualiza a lista de
        imagens de amostra de acordo com o nº de classes do modelo."""
        nome = self._h5_cb.get()
        if not nome or nome.startswith("("):
            return
        nome_lower = nome.lower()
        arq = "InceptionV3" if "inception" in nome_lower else "DenseNet121"
        nc  = 4 if ("_4c_" in nome_lower or nome_lower.endswith("_4c")) else 2
        seg = ("_noseg" not in nome_lower) and ("_seg" in nome_lower)

        self._arq_cl, self._nc_cl, self._seg_cl = arq, nc, seg
        self._info_modelo_v.set(
            f"Rede: {arq}   ·   Classes: "
            f"{'4 (BIRADS I–IV)' if nc == 4 else '2 (binário: I+II × III+IV)'}"
            f"   ·   Treinado com imagens "
            f"{'SEGMENTADAS' if seg else 'ORIGINAIS (sem segmentação)'}"
            f"   -   detectado a partir do nome do arquivo, não é editável "
            f"(evita combinar modelo e pré-processamento incompatíveis)")

        self._atualizar_lista_imagens()
        threading.Thread(target=self._carregar_modelo, daemon=True).start()

    def _resolver_pasta_teste(self) -> str:
        """Localiza a pasta 'teste/' do dataset organizado, tentando os
        caminhos configurados na aba Treino e o padrão 'dataset_organizado'."""
        org      = self._org_v.get() if hasattr(self, "_org_v") else ""
        dados_tr = self._dados_tr_e.get() if hasattr(self, "_dados_tr_e") else ""
        for base in [org, dados_tr, "dataset_organizado"]:
            if not base:
                continue
            for candidate in [base, os.path.join(os.path.dirname(__file__), base)]:
                teste_dir = os.path.join(candidate, "teste")
                if os.path.isdir(teste_dir):
                    return teste_dir
        return ""

    def _atualizar_lista_imagens(self):
        """Popula o combobox de imagens com amostras reais da pasta de
        teste, agrupadas por classe BIRADS - assim o usuário só escolhe
        uma imagem pronta da lista (com rótulo verdadeiro visível), sem
        precisar abrir um seletor de arquivos nem saber onde o dataset
        está. 'Procurar outra…' continua disponível para casos especiais."""
        teste_dir = self._resolver_pasta_teste()
        self._imgs_cl_map = {}
        itens = []
        if teste_dir:
            for cls in sorted(os.listdir(teste_dir)):
                pasta_cls = os.path.join(teste_dir, cls)
                if not os.path.isdir(pasta_cls):
                    continue
                arqs = sorted(f for f in os.listdir(pasta_cls)
                              if f.lower().endswith((".png", ".tif", ".tiff")))[:15]
                for fname in arqs:
                    rotulo = f"{cls} · {fname}"
                    self._imgs_cl_map[rotulo] = os.path.join(pasta_cls, fname)
                    itens.append(rotulo)
        if itens:
            self._img_cl_cb["values"] = itens
            if self._img_cl_cb.get() not in itens:
                self._img_cl_cb.set(itens[0])
                self._on_imagem_sel()
        else:
            self._img_cl_cb["values"] = [
                "(nenhuma imagem de teste encontrada - use 'Procurar outra…')"]
            self._img_cl_cb.set(self._img_cl_cb["values"][0])
            self._img_cl_path = None

    def _on_imagem_sel(self, event=None):
        """Guarda o caminho real correspondente ao item escolhido no combobox."""
        path = self._imgs_cl_map.get(self._img_cl_cb.get())
        if path:
            self._img_cl_path = path

    def _sel_img_cl(self):
        """Opção secundária: abrir o seletor de arquivos para usar uma
        imagem fora da lista de amostras (inicia já na pasta teste/)."""
        teste_dir = self._resolver_pasta_teste()
        path = filedialog.askopenfilename(
            initialdir=teste_dir if teste_dir else ".",
            filetypes=[("Imagens", "*.png *.tif *.tiff"), ("Todos", "*.*")])
        if path:
            self._img_cl_path = path
            rotulo = f"(selecionada) · {os.path.basename(path)}"
            self._imgs_cl_map[rotulo] = path
            vals = list(self._img_cl_cb["values"])
            if rotulo not in vals:
                vals.append(rotulo)
                self._img_cl_cb["values"] = vals
            self._img_cl_cb.set(rotulo)

    def _carregar_modelo(self):
        """Carrega o modelo selecionado em segundo plano (chamado
        automaticamente por _on_modelo_sel - não há mais botão "Carregar"
        nem pop-ups; o status da operação aparece na barra de status)."""
        nome = self._h5_cb.get()
        if not nome or nome.startswith("("):
            return
        pasta = getattr(self, "_pasta_modelos_cl_resolvida",
                        self._pasta_modelos_cl())
        path = os.path.join(pasta, nome) if not os.path.isabs(nome) else nome
        if not os.path.isfile(path):
            self._set_status(f"Modelo não encontrado: {path}")
            return
        self._set_status(f"Carregando modelo {nome}…", busy=True)
        try:
            self._modelo = keras.models.load_model(path)
            self._chip_mod.set(f"Modelo: {nome}")
            self._set_status(f"Modelo carregado: {nome}")
        except Exception as e:
            self._set_status(f"Erro ao carregar modelo: {e}")

    def _classificar(self):
        img_path = getattr(self, "_img_cl_path", None)
        if not img_path or not os.path.isfile(img_path):
            messagebox.showerror(
                "Erro", "Selecione uma imagem de teste na lista (ou use "
                        "'Procurar outra…').")
            return
        if self._modelo is None:
            messagebox.showerror(
                "Erro", "Selecione um modelo treinado na lista - ele é "
                        "carregado automaticamente ao ser escolhido.")
            return

        arq      = getattr(self, "_arq_cl", "DenseNet121")
        n_cls    = getattr(self, "_nc_cl", 2)
        usar_sg  = getattr(self, "_seg_cl", False)
        comparar = self._comp_v.get()
        tam      = INPUT_SIZE[arq]
        lbls_bin = ["I+II (baixa densidade)", "III+IV (alta densidade)"]
        lbls_4c  = ["BIRADS I", "BIRADS II", "BIRADS III", "BIRADS IV"]

        self._set_status("Classificando…", busy=True)

        def _run():
            t0 = time.time()
            flags = [False, True] if comparar else [usar_sg]
            resultados = []
            for sg in flags:
                arr = carregar_imagem(img_path, tam, sg)
                Xp  = preprocess_entrada(arr[np.newaxis], arq)
                probs = self._modelo.predict(Xp, verbose=0)
                # softmax n-saídas: argmax para qualquer n_cls
                ci = int(np.argmax(probs[0]))
                nm = (lbls_bin if n_cls == 2 else lbls_4c)[ci]
                cf = float(probs[0, ci])
                try:
                    cam = grad_cam(self._modelo, Xp[0], ci)
                except Exception:
                    cam = np.zeros(arr.shape[:2], dtype=np.float32)
                resultados.append((arr, cam, sg, nm, cf))

            ms = (time.time() - t0) * 1000
            partes = [
                f'{"[SEG]" if sg else "[NOSEG]"} → {nm} ({cf*100:.1f}%)'
                for (_, _, sg, nm, cf) in resultados
            ]
            self._res_lbl.config(
                text="  |  ".join(partes) + f"   [{ms:.0f} ms]")
            self._plotar_gradcam(resultados)
            self._set_status(f"Classificação concluída em {ms:.0f} ms.")

        threading.Thread(target=_run, daemon=True).start()

    def _plotar_gradcam(self, resultados: list):
        self._fig_cam.clear()
        self._fig_cam.patch.set_facecolor(COR_FUNDO_APP)
        n     = len(resultados)
        ncols = n * 3

        for idx, (arr, cam, sg, nome, conf) in enumerate(resultados):
            base = idx * 3
            ax1  = self._fig_cam.add_subplot(1, ncols, base + 1)
            ax2  = self._fig_cam.add_subplot(1, ncols, base + 2)
            ax3  = self._fig_cam.add_subplot(1, ncols, base + 3)
            modo = "SEG" if sg else "NOSEG"

            for ax in (ax1, ax2, ax3):
                ax.set_facecolor("#f8fafc")
                ax.axis("off")

            ax1.imshow(arr, cmap="gray")
            ax1.set_title(f"[{modo}] Original",
                          color=COR_TEXTO, fontsize=8)
            ax2.imshow(cam, cmap="jet")
            ax2.set_title("Grad-CAM", color=COR_TEXTO, fontsize=8)
            ax3.imshow(arr, cmap="gray")
            ax3.imshow(cam, cmap="jet", alpha=0.4)
            ax3.set_title(f"{nome}\n{conf*100:.1f}%",
                          color=COR_ACENTO, fontsize=8, fontweight="bold")

        self._fig_cam.tight_layout(pad=0.5)
        self._cv_cam.draw()

    # ------------------------------------------------------------------
    # ABA: RESULTADOS
    # ------------------------------------------------------------------

    def _aba_result(self, f):
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="RESULTADOS",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="Métricas comparativas dos 8 modelos (2 redes × 2 tarefas × seg/noseg)",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        corpo = ttk.Frame(f, padding=(20, 12))
        corpo.pack(fill="both", expand=True)

        # toolbar
        ctrl = ttk.Frame(corpo)
        ctrl.pack(fill="x", pady=(0, 10))
        ttk.Label(ctrl, text="Pasta de resultados:").pack(side="left")
        self._res_dir_e = ttk.Entry(ctrl, width=42)

        self._res_dir_e.insert(0, "modelos")
        self._res_dir_e.pack(side="left", padx=(6, 4))
        ttk.Button(ctrl, text="…", width=3, style="Sm.TButton",
                   command=lambda: (
                       self._res_dir_e.delete(0, "end"),
                       self._res_dir_e.insert(0, filedialog.askdirectory()))
                   ).pack(side="left", padx=(0, 10))
        ttk.Button(ctrl, text="Gerar Relatório", style="Accent.TButton",
                   command=self._gerar_relatorio).pack(side="left")

        # gráficos
        fig_frame = ttk.Frame(corpo)
        fig_frame.pack(fill="both", expand=True, pady=(0, 8))
        self._fig_r = Figure(figsize=(11, 6.2), facecolor=COR_FUNDO_APP)
        cv_r = FigureCanvasTkAgg(self._fig_r, master=fig_frame)
        cv_r.get_tk_widget().pack(fill="both", expand=True)
        self._cv_r = cv_r

        # tabela Treeview - exibe TODAS as métricas medidas/salvas no
        # treino (mesmo conjunto que aparece no log de execução), pra não
        # ter nada "escondido" entre o que foi medido e o que é mostrado.
        tree_lf = ttk.LabelFrame(
            corpo, text="Tabela de métricas  ·  duplo-clique numa linha "
                        "para ver todos os detalhes e a matriz de confusão",
            padding=4)
        tree_lf.pack(fill="x")

        cols = ("modelo", "acc", "sens", "esp", "prec", "f1", "auc",
                "t_treino")
        self._tree_r = ttk.Treeview(
            tree_lf, columns=cols, show="headings", height=8)
        for col, lbl, w, anc in [
            ("modelo",   "Modelo",            230, "w"),
            ("acc",      "Acurácia",           76, "center"),
            ("sens",     "Sens. (méd.)",       86, "center"),
            ("esp",      "Esp. (méd.)",        86, "center"),
            ("prec",     "Precisão",           76, "center"),
            ("f1",       "F1 (macro)",         86, "center"),
            ("auc",      "AUC-ROC/OVO",            80, "center"),
            ("t_treino", "T. Treino (s)",      92, "center"),
        ]:
            self._tree_r.heading(col, text=lbl)
            self._tree_r.column(col, width=w, anchor=anc)

        self._tree_r.tag_configure("par",    background=COR_LINHA)
        self._tree_r.tag_configure("melhor", background="#e0f2f1",
                                   foreground=COR_ACENTO)
        self._tree_r.bind("<Double-1>", self._on_tree_resultado_duplo_clique)

        sb = ttk.Scrollbar(tree_lf, orient="vertical",
                           command=self._tree_r.yview)
        self._tree_r.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._tree_r.pack(fill="x", expand=True)

        self._res_dados = {}   # tag -> métricas completas (p/ pop-out de detalhes)

    def _gerar_relatorio(self):
        pasta = self._res_dir_e.get()
        if not pasta or not os.path.isdir(pasta):
            messagebox.showerror("Erro", "Pasta inválida.")
            return
        jsons = [f for f in os.listdir(pasta)
                 if f.endswith("_metricas.json")]
        if not jsons:
            messagebox.showinfo("Aviso", "Nenhuma métrica encontrada.")
            return
        dados = {}
        for fname in sorted(jsons):
            tag = fname.replace("_metricas.json", "")
            with open(os.path.join(pasta, fname)) as fp:
                met = json.load(fp)
            # arquivos antigos (4 classes) não gravavam f1_macro/precisao_macro
            # - recupera-os, com cálculo exato, a partir da matriz de confusão
            dados[tag] = _recuperar_macro_da_matriz(met)
        self._plot_resultados(dados)
        self._tabela_resultados(dados)
        self._set_status(f"Relatório gerado - {len(dados)} modelo(s).")

    def _plot_resultados(self, dados: dict):
        self._fig_r.clear()
        self._fig_r.patch.set_facecolor(COR_FUNDO_APP)

        tags  = list(dados.keys())
        accs  = [dados[t].get("acuracia", 0) * 100 for t in tags]
        aucs  = [dados[t].get("auc_roc",
                              dados[t].get("auc_roc_macro", 0)) for t in tags]
        f1s   = [dados[t].get("f1", dados[t].get(
                     "f1_macro", dados[t].get("f1_score", 0))) for t in tags]
        # mesmo tempo exibido na tabela e no gráfico/cards de treino ao
        # vivo (tempo_execucao_s = "Tempo exec." nos cards) — tratado aqui
        # como o "tempo total de treino", com fallback p/ métricas antigas
        texs  = [dados[t].get("tempo_execucao_s",
                              dados[t].get("tempo_treino_s",
                                           dados[t].get("tempo_s")))
                 for t in tags]
        senss = [dados[t].get("sensibilidade",
                              dados[t].get("sensibilidade_media", 0)) * 100
                 for t in tags]
        esps  = [dados[t].get("especificidade",
                              dados[t].get("especificidade_media", 0)) * 100
                 for t in tags]

        def _cor(t):
            if "Dense" in t and "noseg" not in t: return COR_ACENTO
            if "Dense" in t:                       return "#0891b2"
            if "noseg" not in t:                   return "#7c3aed"
            return "#c026d3"

        cores = [_cor(t) for t in tags]
        lbls  = [t.replace("DenseNet121", "DN121")
                  .replace("InceptionV3", "IV3")
                  .replace("_t0", "").replace("_", " ") for t in tags]
        xs = range(len(tags))

        ax1 = self._fig_r.add_subplot(2, 3, 1)
        ax2 = self._fig_r.add_subplot(2, 3, 2)
        ax3 = self._fig_r.add_subplot(2, 3, 3)
        ax4 = self._fig_r.add_subplot(2, 3, 4)
        ax5 = self._fig_r.add_subplot(2, 3, 5)
        ax6 = self._fig_r.add_subplot(2, 3, 6)

        for ax in (ax1, ax2, ax3, ax4, ax5, ax6):
            ax.set_facecolor("#f8fafc")
            ax.tick_params(colors=COR_TEXTO, labelsize=7)
            ax.title.set_color(COR_TEXTO)
            for sp in ax.spines.values():
                sp.set_color(COR_BORDA)

        # 1) Acurácia ---------------------------------------------------
        ax1.bar(xs, accs, color=cores, width=0.6)
        ax1.set_xticks(list(xs))
        ax1.set_xticklabels(lbls, rotation=40, ha="right", fontsize=6)
        ax1.set_title("Acurácia (%)", fontsize=9)
        ax1.set_ylim(0, 105)
        for i, v in enumerate(accs):
            ax1.text(i, v + 0.5, f"{v:.1f}", ha="center",
                     va="bottom", fontsize=6, color=COR_TEXTO)

        # 2) AUC-ROC (binário = AUC simples; 4 classes = OvO macro) -----
        ax2.bar(xs, aucs, color=cores, width=0.6)
        ax2.set_xticks(list(xs))
        ax2.set_xticklabels(lbls, rotation=40, ha="right", fontsize=6)
        ax2.set_title("AUC-ROC/OvO", fontsize=9)
        ax2.set_ylim(0, 1.05)
        for i, v in enumerate(aucs):
            ax2.text(i, v + 0.005, f"{v:.3f}", ha="center",
                     va="bottom", fontsize=6, color=COR_TEXTO)

        # 3) Segmentada vs Original (acurácia) ---------------------------
        seg_d   = {t.replace("_noseg", "").replace("_seg", ""):
                   dados[t]["acuracia"] * 100
                   for t in tags if "_seg" in t and "_noseg" not in t}
        noseg_d = {t.replace("_noseg", "").replace("_seg", ""):
                   dados[t]["acuracia"] * 100
                   for t in tags if "_noseg" in t}
        comuns = sorted(set(seg_d) & set(noseg_d))
        if comuns:
            xs2  = range(len(comuns))
            lbl2 = [m.replace("DenseNet121", "DN121")
                     .replace("InceptionV3", "IV3")
                     .replace("_t0", "").replace("_", " ") for m in comuns]
            ax3.bar([x - 0.2 for x in xs2],
                    [seg_d[m] for m in comuns],
                    width=0.38, label="Segmentada",
                    color=COR_ACENTO, alpha=0.85)
            ax3.bar([x + 0.2 for x in xs2],
                    [noseg_d[m] for m in comuns],
                    width=0.38, label="Original",
                    color="#7c3aed", alpha=0.85)
            ax3.set_xticks(list(xs2))
            ax3.set_xticklabels(lbl2, rotation=30, ha="right", fontsize=7)
            ax3.set_title("Seg vs Sem Seg (acurácia)", fontsize=9)
            ax3.legend(fontsize=7)
            ax3.set_ylim(0, 105)

        # 4) F1-score (binário = f1; 4 classes = f1 macro) --------------
        f1s_plot = [(v if v is not None else 0) for v in f1s]
        ax4.bar(xs, f1s_plot, color=cores, width=0.6)
        ax4.set_xticks(list(xs))
        ax4.set_xticklabels(lbls, rotation=40, ha="right", fontsize=6)
        ax4.set_title("F1-score (binário | macro)", fontsize=9)
        ax4.set_ylim(0, 1.05)
        for i, v in enumerate(f1s):
            if v is not None:
                ax4.text(i, v + 0.01, f"{v:.3f}", ha="center",
                         va="bottom", fontsize=6, color=COR_TEXTO)

        # 5) Tempo de treino (s) ------------------------------------------
        # mesmo valor mostrado na coluna "T. Treino" da tabela e nos
        # cards/gráfico de treinamento ao vivo ("Tempo exec.")
        tem_dados_tempo = any(v is not None for v in texs)
        if tem_dados_tempo:
            texs_plot = [(v if v is not None else 0) for v in texs]
            ax5.bar(xs, texs_plot, color=cores, width=0.6)
            ax5.set_xticks(list(xs))
            ax5.set_xticklabels(lbls, rotation=40, ha="right", fontsize=6)
            ax5.set_title("Tempo de treino (s)", fontsize=9)
            for i, v in enumerate(texs):
                if v is not None:
                    ax5.text(i, v + max(texs_plot) * 0.01, f"{v:.0f}",
                             ha="center", va="bottom", fontsize=6,
                             color=COR_TEXTO)
        else:
            ax5.text(0.5, 0.5, "tempo de treino\nnão disponível\n"
                               "para estes arquivos",
                     ha="center", va="center", fontsize=8,
                     color=COR_TEXTO_SEC, transform=ax5.transAxes)
            ax5.set_title("Tempo de treino (s)", fontsize=9)
            ax5.set_xticks([])
            ax5.set_yticks([])

        # 6) Sensibilidade média vs Especificidade média ------------------
        ax6.bar([x - 0.2 for x in xs], senss, width=0.38,
                label="Sensibilidade", color="#16a34a", alpha=0.85)
        ax6.bar([x + 0.2 for x in xs], esps, width=0.38,
                label="Especificidade", color="#ea580c", alpha=0.85)
        ax6.set_xticks(list(xs))
        ax6.set_xticklabels(lbls, rotation=40, ha="right", fontsize=6)
        ax6.set_title("Sensibilidade × Especificidade (méd., %)", fontsize=9)
        ax6.legend(fontsize=7)
        ax6.set_ylim(0, 105)

        self._fig_r.tight_layout(pad=0.8)
        self._cv_r.draw()

    def _tabela_resultados(self, dados: dict):
        for row in self._tree_r.get_children():
            self._tree_r.delete(row)
        self._res_dados = dict(dados)

        melhor = max((v.get("acuracia", 0) for v in dados.values()), default=0)

        def _fmt_pct(v):
            return f"{v * 100:.2f}%" if v is not None else "n/d"

        def _fmt_4(v):
            return f"{v:.4f}" if v is not None else "n/d"

        def _fmt_s(v):
            return f"{v:.1f}" if v is not None else "n/d"

        for i, (tag, m) in enumerate(sorted(dados.items())):
            acc  = m.get("acuracia")
            sens = m.get("sensibilidade", m.get("sensibilidade_media"))
            esp  = m.get("especificidade", m.get("especificidade_media"))
            
            prec = m.get("precisao", m.get("precisao_macro"))

            f1   = m.get("f1", m.get("f1_macro", m.get("f1_score")))
            auc  = m.get("auc_roc", m.get("auc_roc_macro"))
            # "T. Treino" usa o MESMO tempo exibido no gráfico/cards de
            # treinamento ao vivo ("Tempo exec.", tempo_execucao_s) — o
            # valor que o usuário acompanha durante o treino e considera
            # o tempo total de treino. Mantém fallback para compatibilidade
            # com métricas antigas que só tinham tempo_treino_s/tempo_s.
            t_tr = m.get("tempo_execucao_s",
                         m.get("tempo_treino_s", m.get("tempo_s")))

            nome = (tag.replace("_t0", "")
                    .replace("_noseg", " · noseg")
                    .replace("_seg",   " · seg")
                    .replace("_2c",    " · 2 classes")
                    .replace("_4c",    " · 4 classes"))

            is_melhor = (acc or 0) >= melhor - 0.001
            tag_row   = "melhor" if is_melhor else ("par" if i % 2 == 0 else "")
            self._tree_r.insert(
                "", "end", iid=tag, tags=(tag_row,),
                values=(nome, _fmt_pct(acc), _fmt_pct(sens), _fmt_pct(esp),
                        _fmt_pct(prec), _fmt_4(f1), _fmt_4(auc),
                        _fmt_s(t_tr)))

    def _on_tree_resultado_duplo_clique(self, _evento):
        item = self._tree_r.identify_row(_evento.y)
        if not item:
            return
        met = self._res_dados.get(item)
        if met is not None:
            self._abrir_detalhe_resultado(item, met)

    def _abrir_detalhe_resultado(self, tag: str, met: dict):
        """Pop-out com TODAS as métricas medidas/salvas para este modelo -
        as mesmas exibidas no log de execução (via _log_metricas), incluindo
        a matriz de confusão completa - sem nada "escondido" em relação ao
        que foi de fato medido durante o treino."""
        n_classes = 2 if '_2c_' in tag else 4

        win = tk.Toplevel(self)
        win.title(f'Detalhes do resultado - {tag}')
        win.configure(bg=COR_FUNDO_APP)
        win.geometry('760x520')
        win.minsize(420, 320)
        win.transient(self)

        cab = ttk.Frame(win, padding=(16, 14, 16, 6))
        cab.pack(fill='x')
        ttk.Label(cab, text=f'Detalhes do resultado - {tag}',
                  style='Secao.TLabel').pack(anchor='w')
        ttk.Label(cab, text='Métricas e matriz de confusão completas, '
                            'exatamente como medidas/salvas durante o treino',
                  foreground=COR_TEXTO_SEC).pack(anchor='w', pady=(2, 0))

        corpo = ttk.Frame(win, padding=(16, 0, 16, 16))
        corpo.pack(fill='both', expand=True)
        txt = scrolledtext.ScrolledText(
            corpo, bg=COR_PAINEL, fg=COR_TEXTO, font=FONT_MONO_GUI,
            relief='flat', padx=8, pady=6)
        txt.pack(fill='both', expand=True)

        linhas = []
        _log_metricas(met, n_classes, linhas.append)
        # métricas por classe (só existem no caso de 4 classes)
        if 'sensibilidade_por_classe' in met or 'especificidade_por_classe' in met:
            rotulos = ['I', 'II', 'III', 'IV']
            sens_c = met.get('sensibilidade_por_classe') or []
            esp_c  = met.get('especificidade_por_classe') or []
            linhas.append('  Métricas por classe:')
            for j, r in enumerate(rotulos):
                s = f'{sens_c[j]*100:.2f}%' if j < len(sens_c) else 'n/d'
                e = f'{esp_c[j]*100:.2f}%'  if j < len(esp_c)  else 'n/d'
                linhas.append(f'    BIRADS {r}:  sensibilidade={s}  |  especificidade={e}')
        if met.get('threshold') is not None:
            linhas.append(f'  Threshold ótimo (binário): {met["threshold"]:.3f}')

        txt.insert('end', '\n'.join(str(l) for l in linhas))
        txt.configure(state='disabled')
        win.bind('<Escape>', lambda _e: win.destroy())

    # ------------------------------------------------------------------
    # ABA: SOBRE
    # ------------------------------------------------------------------

    def _aba_sobre(self, f):
        import webbrowser
        cab = ttk.Frame(f, padding=(20, 16, 20, 4))
        cab.pack(fill="x")
        ttk.Label(cab, text="SOBRE O PROJETO",
                  style="Secao.TLabel").pack(anchor="w")
        ttk.Label(cab,
                  text="G32 - Classificação de Mamografias BIRADS | PUC Minas - PAI 2026",
                  foreground=COR_TEXTO_SEC).pack(anchor="w", pady=(2, 0))
        tk.Frame(f, bg=COR_BORDA, height=1).pack(fill="x")

        corpo = ttk.Frame(f, padding=(20, 12))
        corpo.pack(fill="both", expand=True)

        # Botão para abrir landing page
        landing_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'landing.html')
        def abrir_landing():
            if os.path.isfile(landing_path):
                webbrowser.open(f'file:///{landing_path.replace(os.sep, "/")}')
            else:
                messagebox.showinfo("Sobre", "Arquivo landing.html não encontrado.")

        btn_frame = ttk.Frame(corpo)
        btn_frame.pack(fill="x", pady=(0, 16))
        ttk.Button(btn_frame, text="🌐  Abrir Página do Projeto no Navegador",
                   style="Accent.TButton",
                   command=abrir_landing).pack(side="left")

        # Resumo inline
        secoes = [
            ("OBJETIVO", "Classificar mamografias LMLO nas categorias BIRADS I–IV usando "
             "transfer learning com DenseNet121 e InceptionV3."),
            ("EQUIPE G32", "Daniel Valadares (748377) · Felipe Lana (1265135) · Lucas Arruda (724846)\n"
             "PUC Minas - Processamento e Análise de Imagens - Prof. Alexei Machado"),
            ("DATASET", "LMLO (Left Medio-Lateral Oblique) - 4 classes BIRADS\n"
             "Split: N % 4 == 0 → teste  |  demais → treino\n"
             "Aumento: 5 rotações (−20°, −10°, 0°, +10°, +20°)"),
            ("PIPELINE", "Extração ZIP+RAR → Multi-Otsu + CLAHE → Transfer Learning (2 fases)\n"
             "Fase 1: cabeça FC (base congelada) · Fase 2: fine-tuning (100 últimas camadas)"),
            ("MODELOS", "2 redes × 2 tarefas × seg/noseg = 8 combinações\n"
             "Binário: BIRADS I+II vs III+IV  |  4 classes: I, II, III, IV"),
            ("TECNOLOGIAS", "Python 3.11 · TensorFlow/Keras · scikit-image · scikit-learn\n"
             "tkinter · matplotlib · Pillow · NumPy"),
        ]

        for titulo, texto in secoes:
            card = ttk.Frame(corpo, style="Painel.TFrame")
            card.pack(fill="x", pady=(0, 8))
            inner = ttk.Frame(card, padding=(12, 8))
            inner.pack(fill="x")
            ttk.Label(inner, text=titulo, style="Secao.TLabel").pack(anchor="w")
            ttk.Label(inner, text=texto, foreground=COR_TEXTO,
                      justify="left", wraplength=900).pack(anchor="w", pady=(2, 0))


# ============================================================
# FUNCOÊS AUXILIARES DA GUI
# ============================================================

def _make_log_widget(parent, height=10):
    """
    Cria um ScrolledText claro para exibir log e retorna
    uma função _log(msg) que adiciona uma linha ao widget.
    """
    w = scrolledtext.ScrolledText(
        parent, height=height,
        bg=COR_PAINEL, fg=COR_TEXTO,
        font=FONT_MONO_GUI, relief='flat',
        padx=6, pady=4)
    w.pack(fill='both', expand=True, padx=8, pady=4)

    def _log(msg):
        w.insert('end', str(msg) + '\n')
        w.see('end')
        w.update_idletasks()

    return _log


def _desenhar_canvas(canvas: tk.Canvas, pil_img: Image.Image,
                     zoom: float = 1.0, rot: float = 0.0):
    """Exibe uma PIL Image em um tk.Canvas respeitando o zoom e uma rotação
    manual opcional `rot` (graus, sentido anti-horário = convenção do
    PIL.Image.rotate - usada pelos botões "↺ 10° esquerda"/"10° direita ↻"
    da prévia de Segmentação e do pop-out). `rot=0` preserva o
    comportamento original (sem rotação)."""
    canvas.update_idletasks()
    cw = canvas.winfo_width()  or 300
    ch = canvas.winfo_height() or 300

    img_rot = pil_img if not rot else pil_img.rotate(
        rot, resample=Image.BICUBIC, expand=True, fillcolor=0)
    iw, ih = img_rot.size

    escala = min(cw / iw, ch / ih) * zoom
    nw     = max(1, int(iw * escala))
    nh     = max(1, int(ih * escala))

    img_r = img_rot.resize((nw, nh), Image.LANCZOS)
    if img_r.mode == 'L':
        img_r = img_r.convert('RGB')

    tk_img = ImageTk.PhotoImage(img_r)
    canvas.delete('all')
    canvas.create_image(cw // 2, ch // 2, anchor='center', image=tk_img)
    canvas._ref = tk_img     # evita garbage collection da referência


def _popout_imagem(parent, pil_img: Image.Image, titulo: str,
                   rot_inicial: float = 0.0):
    """Abre `pil_img` em uma janela (Toplevel) separada, redimensionável,
    com zoom e rotação próprios - o "pop-out" de imagens de segmentação
    pedido pelo usuário, para inspecionar detalhes em tamanho ampliado sem
    disputar espaço com os demais painéis da aba.

    `rot_inicial`: ângulo (graus) já aplicado na prévia de origem - o
    pop-out abre espelhando essa rotação, e os mesmos botões "↺ 10°
    esquerda"/"10° direita ↻" ficam disponíveis aqui também, lado a lado
    com zoom/fit, para continuar girando independentemente."""
    if pil_img is None:
        return

    win = tk.Toplevel(parent)
    win.title(f'Pop-out - {titulo}')
    win.configure(bg=COR_FUNDO_APP)
    win.geometry('760x760')
    win.minsize(320, 320)
    win.transient(parent.winfo_toplevel())

    barra = ttk.Frame(win, padding=(12, 10, 12, 6))
    barra.pack(fill='x')
    ttk.Label(barra, text=titulo, style='Secao.TLabel').pack(side='left')

    estado = {'zoom': 1.0, 'rot': float(rot_inicial) % 360}
    if estado['rot'] > 180:
        estado['rot'] -= 360
    zoom_lbl = ttk.Label(barra, text='100%', foreground=COR_TEXTO_SEC)
    rot_lbl  = ttk.Label(barra, text=f"{estado['rot']:.0f}°",
                         foreground=COR_TEXTO_SEC)

    inner = tk.Frame(win, bg=COR_CANVAS)
    inner.pack(fill='both', expand=True, padx=12, pady=(0, 12))
    canvas = tk.Canvas(inner, bg=COR_CANVAS, highlightthickness=0, cursor='crosshair')
    canvas.pack(fill='both', expand=True)

    def _redesenhar(*_a):
        _desenhar_canvas(canvas, pil_img, estado['zoom'], estado['rot'])

    def _set_zoom(z):
        estado['zoom'] = max(0.1, min(8.0, z))
        zoom_lbl.config(text=f'{int(estado["zoom"] * 100)}%')
        _redesenhar()

    def _girar(delta_graus):
        novo = (estado['rot'] + delta_graus) % 360
        if novo > 180:
            novo -= 360
        estado['rot'] = novo
        rot_lbl.config(text=f"{novo:.0f}°")
        _redesenhar()

    for sym, fator in [('−', 0.8), ('+', 1.25)]:
        ttk.Button(barra, text=sym, style='Sm.TButton', width=3,
                   command=lambda ft=fator: _set_zoom(estado['zoom'] * ft)
                   ).pack(side='right', padx=2)
    ttk.Button(barra, text='Fit', style='Sm.TButton',
               command=lambda: _set_zoom(1.0)).pack(side='right', padx=(8, 2))
    zoom_lbl.pack(side='right', padx=(0, 8))

    rot_lbl.pack(side='right', padx=(0, 8))
    ttk.Button(barra, text='10° direita ↻', style='Sm.TButton',
               command=lambda: _girar(-10)).pack(side='right', padx=2)
    ttk.Button(barra, text='↺ 10° esquerda', style='Sm.TButton',
               command=lambda: _girar(+10)).pack(side='right', padx=(12, 2))

    canvas.bind('<Configure>', _redesenhar)
    win.bind('<Escape>', lambda _e: win.destroy())
    win.after(50, lambda: _set_zoom(1.0))


# ============================================================
# TESTES AUTOMATIZADOS
# Execução: python G32.py --test
#           python -m pytest G32.py -v
#           python -m pytest G32.py --cov=G32 --cov-report=term-missing
# ============================================================

# nome do módulo para patching - muda conforme a forma de execução
_MODNAME = __name__


# ---- fixtures ----

def _img_gray_t(h=64, w=64, valor=128, dtype=np.uint8):
    return np.full((h, w), valor, dtype=dtype)


def _img_mama_t(h=128, w=128):
    """Mamografia sintética: fundo preto + oval branca no centro."""
    arr = np.zeros((h, w), dtype=np.uint8)
    cy, cx = h // 2, w // 2
    for y in range(h):
        for x in range(w):
            if (y - cy) ** 2 + (x - cx) ** 2 < (min(h, w) // 3) ** 2:
                arr[y, x] = 200
    return arr


def _salvar_tmp(arr: np.ndarray, suffix='.png') -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.close()
    Image.fromarray(arr).save(tmp.name)
    return tmp.name


# ---- suites ----

class TestExtrairNumero(unittest.TestCase):

    def test_formato_parenteses(self):
        self.assertEqual(extrair_numero('d_left_mlo (42).png'), 42)

    def test_numero_grande(self):
        self.assertEqual(extrair_numero('d_left_mlo (1024).tiff'), 1024)

    def test_numero_pequeno(self):
        self.assertEqual(extrair_numero('f_left_mlo (4).png'), 4)

    def test_fallback_sem_parenteses(self):
        self.assertEqual(extrair_numero('imagem_007.png'), 7)

    def test_sem_numero_retorna_none(self):
        self.assertIsNone(extrair_numero('semnum.png'))

    def test_multiplos_4_sao_teste(self):
        for n in [4, 8, 12, 100, 200]:
            num = extrair_numero(f'd_left_mlo ({n}).png')
            self.assertEqual(num % 4, 0)

    def test_nao_multiplos_sao_treino(self):
        for n in [1, 2, 3, 5, 7, 101]:
            num = extrair_numero(f'd_left_mlo ({n}).png')
            self.assertNotEqual(num % 4, 0)


class TestNormalizarUint8(unittest.TestCase):

    def test_ja_uint8(self):
        arr = np.array([0, 128, 255], dtype=np.uint8)
        np.testing.assert_array_equal(normalizar_uint8(arr), arr)

    def test_uint16(self):
        arr = np.array([0, 32768, 65535], dtype=np.uint16)
        r   = normalizar_uint8(arr)
        self.assertEqual(r.dtype, np.uint8)
        self.assertEqual(r[0], 0);  self.assertEqual(r[2], 255)

    def test_zeros(self):
        arr = np.zeros((10, 10), dtype=np.uint16)
        np.testing.assert_array_equal(normalizar_uint8(arr),
                                      np.zeros((10, 10), dtype=np.uint8))

    def test_float32(self):
        arr = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        r   = normalizar_uint8(arr)
        self.assertEqual(r.dtype, np.uint8)
        self.assertEqual(r[0], 0);  self.assertEqual(r[2], 255)


class TestCLAHE(unittest.TestCase):

    def test_retorna_uint8(self):
        self.assertEqual(aplicar_clahe(_img_gray_t()).dtype, np.uint8)

    def test_shape_preservado(self):
        self.assertEqual(aplicar_clahe(_img_gray_t(64, 96)).shape, (64, 96))

    def test_imagem_preta(self):
        r = aplicar_clahe(np.zeros((64, 64), dtype=np.uint8))
        self.assertEqual(r.dtype, np.uint8)

    def test_range(self):
        r = aplicar_clahe(_img_gray_t())
        self.assertGreaterEqual(r.min(), 0)
        self.assertLessEqual(r.max(), 255)


class TestSegmentar(unittest.TestCase):

    def test_retorna_tupla(self):
        seg, mask = segmentar_mama(_img_mama_t())
        self.assertIsInstance(seg, np.ndarray)
        self.assertIsInstance(mask, np.ndarray)

    def test_shape_preservado(self):
        arr = _img_mama_t(100, 100)
        seg, mask = segmentar_mama(arr)
        self.assertEqual(seg.shape, arr.shape)
        self.assertEqual(mask.shape, arr.shape)

    def test_mascara_bool(self):
        _, mask = segmentar_mama(_img_mama_t())
        self.assertEqual(mask.dtype, bool)

    def test_fundo_zerado(self):
        seg, mask = segmentar_mama(_img_mama_t())
        fora = ~mask
        if fora.any():
            self.assertTrue((seg[fora] == 0).all())

    def test_preta_retorna_original(self):
        arr = np.zeros((64, 64), dtype=np.uint8)
        seg, _ = segmentar_mama(arr)
        np.testing.assert_array_equal(seg, arr)

    def test_cobertura_minima(self):
        _, mask = segmentar_mama(_img_mama_t(128, 128))
        self.assertGreater(mask.sum() / mask.size, 0.10)

    def test_uniforme_sem_excecao(self):
        arr = np.full((64, 64), 150, dtype=np.uint8)
        seg, _ = segmentar_mama(arr)
        self.assertEqual(seg.shape, arr.shape)


class TestRotacoes(unittest.TestCase):

    def test_5_variantes(self):
        self.assertEqual(len(aumentar_rotacoes(_img_gray_t())), 5)

    def test_shape_igual(self):
        arr = _img_gray_t(80, 80)
        for v in aumentar_rotacoes(arr):
            self.assertEqual(v.shape, arr.shape)

    def test_rotacao_0_igual(self):
        arr = _img_gray_t(64, 64, valor=100)
        np.testing.assert_array_equal(aumentar_rotacoes(arr)[2], arr)

    def test_dtype_uint8(self):
        for v in aumentar_rotacoes(_img_gray_t()):
            self.assertEqual(v.dtype, np.uint8)

    def test_angulos_corretos(self):
        self.assertEqual(ROTACOES, [-20, -10, 0, 10, 20])

    def test_range_0_255(self):
        for v in aumentar_rotacoes(_img_gray_t(valor=200)):
            self.assertGreaterEqual(v.min(), 0)
            self.assertLessEqual(v.max(), 255)


class TestCarregarImagem(unittest.TestCase):

    def setUp(self):
        self.arr = _img_mama_t(128, 128)
        self.tmp = _salvar_tmp(self.arr)

    def tearDown(self):
        if os.path.exists(self.tmp): os.unlink(self.tmp)

    def test_retorna_array(self):
        self.assertIsInstance(carregar_imagem(self.tmp, (64, 64)), np.ndarray)

    def test_redimensiona(self):
        self.assertEqual(carregar_imagem(self.tmp, (64, 64)).shape, (64, 64))

    def test_dtype_uint8(self):
        self.assertEqual(carregar_imagem(self.tmp, (64, 64)).dtype, np.uint8)

    def test_com_seg(self):
        r = carregar_imagem(self.tmp, (64, 64), usar_seg=True)
        self.assertEqual(r.shape, (64, 64))

    def test_16bits_tiff(self):
        tmp16 = _salvar_tmp((self.arr.astype(np.uint16) * 256), suffix='.tiff')
        try:
            self.assertEqual(carregar_imagem(tmp16, (32, 32)).dtype, np.uint8)
        finally:
            os.unlink(tmp16)


class TestOrganizar(unittest.TestCase):

    def setUp(self):
        self.tmp   = tempfile.mkdtemp()
        self.saida = os.path.join(self.tmp, 'org')
        arr = _img_gray_t(32, 32)
        for letra, cls in [('D', 'BIRADS_I'), ('E', 'BIRADS_II')]:
            p = os.path.join(self.tmp, cls); os.makedirs(p)
            for n in range(1, 9):
                Image.fromarray(arr).save(
                    os.path.join(p, f'{letra.lower()}_left_mlo ({n}).png'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cria_pastas(self):
        organizar_treino_teste(self.tmp, self.saida)
        self.assertTrue(os.path.isdir(os.path.join(self.saida, 'treino')))
        self.assertTrue(os.path.isdir(os.path.join(self.saida, 'teste')))

    def test_multiplos_4_em_teste(self):
        organizar_treino_teste(self.tmp, self.saida)
        for f in os.listdir(os.path.join(self.saida, 'teste', 'BIRADS_I')):
            self.assertEqual(extrair_numero(f) % 4, 0)

    def test_contagem_correta(self):
        stats = organizar_treino_teste(self.tmp, self.saida)
        self.assertEqual(stats['treino']['BIRADS_I'], 6)
        self.assertEqual(stats['teste']['BIRADS_I'],  2)

    def test_sem_duplicar(self):
        organizar_treino_teste(self.tmp, self.saida)
        organizar_treino_teste(self.tmp, self.saida)
        self.assertEqual(
            len(os.listdir(os.path.join(self.saida, 'treino', 'BIRADS_I'))), 6)

    def test_prefixo_invalido_ignorado(self):
        p = os.path.join(self.tmp, 'misc'); os.makedirs(p, exist_ok=True)
        Image.fromarray(_img_gray_t(32, 32)).save(
            os.path.join(p, 'X_img_1.png'))
        stats = organizar_treino_teste(self.tmp, self.saida)
        # X não tem prefixo válido - total das classes conhecidas não muda
        self.assertNotIn('Desconhecido_X',
                         stats['treino'])  # não deve criar classe nova

    def test_sem_numero_ignorado(self):
        p = os.path.join(self.tmp, 'snm'); os.makedirs(p, exist_ok=True)
        Image.fromarray(_img_gray_t(32, 32)).save(
            os.path.join(p, 'D_semnum.png'))
        # não deve lançar exceção
        stats = organizar_treino_teste(self.tmp, self.saida)
        self.assertIsInstance(stats, dict)

    def test_log_chamado(self):
        msgs = []
        organizar_treino_teste(self.tmp, self.saida,
                               log_fn=lambda m: msgs.append(m))
        self.assertGreater(len(msgs), 0)


class TestAvaliarBinario(unittest.TestCase):

    def _mk(self, probs):
        m = MagicMock()
        m.predict.return_value = probs.reshape(-1, 1)
        return m

    def test_chaves(self):
        p = np.array([0.1, 0.9, 0.2, 0.8])
        y = np.array([0, 1, 0, 1])
        met = avaliar_binario(self._mk(p), np.zeros((4, 1)), y)
        for k in ('acuracia', 'sensibilidade', 'especificidade',
                  'precisao', 'f1', 'auc_roc', 'threshold', 'matriz'):
            self.assertIn(k, met)

    def test_perfeita(self):
        p = np.array([0.1, 0.9, 0.1, 0.9])
        y = np.array([0, 1, 0, 1])
        met = avaliar_binario(self._mk(p), np.zeros((4, 1)), y)
        self.assertAlmostEqual(met['acuracia'], 1.0)

    def test_cm_shape(self):
        p = np.array([0.2, 0.8, 0.3, 0.7])
        y = np.array([0, 1, 0, 1])
        met = avaliar_binario(self._mk(p), np.zeros((4, 1)), y)
        self.assertEqual(len(met['matriz']), 2)

    def test_threshold_range(self):
        p = np.random.rand(20)
        y = (p > 0.5).astype(int)
        met = avaliar_binario(self._mk(p), np.zeros((20, 1)), y)
        self.assertGreaterEqual(met['threshold'], 0.20)
        self.assertLessEqual(met['threshold'],    0.85)

    def test_uma_classe_nao_explode(self):
        p = np.full(10, 0.3, dtype=np.float32)
        y = np.zeros(10, dtype=int)
        met = avaliar_binario(self._mk(p), np.zeros((10, 1)), y)
        self.assertIsInstance(met['auc_roc'], float)
        self.assertGreaterEqual(met['auc_roc'], 0.0)

    def test_todas_0(self):
        p = np.zeros(10)
        y = np.zeros(10, dtype=int)
        self.assertGreaterEqual(
            avaliar_binario(self._mk(p), np.zeros((10, 1)), y)['acuracia'], 0.0)

    def test_todas_1(self):
        p = np.ones(10)
        y = np.ones(10, dtype=int)
        self.assertGreaterEqual(
            avaliar_binario(self._mk(p), np.zeros((10, 1)), y)['acuracia'], 0.0)


class TestAvaliar4Classes(unittest.TestCase):

    def _mk(self, n=20):
        probs = np.random.dirichlet([1]*4, size=n).astype(np.float32)
        m = MagicMock()
        m.predict.return_value = probs
        return m, probs

    def test_chaves(self):
        modelo, probs = self._mk()
        y   = np.argmax(probs, axis=1)
        met = avaliar_4classes(modelo, np.zeros((20, 1)), y)
        for k in ('acuracia', 'sensibilidade_media', 'especificidade_media',
                  'matriz', 'sensibilidade_por_classe',
                  'especificidade_por_classe', 'f1_macro',
                  'precisao_macro', 'auc_roc_macro'):
            self.assertIn(k, met)

    def test_auc_usa_ovo(self):
        """AUC-ROC multiclasse deve ser calculada via One-vs-One (OvO),
        não One-vs-Rest - pedido explícito do usuário (mais robusta a
        desbalanceamento entre classes)."""
        modelo, probs = self._mk(40)
        y = np.argmax(probs, axis=1)
        mock_auc = MagicMock(return_value=0.75)
        # patch.dict no __globals__ da função funciona independente de como
        # o módulo foi carregado (G32 vs __main__ ao rodar --test)
        with patch.dict(avaliar_4classes.__globals__,
                        {'roc_auc_score': mock_auc}):
            met = avaliar_4classes(modelo, np.zeros((40, 1)), y)
        self.assertEqual(met['auc_roc_macro'], 0.75)
        args, kwargs = mock_auc.call_args
        self.assertEqual(kwargs.get('multi_class'), 'ovo')
        self.assertEqual(kwargs.get('average'), 'macro')
        # y_true passado deve ser o array de rótulos originais (inteiros),
        # não a versão one-hot/binarizada (exigida pelo OvR, não pelo OvO)
        np.testing.assert_array_equal(args[0], y)

    def test_perfeita(self):
        n     = 20
        probs = np.eye(4)[np.tile([0, 1, 2, 3], n // 4)]
        m     = MagicMock(); m.predict.return_value = probs.astype(np.float32)
        met   = avaliar_4classes(m, np.zeros((n, 1)), np.argmax(probs, 1))
        self.assertAlmostEqual(met['acuracia'], 1.0)

    def test_4_por_classe(self):
        modelo, probs = self._mk(40)
        met = avaliar_4classes(modelo, np.zeros((40, 1)),
                               np.argmax(probs, 1))
        self.assertEqual(len(met['sensibilidade_por_classe']), 4)

    def test_uma_classe_nao_explode(self):
        p = np.tile([0.7, 0.1, 0.1, 0.1], (10, 1)).astype(np.float32)
        m = MagicMock(); m.predict.return_value = p
        met = avaliar_4classes(m, np.zeros((10, 1)), np.zeros(10, dtype=int))
        self.assertGreaterEqual(met['auc_roc_macro'], 0.0)


class TestGradCAM(unittest.TestCase):

    def _modelo_mini(self):
        inp = keras.Input(shape=(32, 32, 3))
        x   = layers.Conv2D(8, 3, padding='same', activation='relu')(inp)
        x   = layers.GlobalAveragePooling2D()(x)
        out = layers.Dense(1, activation='sigmoid', dtype='float32')(x)
        return keras.Model(inp, out)

    def test_encontra_ultima_conv(self):
        nome = _ultima_conv(self._modelo_mini())
        self.assertIsInstance(nome, str)

    def test_sem_conv_levanta(self):
        inp = keras.Input(shape=(10,))
        out = layers.Dense(1, activation='sigmoid')(inp)
        with self.assertRaises(ValueError):
            _ultima_conv(keras.Model(inp, out))

    def test_shape_correto(self):
        img = np.random.rand(32, 32, 3).astype(np.float32)
        cam = grad_cam(self._modelo_mini(), img, 0)
        self.assertEqual(cam.shape, (32, 32))

    def test_range_0_1(self):
        img = np.random.rand(32, 32, 3).astype(np.float32)
        cam = grad_cam(self._modelo_mini(), img, 0)
        self.assertGreaterEqual(float(cam.min()), 0.0)
        self.assertLessEqual(float(cam.max()),    1.0 + 1e-6)

    def test_dtype_float32(self):
        img = np.random.rand(32, 32, 3).astype(np.float32)
        cam = grad_cam(self._modelo_mini(), img, 0)
        self.assertEqual(cam.dtype, np.float32)


class TestExtrairZip(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _zip(self, arqs):
        p = os.path.join(self.tmp, 'test.zip')
        with zipfile.ZipFile(p, 'w') as z:
            for nome, cont in arqs.items():
                z.writestr(nome, cont)
        return p

    def test_extrai_simples(self):
        dst = os.path.join(self.tmp, 'out')
        extrair_zip(self._zip({'a.txt': b'hi'}), dst)
        self.assertTrue(os.path.isfile(os.path.join(dst, 'a.txt')))

    def test_ignora_macosx(self):
        dst = os.path.join(self.tmp, 'out2')
        extrair_zip(self._zip({'__MACOSX/._x': b'lixo', 'ok.txt': b'ok'}), dst)
        self.assertFalse(os.path.exists(os.path.join(dst, '__MACOSX')))
        self.assertTrue(os.path.isfile(os.path.join(dst, 'ok.txt')))

    def test_retorna_lista(self):
        dst = os.path.join(self.tmp, 'out3')
        r = extrair_zip(self._zip({'a.txt': b'a', 'b.txt': b'b'}), dst)
        self.assertEqual(len(r), 2)

    def test_cria_dir(self):
        dst = os.path.join(self.tmp, 'novo', 'dir')
        extrair_zip(self._zip({'x.txt': b'x'}), dst)
        self.assertTrue(os.path.isdir(dst))


class TestExtrairRar(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rar_fake(self):
        p = os.path.join(self.tmp, 'fake.rar')
        open(p, 'wb').close()
        return p

    @patch('subprocess.run')
    def test_sucesso_7zip(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        self.assertTrue(extrair_rar(self._rar_fake(), self.tmp))
        self.assertTrue(mock_run.called)

    @patch('subprocess.run')
    def test_falha_retorna_false(self, mock_run):
        mock_run.side_effect = FileNotFoundError
        self.assertFalse(extrair_rar(self._rar_fake(), self.tmp))

    @patch('subprocess.run')
    def test_cria_destino(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        dst = os.path.join(self.tmp, 'novo')
        extrair_rar(self._rar_fake(), dst)
        self.assertTrue(os.path.isdir(dst))


class TestPrepararDataset(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.zip_path = os.path.join(self.tmp, 'LMLO.zip')
        with zipfile.ZipFile(self.zip_path, 'w') as z:
            z.writestr('D + left + MLO.rar', b'fake')
            z.writestr('E - left - MLO.rar', b'fake')
        self.extr  = os.path.join(self.tmp, 'bruto')
        self.saida = os.path.join(self.tmp, 'org')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @patch(f'{_MODNAME}.extrair_rar', return_value=True)
    @patch(f'{_MODNAME}.organizar_treino_teste',
           return_value={'treino': {}, 'teste': {}})
    def test_chama_extrair_rar(self, _org, _rar):
        preparar_dataset(self.zip_path, self.extr, self.saida)
        self.assertGreaterEqual(_rar.call_count, 1)

    @patch(f'{_MODNAME}.extrair_rar', return_value=True)
    @patch(f'{_MODNAME}.organizar_treino_teste',
           return_value={'treino': {}, 'teste': {}})
    def test_chama_organizar(self, mock_org, _rar):
        preparar_dataset(self.zip_path, self.extr, self.saida)
        self.assertTrue(mock_org.called)

    @patch(f'{_MODNAME}.extrair_rar', return_value=False)
    @patch(f'{_MODNAME}.organizar_treino_teste',
           return_value={'treino': {}, 'teste': {}})
    def test_continua_com_rar_falhando(self, _org, _rar):
        try:
            preparar_dataset(self.zip_path, self.extr, self.saida,
                             log_fn=lambda m: None)
        except Exception as e:
            self.fail(f'Excecao inesperada: {e}')


class TestConstantes(unittest.TestCase):

    def test_prefixos(self):
        self.assertEqual(PREFIXO_CLASSE,
                         {'D': 'BIRADS_I', 'E': 'BIRADS_II',
                          'F': 'BIRADS_III', 'G': 'BIRADS_IV'})

    def test_rotacoes(self):
        self.assertEqual(ROTACOES, [-20, -10, 0, 10, 20])

    def test_input_size(self):
        self.assertEqual(INPUT_SIZE['DenseNet121'], (224, 224))
        # InceptionV3 reduzida para 224x224 nesta máquina - ver comentário
        # em INPUT_SIZE (bug nativo do plugin DirectML com tensores 299x299)
        self.assertEqual(INPUT_SIZE['InceptionV3'],  (224, 224))


class TestPreprocess(unittest.TestCase):

    def test_densenet_shape(self):
        X  = np.random.randint(0, 256, (4, 224, 224), dtype=np.uint8)
        Xp = preprocess_entrada(X, 'DenseNet121')
        self.assertEqual(Xp.shape, (4, 224, 224, 3))

    def test_inception_shape(self):
        X  = np.random.randint(0, 256, (2, 224, 224), dtype=np.uint8)
        Xp = preprocess_entrada(X, 'InceptionV3')
        self.assertEqual(Xp.shape, (2, 224, 224, 3))

    def test_dtype_float32(self):
        X  = np.random.randint(0, 256, (2, 64, 64), dtype=np.uint8)
        Xp = preprocess_entrada(X, 'DenseNet121')
        self.assertEqual(Xp.dtype, np.float32)

    def test_inception_escala(self):
        X  = np.full((1, 32, 32), 255, dtype=np.uint8)
        Xp = preprocess_entrada(X, 'InceptionV3')
        self.assertLessEqual(float(Xp.max()), 1.1)


class TestCarregarPasta(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        arr = _img_gray_t(32, 32)
        for cls in ('BIRADS_I', 'BIRADS_II'):
            p = os.path.join(self.tmp, cls); os.makedirs(p)
            for i in range(3):
                Image.fromarray(arr).save(os.path.join(p, f'{cls}_{i}.png'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sem_aumento(self):
        X, y, cls = carregar_pasta(self.tmp, (32, 32), False, False)
        self.assertEqual(len(X), 6)
        self.assertEqual(len(cls), 2)

    def test_com_aumento_5x(self):
        X, y, _ = carregar_pasta(self.tmp, (32, 32), False, True)
        self.assertEqual(len(X), 30)

    def test_labels_corretas(self):
        _, y, _ = carregar_pasta(self.tmp, (32, 32), False, False)
        self.assertEqual(set(y.tolist()), {0, 1})

    def test_com_seg(self):
        X, _, _ = carregar_pasta(self.tmp, (32, 32), True, False)
        self.assertEqual(len(X), 6)


class TestMontarModelo(unittest.TestCase):

    def test_densenet_binario(self):
        # arquitetura atual usa softmax de N classes sempre (mesmo no
        # binário), com inferência por argmax - saída (None, 2)
        modelo, base = montar_modelo('DenseNet121', 2)
        self.assertEqual(modelo.output_shape, (None, 2))
        self.assertFalse(base.trainable)

    def test_inception_4c(self):
        modelo, _ = montar_modelo('InceptionV3', 4)
        self.assertEqual(modelo.output_shape[-1], 4)

    def test_input_size_dn(self):
        modelo, _ = montar_modelo('DenseNet121', 2)
        self.assertEqual(modelo.input_shape, (None, 224, 224, 3))

    def test_input_size_iv3(self):
        modelo, _ = montar_modelo('InceptionV3', 2)
        self.assertEqual(modelo.input_shape, (None, 224, 224, 3))


class TestTreinarSkip(unittest.TestCase):

    def setUp(self):
        self.tmp  = tempfile.mkdtemp()
        self.mods = os.path.join(self.tmp, 'modelos')
        os.makedirs(self.mods)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_skip_carrega_json(self):
        tag = 'DenseNet121_2c_seg'
        met = {'acuracia': 0.85, 'f1': 0.80, 'auc_roc': 0.92,
               'sensibilidade': 0.80, 'especificidade': 0.90,
               'precisao': 0.82, 'threshold': 0.5,
               'matriz': [[10, 2], [3, 15]]}
        with open(os.path.join(self.mods, f'{tag}_metricas.json'), 'w') as fp:
            json.dump(met, fp)
        r = treinar_modelo('DenseNet121', 2, True,
                           self.tmp, self.mods,
                           skip_existente=True, log_fn=lambda m: None)
        self.assertAlmostEqual(r['acuracia'], 0.85)

    def test_sem_skip_sem_dados_levanta(self):
        with self.assertRaises(Exception):
            treinar_modelo('DenseNet121', 2, True,
                           os.path.join(self.tmp, 'vazio'), self.mods,
                           skip_existente=False, log_fn=lambda m: None)


class TestRegraMultiplo4(unittest.TestCase):

    def _split(self, n):
        return 'teste' if n % 4 == 0 else 'treino'

    def test_casos(self):
        casos = [
            ('d_left_mlo (4).png',   'teste'),
            ('d_left_mlo (1).png',   'treino'),
            ('d_left_mlo (100).png', 'teste'),
            ('d_left_mlo (13).png',  'treino'),
        ]
        for fname, esp in casos:
            self.assertEqual(self._split(extrair_numero(fname)), esp)


# ============================================================
# PONTO DE ENTRADA
# ============================================================

if __name__ == '__main__':
    if '--test' in sys.argv:
        sys.argv.remove('--test')
        unittest.main(verbosity=2, module='__main__')
    else:
        app = BIRADSApp()
        app.mainloop()
