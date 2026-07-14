import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ---------- CONFIGURAÇÃO ----------
PASTA_LANDMARKS = "dataset_landmarks"
CLASSES = ["J", "Z"]          # ordem define o rótulo: J=0, Z=1
TAMANHO_JANELA = 90           # todo vídeo será cortado/preenchido para esse nº de frames
NUM_LANDMARKS = 21
COORDENADAS = 3                # x, y, z
CANAIS_ENTRADA = NUM_LANDMARKS * COORDENADAS  # 63 - achatamos (21,3) em um vetor só
EPOCAS = 50
TAMANHO_LOTE = 8
TAXA_APRENDIZADO = 1e-3
SEMENTE = 42
# -----------------------------------


# ---------- 1. CARREGAMENTO E PADRONIZAÇÃO DAS SEQUÊNCIAS ----------

def ajustar_tamanho(sequencia, tamanho_alvo):
    """
    Corta ou preenche a sequência para ter exatamente `tamanho_alvo` frames.
      - Se for mais longa: corta o excedente do final.
      - Se for mais curta: repete o último frame até completar
        (repetir o último frame é mais neutro que zerar, já que
        normalmente o último frame é a mão parada ao fim do gesto).
    """
    num_frames = sequencia.shape[0]

    if num_frames >= tamanho_alvo:
        return sequencia[:tamanho_alvo]

    faltam = tamanho_alvo - num_frames
    ultimo_frame = sequencia[-1:]
    preenchimento = np.repeat(ultimo_frame, faltam, axis=0)
    return np.concatenate([sequencia, preenchimento], axis=0)


def carregar_dataset():
    """
    Percorre dataset_landmarks/<LETRA>/*.npy, ajusta cada sequência
    para TAMANHO_JANELA frames, achata os landmarks (21,3) -> (63,)
    por frame, e monta os arrays X (entradas) e y (rótulos).
    """
    X, y = [], []

    for indice_classe, letra in enumerate(CLASSES):
        pasta_letra = os.path.join(PASTA_LANDMARKS, letra)
        if not os.path.isdir(pasta_letra):
            raise FileNotFoundError(
                f"Pasta '{pasta_letra}' não encontrada. Rode o passo4 antes."
            )

        arquivos = sorted(f for f in os.listdir(pasta_letra) if f.endswith(".npy"))
        print(f"Carregando {len(arquivos)} sequência(s) da letra '{letra}'...")

        for nome_arquivo in arquivos:
            caminho = os.path.join(pasta_letra, nome_arquivo)
            sequencia = np.load(caminho)              # (frames, 21, 3)
            sequencia = ajustar_tamanho(sequencia, TAMANHO_JANELA)
            sequencia = sequencia.reshape(TAMANHO_JANELA, -1)  # (frames, 63)

            X.append(sequencia)
            y.append(indice_classe)

    X = np.array(X, dtype=np.float32)   # (num_amostras, frames, 63)
    y = np.array(y, dtype=np.int64)     # (num_amostras,)
    return X, y


class DatasetLibras(Dataset):
    """Wrapper simples para X, y virarem algo que o DataLoader entende."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        # TCN em PyTorch (Conv1d) espera (canais, comprimento),
        # então transpomos de (frames, canais) para (canais, frames)
        sequencia = self.X[idx].transpose(0, 1)  # (63, frames)
        return sequencia, self.y[idx]


# ---------- 2. ARQUITETURA TCN (Bai et al., 2018) ----------

class RemoverPadding(nn.Module):
    """
    A convolução causal do PyTorch adiciona padding nos dois lados
    para manter o tamanho da sequência. Esse módulo remove o
    padding "do futuro" que sobra no final, garantindo que a saída
    no instante t só dependa de informação até o instante t
    (causalidade: sem olhar pra frente no tempo).
    """
    def __init__(self, tamanho_corte):
        super().__init__()
        self.tamanho_corte = tamanho_corte

    def forward(self, x):
        return x[:, :, :-self.tamanho_corte] if self.tamanho_corte > 0 else x


class BlocoTemporal(nn.Module):
    """
    Um bloco residual da TCN: duas convoluções causais dilatadas,
    seguidas de ReLU e dropout, com uma conexão residual somando a
    entrada à saída (facilita o treinamento de redes mais profundas).
    """
    def __init__(self, canais_entrada, canais_saida, tamanho_kernel, dilatacao, dropout=0.2):
        super().__init__()
        padding = (tamanho_kernel - 1) * dilatacao

        self.conv1 = nn.Conv1d(canais_entrada, canais_saida, tamanho_kernel,
                                padding=padding, dilation=dilatacao)
        self.corte1 = RemoverPadding(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(canais_saida, canais_saida, tamanho_kernel,
                                padding=padding, dilation=dilatacao)
        self.corte2 = RemoverPadding(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # se o número de canais mudar, usa uma conv 1x1 pra ajustar
        # a entrada antes de somar na conexão residual
        self.ajuste_residual = (
            nn.Conv1d(canais_entrada, canais_saida, 1)
            if canais_entrada != canais_saida else None
        )
        self.relu_final = nn.ReLU()

    def forward(self, x):
        saida = self.dropout1(self.relu1(self.corte1(self.conv1(x))))
        saida = self.dropout2(self.relu2(self.corte2(self.conv2(saida))))
        residual = x if self.ajuste_residual is None else self.ajuste_residual(x)
        return self.relu_final(saida + residual)


class TCN(nn.Module):
    """
    Empilha vários BlocoTemporal, dobrando a dilatação a cada
    camada (1, 2, 4, 8...). Isso faz o "campo receptivo" crescer
    exponencialmente, permitindo que camadas mais profundas
    enxerguem padrões de longo prazo na sequência (importante pra
    capturar o arco inteiro do movimento de um J ou Z).
    """
    def __init__(self, canais_entrada, canais_por_camada, tamanho_kernel=3, dropout=0.2, num_classes=2):
        super().__init__()
        camadas = []
        canais_anteriores = canais_entrada

        for i, canais_atual in enumerate(canais_por_camada):
            dilatacao = 2 ** i
            camadas.append(
                BlocoTemporal(canais_anteriores, canais_atual, tamanho_kernel,
                               dilatacao, dropout)
            )
            canais_anteriores = canais_atual

        self.rede_temporal = nn.Sequential(*camadas)
        self.classificador = nn.Linear(canais_por_camada[-1], num_classes)

    def forward(self, x):
        # x: (lote, canais_entrada, frames)
        saida = self.rede_temporal(x)          # (lote, canais_finais, frames)
        ultimo_instante = saida[:, :, -1]      # usa só o último instante temporal
        return self.classificador(ultimo_instante)


# ---------- 3. TREINAMENTO ----------

def treinar():
    torch.manual_seed(SEMENTE)

    X, y = carregar_dataset()
    print(f"\nDataset carregado: {X.shape[0]} amostras, "
          f"{TAMANHO_JANELA} frames, {CANAIS_ENTRADA} canais por frame.\n")

    X_treino, X_val, y_treino, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEMENTE, stratify=y
    )

    loader_treino = DataLoader(
        DatasetLibras(X_treino, y_treino), batch_size=TAMANHO_LOTE, shuffle=True
    )
    loader_val = DataLoader(
        DatasetLibras(X_val, y_val), batch_size=TAMANHO_LOTE, shuffle=False
    )

    modelo = TCN(
        canais_entrada=CANAIS_ENTRADA,
        canais_por_camada=[32, 32, 32],  # 3 camadas: dilatação 1, 2, 4
        tamanho_kernel=3,
        dropout=0.2,
        num_classes=len(CLASSES),
    )

    otimizador = torch.optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO)
    funcao_perda = nn.CrossEntropyLoss()

    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        perda_total = 0.0

        for entradas, rotulos in loader_treino:
            otimizador.zero_grad()
            saidas = modelo(entradas)
            perda = funcao_perda(saidas, rotulos)
            perda.backward()
            otimizador.step()
            perda_total += perda.item() * entradas.size(0)

        perda_media = perda_total / len(loader_treino.dataset)
        acuracia_val = avaliar(modelo, loader_val)

        print(f"Época {epoca:02d}/{EPOCAS} - perda treino: {perda_media:.4f} "
              f"- acurácia validação: {acuracia_val:.1%}")

    caminho_modelo = "tcn_piloto_j_z.pt"
    torch.save(modelo.state_dict(), caminho_modelo)
    print(f"\nModelo salvo em '{caminho_modelo}'.")


def avaliar(modelo, loader):
    modelo.eval()
    acertos, total = 0, 0
    with torch.no_grad():
        for entradas, rotulos in loader:
            saidas = modelo(entradas)
            previsoes = saidas.argmax(dim=1)
            acertos += (previsoes == rotulos).sum().item()
            total += rotulos.size(0)
    return acertos / total if total else 0.0


if __name__ == "__main__":
    treinar()