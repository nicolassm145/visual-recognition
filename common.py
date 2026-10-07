"""Código compartilhado: features, reamostragem temporal e a TCN."""
import numpy as np
import torch
import torch.nn as nn

T = 32               # nº de passos temporais que a rede enxerga
N_FEATURES = 66      # 63 (forma da mão) + 3 (trajetória do pulso)


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def resample(seq: np.ndarray, t_out: int = T) -> np.ndarray:
    """Interpola linearmente uma sequência (n, F) para (t_out, F)."""
    n = len(seq)
    if n == t_out:
        return seq.astype(np.float32)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, t_out)
    out = np.stack([np.interp(dst, src, seq[:, i]) for i in range(seq.shape[1])], axis=1)
    return out.astype(np.float32)


def landmarks_to_features(lm: np.ndarray) -> np.ndarray:
    """
    lm: (n, 21, 3) landmarks do MediaPipe (x, y normalizados na imagem; z relativo ao pulso).
    Retorna (n, 66):
      - forma: cada landmark menos o pulso, dividido pelo tamanho da mão
        (invariante a posição na imagem e distância da câmera)
      - trajetória: posição do pulso menos sua média na janela, na mesma escala
        (é isso que carrega o movimento de letras como J e Z)
    """
    n = len(lm)
    wrist = lm[:, 0, :]
    # tamanho da mão = distância pulso -> base do dedo médio (landmark 9), mediana na janela
    size = float(np.median(np.linalg.norm(lm[:, 9, :2] - lm[:, 0, :2], axis=1)))
    size = max(size, 1e-3)
    shape = (lm - wrist[:, None, :]) / size
    traj = (wrist - wrist.mean(axis=0, keepdims=True)) / size
    return np.concatenate([shape.reshape(n, 63), traj], axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# TCN (Bai et al., 2018): convoluções causais dilatadas + conexões residuais
# --------------------------------------------------------------------------
class Chomp1d(nn.Module):
    """Remove o padding à direita para a convolução ser causal."""
    def __init__(self, k: int):
        super().__init__()
        self.k = k

    def forward(self, x):
        return x[:, :, :-self.k] if self.k > 0 else x


class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        pad = (k - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.BatchNorm1d(c_out), nn.ReLU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.net(x) + self.skip(x))


class TCN(nn.Module):
    def __init__(self, n_in=N_FEATURES, n_classes=5, channels=64, levels=4, k=3, dropout=0.2):
        super().__init__()
        blocks = []
        for i in range(levels):  # dilatações 1, 2, 4, 8
            blocks.append(TemporalBlock(n_in if i == 0 else channels, channels, k, 2 ** i, dropout))
        self.tcn = nn.Sequential(*blocks)
        self.fc = nn.Linear(channels, n_classes)

    def forward(self, x):          # x: (B, T, F)
        y = self.tcn(x.transpose(1, 2))   # (B, C, T)
        return self.fc(y[:, :, -1])       # último passo vê toda a janela (campo receptivo > T)
