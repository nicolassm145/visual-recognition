"""
Etapa 2: treina a TCN nas sequências de landmarks e avalia no conjunto de teste.

Uso:  python train.py
      python train.py --window-seconds 1.2 --epochs 200
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from common import N_FEATURES, T, TCN, landmarks_to_features, resample


def augment(lm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aumento de dados direto nos landmarks (n,21,3)."""
    n = len(lm)
    # 1) recorte temporal aleatório (80-100% do clipe) -> varia velocidade/enquadramento
    length = max(8, int(n * rng.uniform(0.8, 1.0)))
    start = rng.integers(0, n - length + 1)
    lm = lm[start:start + length].copy()
    # 2) pequena rotação no plano da imagem (+-15 graus)
    th = np.deg2rad(rng.uniform(-15, 15))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    lm[..., :2] = lm[..., :2] @ R.T
    # 3) ruído gaussiano leve (imita jitter do detector)
    lm += rng.normal(0, 0.004, lm.shape).astype(np.float32)
    return lm


class SeqDataset(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        lm, y = self.items[i]
        if self.train:
            lm = augment(lm, self.rng)
        x = resample(landmarks_to_features(lm), T)
        return torch.from_numpy(x), y


def load_data(root: Path):
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    items = []
    for ci, c in enumerate(classes):
        for f in sorted((root / c).glob("*.npz")):
            items.append((np.load(f)["lm"], ci))
    return classes, items


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dados/landmarks")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--window-seconds", type=float, default=1.5,
                    help="duração da janela usada no tempo real (use ~ a duração mediana dos gestos)")
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    classes, items = load_data(Path(args.data))
    labels = [y for _, y in items]
    print(f"classes: {classes} | {len(items)} sequências | device: {device}")

    idx = np.arange(len(items))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=labels, random_state=args.seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=[labels[i] for i in rest],
                              random_state=args.seed)
    mk = lambda ids, train: DataLoader(SeqDataset([items[i] for i in ids], train),
                                       batch_size=args.batch, shuffle=train)
    dl_tr, dl_va, dl_te = mk(tr, True), mk(va, False), mk(te, False)
    print(f"treino={len(tr)} validação={len(va)} teste={len(te)}")

    model = TCN(N_FEATURES, len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_acc, best_state, bad = 0.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()

        yv, pv = evaluate(model, dl_va, device)
        acc = float((yv == pv).mean())
        if ep % 5 == 0 or ep == 1:
            print(f"época {ep:3d} | loss {total/len(tr):.4f} | val acc {acc:.3f}")
        if acc > best_acc:
            best_acc, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping na época {ep}")
                break

    model.load_state_dict(best_state)
    print(f"\nmelhor acurácia de validação: {best_acc:.3f}")

    yt, pt = evaluate(model, dl_te, device)
    print(f"\n=== TESTE === acurácia global: {(yt == pt).mean():.3f}")
    print(classification_report(yt, pt, target_names=classes, digits=3, zero_division=0))
    print("matriz de confusão (linhas = real, colunas = previsto):")
    print(confusion_matrix(yt, pt))

    # tempo médio de inferência por janela, em CPU (métrica do TCC)
    model.cpu().eval()
    x = torch.randn(1, T, N_FEATURES)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        t0 = time.perf_counter()
        for _ in range(300):
            model(x)
    print(f"\ninferência média por janela (CPU): {(time.perf_counter()-t0)/300*1000:.2f} ms")

    torch.save({"state": model.state_dict(), "classes": classes, "T": T,
                "window_seconds": args.window_seconds}, args.out)
    print(f"modelo salvo em {args.out}")


if __name__ == "__main__":
    main()
