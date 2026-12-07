"""Modelo principal: ResNet-34 de ImageNet con fine-tuning parcial (notebook, celda 20).

- Se congelan todas las capas salvo el último bloque residual (layer4), o los dos últimos en el estudio
  complementario, y se reemplaza la capa final por una lineal de dos salidas.
- BatchNorm de los bloques congelados en modo evaluación.
- Adam, lr 1e-4, weight decay 1e-4, lotes de 16, entropía cruzada ponderada por clase w_c = m/(2 m_c).
- Se conserva la época con mayor AUC de validación.
- En GPU se usa precisión mixta (float16), igual que en el notebook.
"""
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from .config import IMAGENET_MEAN, IMAGENET_STD

AUG = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10)])
NORM = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


class MamoDS(Dataset):
    def __init__(self, X224, y, ids, train):
        self.X224, self.y, self.ids, self.train = X224, y, ids, train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        x = torch.from_numpy(self.X224[i]).float().div(255).unsqueeze(0).repeat(3, 1, 1)  # gris → 3 canales
        if self.train:
            x = AUG(x)
        return NORM(x), int(self.y[i])


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_model(device, n_blocks=1):
    m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = False
    for b in [m.layer4, m.layer3][:n_blocks]:
        for p in b.parameters():
            p.requires_grad = True
    m.fc = nn.Linear(512, 2)                      # capa final nueva (entrenable)
    return m.to(device)


def train_mode(m, n_blocks):
    # BatchNorm de los bloques congelados en modo evaluación (no actualiza estadísticas)
    m.train()
    trainable = {id(x) for b in [m.layer4, m.layer3][:n_blocks] for x in b.modules()}
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d) and id(mod) not in trainable:
            mod.eval()


class ResNetTrainer:
    def __init__(self, X224, y, idx, cfg, device=None, log=print):
        self.X224, self.y, self.idx, self.cfg, self.log = X224, y, idx, cfg, log
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ytr = y[idx["train"]]
        self.class_w = torch.tensor([len(ytr) / (2 * (ytr == c).sum()) for c in [0, 1]], dtype=torch.float32)

    def loader(self, split, train, seed=0):
        g = torch.Generator()
        g.manual_seed(seed)
        return DataLoader(MamoDS(self.X224, self.y, self.idx[split], train), batch_size=self.cfg.batch_size,
                          shuffle=train, num_workers=self.cfg.num_workers,
                          pin_memory=self.device == "cuda", generator=g)

    @torch.no_grad()
    def predict(self, m, split):
        m.eval()
        ps = []
        for xb, _ in self.loader(split, train=False):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                out = m(xb.to(self.device))
            ps.append(torch.softmax(out.float(), 1)[:, 1].cpu())
        return torch.cat(ps).numpy()

    def train(self, seed, n_blocks=1):
        cfg, y, idx, dev = self.cfg, self.y, self.idx, self.device
        ytr = y[idx["train"]]
        set_seed(seed)
        m = build_model(dev, n_blocks)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=cfg.lr,
                               weight_decay=cfg.weight_decay)
        crit = nn.CrossEntropyLoss(weight=self.class_w.to(dev))
        scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
        hist, best_auc, best_state = [], -1, None
        for ep in range(1, cfg.epochs + 1):
            train_mode(m, n_blocks)
            tl, tc, tn = 0.0, 0, 0
            for xb, yb in self.loader("train", train=True, seed=seed * 100 + ep):
                xb, yb = xb.to(dev), yb.to(dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    out = m(xb)
                    loss = crit(out, yb)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tl += loss.item() * len(yb)
                tc += (out.argmax(1) == yb).sum().item()
                tn += len(yb)
            p_tr = self.predict(m, "train")
            p_va = self.predict(m, "val")
            yv = torch.tensor(y[idx["val"]])
            pv = torch.tensor(p_va).clamp(1e-6, 1 - 1e-6)
            vloss = nn.functional.cross_entropy(torch.log(torch.stack([1 - pv, pv], 1)), yv,
                                                weight=self.class_w).item()
            rec = dict(epoca=ep, loss_train=tl / tn, acc_train=tc / tn, loss_val=vloss,
                       auc_train=roc_auc_score(ytr, p_tr), auc_val=roc_auc_score(y[idx["val"]], p_va))
            hist.append(rec)
            self.log(f"  bloques {n_blocks} | semilla {seed} | época {ep:2d} | "
                     f"loss {rec['loss_train']:.3f}/{vloss:.3f} | AUC val {rec['auc_val']:.3f}")
            if rec["auc_val"] > best_auc:             # se guarda la mejor época según AUC de validación
                best_auc, best_state = rec["auc_val"], copy.deepcopy(m.state_dict())
        m.load_state_dict(best_state)
        return dict(hist=pd.DataFrame(hist), p_val=self.predict(m, "val"), p_test=self.predict(m, "test"),
                    best_epoch=int(np.argmax([h["auc_val"] for h in hist]) + 1), model=m)
