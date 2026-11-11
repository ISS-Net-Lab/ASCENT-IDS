import os
import glob
import random
import copy
import math
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns


# ── Updated Paths ──────────────────────────────────────────────────────────
NB15_DIR = '/ceph/work/ISS_Net_Lab/datasets/NewData/NB15/feature_out_5/_MERGED_ALL_NPY'  # unused by E11b
TON_DIR = '/ceph/work/ISS_Net_Lab/datasets/NewData/TON_IoT/sampling'
CIC_DIR = '/ceph/work/ISS_Net_Lab/datasets/NewData/CICIDS2018/data_pcaps_5'

# CIC classes/files to ignore. Add names here if needed, e.g. {'infiltration'}.
CIC_SKIP = set()


# ── Reproducibility & Device ──────────────────────────────────────────────
SEEDS = [27, 42, 123, 2024, 7, 2025, 88, 314]
EXP_TAG = 'BASE | Exp3'
SHOW_PER_SEED_CM = False  # per-seed: text only; one aggregated TOTAL CM at the end
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Input shape ───────────────────────────────────────────────────────────
INPUT_DIM = 480
IMG_H, IMG_W = 10, 48


# ── Encoder ───────────────────────────────────────────────────────────────
ENC_DIM = 256
ENC_DEPTH = 8
ENC_HEADS = 8
ENC_FF_DIM = 512
DROPOUT = 0.15


# ── Head ──────────────────────────────────────────────────────────────────
HEAD_HIDDEN = 128
HEAD_LAYERS = 1


# ── Pretrain ──────────────────────────────────────────────────────────────
PRE_EPOCHS = 50
PRE_LR = 3e-4
PRE_BATCH = 256
MAX_PER_CLASS = 5000
MAX_BENIGN = 20000


# ── Meta-learning ─────────────────────────────────────────────────────────
N_WAY = 5
K_SHOT = 10
Q_QUERY = 15
META_EPOCHS = 400

META_LR = 0.000256
INNER_LR = 0.00534
INNER_STEPS = 7
LAMBDA_VAL = 0.601
T_VAL = 2.870

# ── Optimization knobs ────────────────────────────────────────────────────
SOURCE_CALIB_EPOCHS = 25
SOURCE_CALIB_LR = 8e-4
SOURCE_CALIB_PER_CLASS = 2500
TARGET_JOINT_STEPS = 80
TARGET_SUPPORT_PER_CLASS = K_SHOT
REPLAY_PER_CLASS = 32
REPLAY_SYNTH_PER_CLASS = 96
REPLAY_PROTO_BANK = 12
REPLAY_NOISE_SCALE = 0.60
PROTO_BLEND_EXISTING = 1.0      # same label across datasets can still mean different traffic distribution
TARGET_ADAPT_EPOCHS = 12
TARGET_ADAPT_ENCODER_LR = 2e-5
TARGET_ADAPT_HEAD_LR = 3e-4
TARGET_ADAPT_PER_CLASS = 500     # normal target classes
TARGET_RARE_PER_CLASS = 250       # default rare-class oversampling
TARGET_RARE_THRESHOLD = 250
TARGET_CLASS_QUOTA = {'Worms': 350, 'Analysis': 300, 'Backdoor': 350, 'Generic': 300}
TARGET_ADAPT_BATCH = 128
TARGET_CALIB_EPOCHS = 15
TARGET_CALIB_LR = 4e-4
TARGET_CALIB_PER_CLASS = 500      # normal target classes
TARGET_CALIB_BATCH = 256
LOGIT_PRIOR_STRENGTH = 0.05
LOGIT_PRIOR_SMOOTH = 25.0
NB15_FINAL_BIAS = {'Generic': 0.30, 'Analysis': 0.06, 'Worms': 0.10, 'Backdoor': 0.14}
PAIRWISE_RESCUE = [
    # (prefer, against, margin_threshold, bump)
    ('Backdoor', 'Reconnaissance', 0.18, 0.28),
    ('Worms', 'Reconnaissance', 0.15, 0.22),
    ('Analysis', 'Exploits', 0.12, 0.18),
]
TARGET_BIAS_EPOCHS = 300
TARGET_BIAS_LR = 0.05
TARGET_BIAS_PER_CLASS = 500
TARGET_BIAS_L2 = 0.01
MACRO_BIAS_PASSES = 4
MACRO_BIAS_GRID = [-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
MACRO_BIAS_ACC_WEIGHT = 0.10
SHOW_UNMASKED_DIAGNOSTIC_CM = True

# Continual-learning ablation (no-old-data baselines included)
FORGETTING_METHODS = ['proto_replay']
GAUSS_REPLAY_PER_CLASS = 96
GAUSS_STD_FLOOR = 0.02
EWC_LAMBDA = 5.0
EWC_PER_CLASS = 600
ADAPT_DISTILL_LAMBDA = 0.45
CALIB_DISTILL_LAMBDA = 0.30
OLD_CLASS_CLS_LAMBDA = 0.85
FREEZE_OLD_HEAD_ROWS = True
SKIP_ENCODER_ADAPT_MODES = {'proto_replay', 'lwf', 'gaussian', 'ewc'}
EVAL_PRIOR_STRENGTH = 0.02
print('Config OK. Using Hardcoded Best Parameters.')


# ── Helpers & Focal Loss ──────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """Focal Loss for imbalanced and hard samples."""

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def normalize(X):
    return X.astype(np.float32) / 255.0


def to_tensor(X):
    """(N, 480) -> (N, 1, 10, 48) tensor"""
    x = torch.tensor(X, dtype=torch.float32)
    if x.shape[1] < INPUT_DIM:
        pad = torch.zeros(x.shape[0], INPUT_DIM - x.shape[1])
        x = torch.cat([x, pad], dim=1)
    else:
        x = x[:, :INPUT_DIM]
    return x.view(-1, 1, IMG_H, IMG_W)


def split_benign_attack(X, y):
    m = (y == 'Benign')
    return X[m], X[~m], y[~m]




def safe_stratified_train_test_split(X, y, test_size=0.2, seed=42, tag=''):
    """Stratified split that keeps singleton classes instead of crashing.

    Some flow-stat parquet classes can have only one row after label normalization.
    A singleton cannot be split into train/test with stratification, so it is kept
    in train and reported. This keeps DoS/classes in the experiment instead of
    silently removing them.
    """
    y = np.asarray(y)
    counts = Counter(y)
    singleton_classes = sorted([c for c, n in counts.items() if n < 2])
    singleton_mask = np.isin(y, singleton_classes)

    X_single = X[singleton_mask]
    y_single = y[singleton_mask]
    X_multi = X[~singleton_mask]
    y_multi = y[~singleton_mask]

    if singleton_classes:
        prefix = f'[{tag}] ' if tag else ''
        print(f'{prefix}Singleton classes kept in train only: {[(c, counts[c]) for c in singleton_classes]}')

    if len(y_multi) == 0:
        return X_single, X[:0], y_single, y[:0]

    multi_counts = Counter(y_multi)
    n_classes = len(multi_counts)
    n_test = int(np.ceil(len(y_multi) * test_size)) if isinstance(test_size, float) else int(test_size)

    stratify = y_multi
    if min(multi_counts.values()) < 2 or n_test < n_classes or (len(y_multi) - n_test) < n_classes:
        prefix = f'[{tag}] ' if tag else ''
        print(f'{prefix}Using non-stratified split because class counts/test size are too small.')
        stratify = None

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_multi,
        y_multi,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )

    if len(y_single) > 0:
        X_tr = np.vstack([X_tr, X_single])
        y_tr = np.concatenate([y_tr, y_single])

    return X_tr, X_te, y_tr, y_te


def target_sample_quota(n, normal_quota, cls=None):
    if cls in TARGET_CLASS_QUOTA:
        return TARGET_CLASS_QUOTA[cls]
    if n < TARGET_RARE_THRESHOLD:
        return TARGET_RARE_PER_CLASS
    return min(normal_quota, n)


def canonical_label(label):
    """Normalize labels across datasets while keeping DoS and DDoS distinct."""
    s = str(label).strip()
    key = s.lower().replace('_', '-')
    mapping = {
        'normal': 'Benign',
        'benign': 'Benign',
        'backdoors': 'Backdoor',
        'backdoor': 'Backdoor',
        'analysis': 'Analysis',
        'exploits': 'Exploits',
        'fuzzers': 'Fuzzers',
        'generic': 'Generic',
        'reconnaissance': 'Reconnaissance',
        'shellcode': 'Shellcode',
        'worms': 'Worms',
        'injection': 'Injection',
        'ransomware': 'Ransomware',
        'scanning': 'Scanning',
        'xss': 'XSS',
        'ddos': 'DDoS',
        'dos': 'DoS',
    }
    return mapping.get(key, s)


def is_excluded_label(label, exclude_lower):
    raw = str(label).strip().lower().replace('_', '-')
    canon = canonical_label(label).lower()
    for ex in exclude_lower:
        ex = str(ex).strip().lower().replace('_', '-')
        if raw == ex or canon == ex:
            return True
        if ex == 'dos' and (raw.startswith('dos-') or raw.startswith('dos ')):
            return True
    return False


def _stack_or_fail(xs, ys, dataset_name):
    if not xs:
        raise FileNotFoundError(f'No usable .npy data files found for {dataset_name}.')
    return np.vstack(xs), np.concatenate(ys)


# ── NB15 loader ───────────────────────────────────────────────────────────
def load_nb15(exclude=None):
    if exclude is None:
        exclude = []
    exclude_lower = [e.lower() for e in exclude]
    xs, ys = [], []

    for fp in sorted(glob.glob(os.path.join(NB15_DIR, '*_t.npy'))):
        label = os.path.basename(fp).replace('_t.npy', '')
        if is_excluded_label(label, exclude_lower):
            continue
        label = canonical_label(label)

        x = np.load(fp).astype(np.float32)
        xs.append(x)
        ys.append(np.full(len(x), label))

    X, y = _stack_or_fail(xs, ys, 'NB15')
    print(f'NB15: {X.shape}  classes={sorted(set(y))}')
    return X, y


# ── ToN-IoT loader ────────────────────────────────────────────────────────
def load_ton(exclude=None):
    if exclude is None:
        exclude = []
    exclude_lower = [e.lower() for e in exclude]
    xs, ys = [], []

    search_pattern = os.path.join(TON_DIR, '**', '*.npy')
    files = sorted(glob.glob(search_pattern, recursive=True))

    for fp in files:
        fname = os.path.basename(fp)
        fname_lower = fname.lower()

        if 'label' in fname_lower or 'train' in fname_lower or 'test' in fname_lower:
            continue

        label = fname.replace('_data.npy', '').replace('.npy', '').replace('_t', '')
        if is_excluded_label(label, exclude_lower):
            continue
        label = canonical_label(label)

        x = np.load(fp).astype(np.float32)
        xs.append(x)
        ys.append(np.full(len(x), label))

    X, y = _stack_or_fail(xs, ys, 'ToN-IoT')
    print(f'ToN-IoT: {X.shape} classes={sorted(set(y))}')
    return X, y


def load_cic(splits=('train', 'test'), exclude=None):
    if exclude is None:
        exclude = []
    exclude_lower = [e.lower() for e in exclude]
    cic_skip_lower = {c.lower() for c in CIC_SKIP}
    xs, ys = [], []

    for split in splits:
        folder = os.path.join(CIC_DIR, split)
        if not os.path.isdir(folder):
            # fallback for Train/Test capitalization
            alt = os.path.join(CIC_DIR, split.capitalize())
            if os.path.isdir(alt):
                folder = alt
            else:
                print(f'[load_cic] Split folder not found: {folder}')
                continue

        for fp in sorted(glob.glob(os.path.join(folder, '*.npy'))):
            fname = os.path.basename(fp)
            if '_label' in fname.lower():
                continue

            label = fname.replace('.npy', '')
            if label.lower() in cic_skip_lower:
                continue
            if is_excluded_label(label, exclude_lower):
                continue
            label = canonical_label(label)

            x = np.load(fp).astype(np.float32)
            xs.append(x)
            ys.append(np.full(len(x), label))

    X, y = _stack_or_fail(xs, ys, f'CIC {splits}')
    print(f'CIC {splits}: {X.shape}  classes={sorted(set(y))}')
    return X, y


print('Data loaders OK.')


# ── Models ────────────────────────────────────────────────────────────────
class TabTransformerEncoder(nn.Module):
    def __init__(self, img_h=IMG_H, img_w=IMG_W,
                 dim=ENC_DIM, depth=ENC_DEPTH,
                 heads=ENC_HEADS, ff_dim=ENC_FF_DIM, dropout=DROPOUT):
        super().__init__()
        self.patch_embed = nn.Sequential(nn.Flatten(start_dim=2))
        token_dim = img_w
        self.proj = nn.Linear(token_dim, dim)
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, img_h + 1, dim))
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B = x.shape[0]
        x = x.squeeze(1)
        x = self.proj(x)
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos[:, :x.shape[1]]
        x = self.drop(x)
        x = self.transformer(x)
        x = self.norm(x)
        return x[:, 0]

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True


class CosineHead(nn.Module):
    def __init__(self, in_features, num_classes, scale=20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=1)
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return F.linear(x_norm, w_norm) * self.scale

    def expand_one_class(self):
        old_n, in_f = self.weight.shape
        new_w = torch.zeros(old_n + 1, in_f, device=self.weight.device)
        new_w[:old_n] = self.weight.data
        self.weight = nn.Parameter(new_w)

    @property
    def num_classes(self):
        return self.weight.shape[0]


print('Models OK.')


# ── Pretrain ──────────────────────────────────────────────────────────────
def pretrain_autoencoder(X_benign, seed=42, tag=''):
    set_seed(seed)
    rng = np.random.RandomState(seed)

    if len(X_benign) > MAX_BENIGN:
        X_benign = X_benign[rng.choice(len(X_benign), MAX_BENIGN, replace=False)]
    print(f'[Pretrain{tag}] Benign samples used: {len(X_benign)}')

    X_tr, X_val = train_test_split(normalize(X_benign), test_size=0.1, random_state=seed)
    enc = TabTransformerEncoder().to(device)

    decoder = nn.Sequential(
        nn.Linear(ENC_DIM, 256),
        nn.ReLU(),
        nn.Linear(256, INPUT_DIM),
    ).to(device)

    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(decoder.parameters()),
        lr=PRE_LR,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, PRE_EPOCHS)
    best_loss, best_state = float('inf'), None

    tr_ds = TensorDataset(to_tensor(X_tr))
    val_ds = TensorDataset(to_tensor(X_val))
    tr_ld = DataLoader(tr_ds, PRE_BATCH, shuffle=True, pin_memory=True)
    val_ld = DataLoader(val_ds, PRE_BATCH, shuffle=False, pin_memory=True)

    for ep in range(PRE_EPOCHS):
        enc.train()
        decoder.train()
        ep_loss = 0.0

        for (xb,) in tr_ld:
            xb = xb.to(device)
            z = enc(xb)
            reconstructed_x = decoder(z)
            loss = F.mse_loss(reconstructed_x, xb.view(-1, INPUT_DIM))

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(decoder.parameters()), 1.0)
            opt.step()
            ep_loss += loss.item()

        sched.step()

        enc.eval()
        decoder.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (xb,) in val_ld:
                xb = xb.to(device)
                z = enc(xb)
                reconstructed_x = decoder(z)
                val_loss += F.mse_loss(reconstructed_x, xb.view(-1, INPUT_DIM)).item()

        val_loss /= len(val_ld)
        if (ep + 1) % 10 == 0:
            print(f'  Ep {ep+1}/{PRE_EPOCHS}  tr_mse={ep_loss/len(tr_ld):.4f}  val_mse={val_loss:.4f}')

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(enc.state_dict())

    enc.load_state_dict(best_state)
    enc.freeze()
    print(f'[Pretrain{tag}] Done. Best val_mse={best_loss:.4f}')
    return enc


def sfda_finetune(encoder, X_tgt_ben, seed=42, tag=''):
    """Fine-tune last transformer block on target benign with consistency loss."""
    set_seed(seed)
    rng = np.random.RandomState(seed)

    if len(X_tgt_ben) > 20000:
        X_tgt_ben = X_tgt_ben[rng.choice(len(X_tgt_ben), 20000, replace=False)]

    encoder.unfreeze()
    num_layers = len(encoder.transformer.layers)
    for i, layer in enumerate(encoder.transformer.layers):
        if i < num_layers - 1:
            for p in layer.parameters():
                p.requires_grad = False

    X_norm = normalize(X_tgt_ben)
    X_tr, X_val = train_test_split(X_norm, test_size=0.1, random_state=seed)

    tr_ld = DataLoader(TensorDataset(to_tensor(X_tr)), batch_size=256, shuffle=True, pin_memory=True)
    val_ld = DataLoader(TensorDataset(to_tensor(X_val)), batch_size=256, shuffle=False, pin_memory=True)

    opt = torch.optim.AdamW(
        [p for p in encoder.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)

    best_loss, best_state, bad = float('inf'), None, 0
    for ep in range(20):
        encoder.train()
        for (xb,) in tr_ld:
            xb = xb.to(device)
            z1 = F.normalize(encoder(xb + torch.randn_like(xb) * 0.02), dim=1)
            z2 = F.normalize(encoder(xb + torch.randn_like(xb) * 0.02), dim=1)
            loss = (1 - (z1 * z2).sum(1)).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in encoder.parameters() if p.requires_grad],
                1.0,
            )
            opt.step()

        sched.step()

        encoder.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (xb,) in val_ld:
                xb = xb.to(device)
                z1 = F.normalize(encoder(xb + torch.randn_like(xb) * 0.02), dim=1)
                z2 = F.normalize(encoder(xb + torch.randn_like(xb) * 0.02), dim=1)
                val_loss += (1 - (z1 * z2).sum(1)).mean().item()

        val_loss /= len(val_ld)

        if (ep + 1) % 5 == 0:
            print(f'  [SFDA{tag}] Ep {ep+1}/20  val={val_loss:.4f}')

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(encoder.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= 5:
                break

    encoder.load_state_dict(best_state)
    encoder.freeze()
    print(f'  [SFDA{tag}] Done. Best val_loss={best_loss:.4f}')
    return encoder


# ── Meta-Learning ANIL ────────────────────────────────────────────────────
class EpisodeSampler:
    def __init__(self, X, y_str, n_way=N_WAY, k_shot=K_SHOT, q_query=Q_QUERY):
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.classes = sorted(set(y_str))
        self.data = {c: X[y_str == c] for c in self.classes}

    def sample(self, seed=None):
        rng = np.random.RandomState(seed)
        chosen = rng.choice(self.classes, self.n_way, replace=False)
        sx, sy, qx, qy = [], [], [], []

        for local, cls in enumerate(chosen):
            d = self.data[cls]
            n = len(d)
            need = self.k_shot + self.q_query
            idx = rng.choice(n, need, replace=(n < need))
            sx.append(d[idx[:self.k_shot]])
            sy += [local] * self.k_shot
            qx.append(d[idx[self.k_shot:]])
            qy += [local] * self.q_query

        sx = to_tensor(normalize(np.vstack(sx))).to(device)
        qx = to_tensor(normalize(np.vstack(qx))).to(device)
        sy = torch.tensor(sy, dtype=torch.long).to(device)
        qy = torch.tensor(qy, dtype=torch.long).to(device)
        return sx, sy, qx, qy


def anil_inner(head, z_s, sy, inner_lr=INNER_LR, inner_steps=INNER_STEPS):
    w = head.weight.clone().requires_grad_(True)

    for _ in range(inner_steps):
        z_norm = F.normalize(z_s, p=2, dim=-1)
        w_norm = F.normalize(w, p=2, dim=-1)
        logits = F.linear(z_norm, w_norm) * head.scale

        loss = F.cross_entropy(logits, sy)
        gw = torch.autograd.grad(loss, w, create_graph=True)[0]
        w = w - inner_lr * gw
    return w


def meta_train_anil(encoder, X_atk, y_atk_str,
                    n_way=N_WAY, k_shot=K_SHOT, q_query=Q_QUERY,
                    epochs=META_EPOCHS, meta_lr=META_LR,
                    inner_lr=INNER_LR, inner_steps=INNER_STEPS,
                    seed=42, tag=''):
    set_seed(seed)
    classes = sorted(set(y_atk_str))
    n_way_use = min(n_way, len(classes))
    head = CosineHead(ENC_DIM, n_way_use).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=meta_lr)
    sampler = EpisodeSampler(X_atk, y_atk_str, n_way_use, k_shot, q_query)

    best_loss, best_state = float('inf'), None

    for ep in range(epochs):
        sx, sy, qx, qy = sampler.sample(seed=seed + ep)

        with torch.no_grad():
            z_s = encoder(sx)
            z_q = encoder(qx)

        fast_w = anil_inner(head, z_s, sy, inner_lr, inner_steps)

        zq_norm = F.normalize(z_q, p=2, dim=-1)
        fw_norm = F.normalize(fast_w, p=2, dim=-1)
        meta_loss = F.cross_entropy(F.linear(zq_norm, fw_norm) * head.scale, qy)

        opt.zero_grad()
        meta_loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
        opt.step()

        if (ep + 1) % 50 == 0:
            acc = (F.linear(zq_norm.detach(), fw_norm.detach()) * head.scale).argmax(1) == qy
            print(f'[Meta{tag}] Ep {ep+1}/{epochs}  loss={meta_loss.item():.4f}  q_acc={acc.float().mean():.3f}')

        if meta_loss.item() < best_loss:
            best_loss = meta_loss.item()
            best_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    print(f'[Meta{tag}] Done. best_loss={best_loss:.4f}')
    return head, classes, n_way_use


def make_balanced_subset(X, y_str, classes, per_class, seed=42):
    rng = np.random.RandomState(seed)
    xs, ys = [], []
    for i, c in enumerate(classes):
        idx = np.where(y_str == c)[0]
        if len(idx) == 0:
            continue
        take = min(per_class, len(idx))
        chosen = rng.choice(idx, take, replace=False)
        xs.append(X[chosen])
        ys.append(np.full(take, i, dtype=np.int64))

    if not xs:
        raise ValueError('No samples available for balanced subset.')
    return np.vstack(xs), np.concatenate(ys)


def init_source_head_from_prototypes(encoder, X_src_atk, y_src_atk, source_classes,
                                     meta_head=None, per_class=SOURCE_CALIB_PER_CLASS,
                                     seed=42):
    rng = np.random.RandomState(seed)
    head = CosineHead(ENC_DIM, len(source_classes)).to(device)
    if meta_head is not None:
        head.scale.data = meta_head.scale.detach().data.clone().to(device)

    encoder.eval()
    weights = []
    for c in source_classes:
        idx = np.where(y_src_atk == c)[0]
        take = min(per_class, len(idx))
        idx = rng.choice(idx, take, replace=False)
        xt = to_tensor(normalize(X_src_atk[idx])).to(device)

        zs = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                zs.append(encoder(xt[i:i + 512]))
        z = torch.cat(zs, dim=0)
        weights.append(F.normalize(z.mean(0), dim=0))

    head.weight.data = torch.stack(weights, dim=0)
    return head


def calibrate_source_head(encoder, head, X_src_atk, y_src_atk, source_classes,
                          seed=42, tag=''):
    set_seed(seed)
    encoder.eval()
    head.train()

    X_bal, y_bal = make_balanced_subset(
        X_src_atk,
        y_src_atk,
        source_classes,
        SOURCE_CALIB_PER_CLASS,
        seed=seed,
    )
    ds = TensorDataset(to_tensor(normalize(X_bal)), torch.tensor(y_bal, dtype=torch.long))
    ld = DataLoader(ds, batch_size=256, shuffle=True, pin_memory=True)

    opt = torch.optim.AdamW(head.parameters(), lr=SOURCE_CALIB_LR, weight_decay=1e-4)
    best_loss, best_state = float('inf'), None

    for ep in range(SOURCE_CALIB_EPOCHS):
        ep_loss, correct, total = 0.0, 0, 0
        for xb, yb in ld:
            xb = xb.to(device)
            yb = yb.to(device)
            with torch.no_grad():
                z = encoder(xb)

            logits = head(z)
            loss = F.cross_entropy(logits, yb)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()

            ep_loss += loss.item()
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += len(yb)

        avg_loss = ep_loss / max(1, len(ld))
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(head.state_dict())

        if (ep + 1) % 5 == 0:
            print(f'[Calib{tag}] Ep {ep+1}/{SOURCE_CALIB_EPOCHS}  loss={avg_loss:.4f}  acc={correct/total:.3f}')

    head.load_state_dict(best_state)
    head.eval()
    print(f'[Calib{tag}] Done. best_loss={best_loss:.4f}')
    return head


# ── Integration & Replay ──────────────────────────────────────────────────
def build_replay(encoder, X, y_str, buf_size=200, seed=42):
    """Feature replay baseline: store old encoded features, not raw packet vectors."""
    rng = np.random.RandomState(seed)
    encoder.eval()
    buf = {}

    for c in sorted(set(y_str)):
        idx = np.where(y_str == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, min(buf_size, len(idx)), replace=False)
        x = to_tensor(normalize(X[chosen])).to(device)
        feats = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                feats.append(encoder(x[i:i + 512]))
        buf[c] = F.normalize(torch.cat(feats, dim=0), p=2, dim=1).detach().cpu()
    return buf


def build_proto_replay(encoder, X, y_str, buf_size=600, proto_bank=12, seed=42):
    """No-raw-data replay: keep only a small prototype bank plus feature std per old class."""
    rng = np.random.RandomState(seed)
    encoder.eval()
    buf = {}

    for c in sorted(set(y_str)):
        idx = np.where(y_str == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, min(buf_size, len(idx)), replace=False)
        x = to_tensor(normalize(X[chosen])).to(device)
        feats = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                feats.append(encoder(x[i:i + 512]))
        z = F.normalize(torch.cat(feats, dim=0), p=2, dim=1)
        sigma = z.std(0, unbiased=False).clamp_min(GAUSS_STD_FLOOR)
        if len(z) <= proto_bank:
            centers = z
        else:
            anchor_idx = rng.choice(len(z), proto_bank, replace=False)
            centers = z[anchor_idx]
        buf[c] = {'centers': centers.detach().cpu(), 'sigma': sigma.detach().cpu()}
    return buf


def integrate_novel(encoder, head, X_novel, novel_name,
                    current_classes, replay_buf,
                    shots=K_SHOT, steps=INNER_STEPS, lr=INNER_LR,
                    lam=LAMBDA_VAL, T=T_VAL, seed=42):
    set_seed(seed)

    encoder.eval()
    old_n = head.num_classes

    head_teacher = copy.deepcopy(head).to(device)
    head_teacher.eval()

    head.expand_one_class()
    head = head.to(device)

    rng = np.random.RandomState(seed)
    idx = rng.choice(len(X_novel), min(shots, len(X_novel)), replace=False)
    sx = to_tensor(normalize(X_novel[idx])).to(device)
    sy = torch.full((len(idx),), old_n, dtype=torch.long, device=device)

    with torch.no_grad():
        z_new = encoder(sx)
        proto = F.normalize(z_new.mean(0), dim=0)

    head.weight.data[old_n] = proto

    replay_z, replay_y = [], []
    for c_name, zb in replay_buf.items():
        if c_name in current_classes:
            c_idx = current_classes.index(c_name)
            idx_r = torch.randperm(len(zb))[:shots]
            replay_z.append(zb[idx_r].to(device))
            replay_y.append(torch.full((len(idx_r),), c_idx, dtype=torch.long, device=device))

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    focal_criterion = FocalLoss(alpha=0.5, gamma=2.0).to(device)

    last_loss_cls = torch.tensor(0.0, device=device)
    for _ in range(steps):
        head.train()
        with torch.no_grad():
            z_s = encoder(sx)

        if replay_z:
            all_z = torch.cat([z_s] + replay_z)
            all_y = torch.cat([sy] + replay_y)
        else:
            all_z = z_s
            all_y = sy

        logits = head(all_z)
        loss_cls = focal_criterion(logits, all_y)
        last_loss_cls = loss_cls.detach()

        loss_d = torch.tensor(0.0, device=device)
        if replay_buf and lam > 0 and old_n > 0:
            kd_count = 0
            for c, zb in replay_buf.items():
                if c == novel_name:
                    continue
                zb = zb.to(device)
                with torch.no_grad():
                    p_old = F.softmax(head_teacher(zb) / T, dim=-1)

                p_new = F.log_softmax(head(zb)[:, :old_n] / T, dim=-1)
                loss_d += F.kl_div(p_new, p_old, reduction='batchmean') * (T * T)
                kd_count += 1

            if kd_count > 0:
                loss_d /= kd_count

        loss_ewc = torch.tensor(0.0, device=device)
        if replay_mode == 'ewc' and ewc_state is not None and ewc_lambda > 0:
            loss_ewc = ewc_lambda * head_ewc_penalty(head, ewc_state)

        loss = loss_cls + lam * loss_d + loss_ewc

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=1.0)
        opt.step()

    with torch.no_grad():
        replay_buf[novel_name] = encoder(sx).cpu()

    print(f'  + "{novel_name}" (idx={old_n})  cls_loss={last_loss_cls.item():.4f}')
    return head




def build_feature_stats(encoder, X, y_str, class_names, per_class=SOURCE_CALIB_PER_CLASS, seed=42):
    """Store only per-class feature distribution stats (no raw samples)."""
    rng = np.random.RandomState(seed)
    encoder.eval()
    stats = {}

    for c in class_names:
        idx = np.where(y_str == c)[0]
        if len(idx) == 0:
            continue
        take = min(per_class, len(idx))
        chosen = rng.choice(idx, take, replace=False)
        xt = to_tensor(normalize(X[chosen])).to(device)
        feats = []
        with torch.no_grad():
            for i in range(0, len(xt), 512):
                feats.append(encoder(xt[i:i + 512]))
        z = torch.cat(feats, dim=0)
        mu = z.mean(0)
        sigma = z.std(0, unbiased=False).clamp_min(GAUSS_STD_FLOOR)
        stats[c] = (mu.detach().cpu(), sigma.detach().cpu())

    return stats


def sample_gaussian_replay_features(feature_stats, class_order, class_names, n_per_class=GAUSS_REPLAY_PER_CLASS, seed=42):
    """Generate synthetic old-class features from stored summaries, not old raw samples."""
    if not feature_stats:
        return None

    torch.manual_seed(seed)
    zs, ys = [], []
    for c in class_names:
        if c not in feature_stats or c not in class_order:
            continue
        cls_idx = class_order.index(c)
        stats = feature_stats[c]
        if isinstance(stats, dict):
            centers = stats['centers'].to(device)
            sigma = stats['sigma'].to(device)
            pick = torch.randint(0, centers.shape[0], (n_per_class,), device=device)
            base = centers[pick]
            eps = torch.randn(n_per_class, base.shape[1], device=device)
            z = base + REPLAY_NOISE_SCALE * eps * sigma.unsqueeze(0)
        else:
            mu, sigma = stats
            mu = mu.to(device)
            sigma = sigma.to(device)
            eps = torch.randn(n_per_class, mu.numel(), device=device)
            z = mu.unsqueeze(0) + eps * sigma.unsqueeze(0)
        z = F.normalize(z, p=2, dim=1)
        zs.append(z)
        ys.append(torch.full((n_per_class,), cls_idx, dtype=torch.long, device=device))

    if not zs:
        return None

    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


def build_head_ewc_state(encoder, head, X_old, y_old, class_names,
                         per_class=TARGET_BIAS_PER_CLASS, seed=42):
    """Estimate diagonal Fisher for head params on old classes only (no sample storage after this)."""
    if not class_names:
        return None

    set_seed(seed)
    encoder.eval()
    head.eval()

    X_bal, y_bal = make_balanced_subset(X_old, y_old, class_names, per_class, seed=seed)
    ds = TensorDataset(to_tensor(normalize(X_bal)), torch.tensor(y_bal, dtype=torch.long))
    ld = DataLoader(ds, batch_size=256, shuffle=True, pin_memory=True)

    old_n = len(class_names)
    fisher_w = torch.zeros_like(head.weight[:old_n].data)
    fisher_s = torch.zeros_like(head.scale.data)
    batches = 0

    for xb, yb in ld:
        xb = xb.to(device)
        yb = yb.to(device)
        with torch.no_grad():
            z = encoder(xb)
        logits = head(z)[:, :old_n]
        loss = F.cross_entropy(logits, yb)

        head.zero_grad(set_to_none=True)
        loss.backward()

        fisher_w += head.weight.grad[:old_n].detach() ** 2
        fisher_s += head.scale.grad.detach() ** 2
        batches += 1

    fisher_w /= max(1, batches)
    fisher_s /= max(1, batches)

    return {
        'old_n': old_n,
        'fisher_weight': fisher_w.cpu(),
        'fisher_scale': fisher_s.cpu(),
        'star_weight': head.weight[:old_n].detach().cpu().clone(),
        'star_scale': head.scale.detach().cpu().clone(),
    }


def head_ewc_penalty(head, ewc_state):
    if ewc_state is None:
        return torch.tensor(0.0, device=head.weight.device)

    old_n = ewc_state['old_n']
    fw = ewc_state['fisher_weight'].to(head.weight.device)
    fs = ewc_state['fisher_scale'].to(head.weight.device)
    w_star = ewc_state['star_weight'].to(head.weight.device)
    s_star = ewc_state['star_scale'].to(head.weight.device)

    penalty_w = (fw * (head.weight[:old_n] - w_star) ** 2).sum()
    penalty_s = (fs * (head.scale - s_star) ** 2).sum()
    return penalty_w + penalty_s


def integrate_targets_joint(encoder, head, X_tgt_atk, y_tgt_atk,
                            current_classes, replay_buf,
                            target_classes,
                            shots=TARGET_SUPPORT_PER_CLASS,
                            steps=TARGET_JOINT_STEPS,
                            lr=INNER_LR,
                            lam=LAMBDA_VAL,
                            T=T_VAL,
                            seed=42,
                            tag='',
                            replay_mode='replay',
                            old_feature_stats=None,
                            ewc_state=None,
                            ewc_lambda=0.0):
    """Add/calibrate all target classes together to avoid order-dependent updates.

    replay_mode:
      - 'replay': feature replay baseline using stored old feature exemplars
      - 'proto_replay': no raw old data; sample synthetic features from old prototype banks
      - 'lwf': no replay buffer, distill old logits on target batches
      - 'gaussian': no raw old data; sample synthetic features from old Gaussian stats
      - 'ewc': no replay samples; constrain old head params with Fisher penalty
    """
    set_seed(seed)
    rng = np.random.RandomState(seed)
    encoder.eval()

    old_class_names = list(current_classes)
    support_x, support_y = [], []
    added, updated = [], []

    for cls in target_classes:
        idx = np.where(y_tgt_atk == cls)[0]
        if len(idx) == 0:
            continue

        take = min(shots, len(idx))
        chosen = rng.choice(idx, take, replace=False)

        if cls in current_classes:
            cls_idx = current_classes.index(cls)
            updated.append(cls)
        else:
            cls_idx = len(current_classes)
            current_classes.append(cls)
            head.expand_one_class()
            head = head.to(device)
            added.append(cls)

        sx_cls = to_tensor(normalize(X_tgt_atk[chosen])).to(device)
        with torch.no_grad():
            z_cls = encoder(sx_cls)
            proto = F.normalize(z_cls.mean(0), dim=0)

        if cls in updated:
            old_proto = F.normalize(head.weight.data[cls_idx], dim=0)
            head.weight.data[cls_idx] = F.normalize(
                (1.0 - PROTO_BLEND_EXISTING) * old_proto + PROTO_BLEND_EXISTING * proto,
                dim=0,
            )
        else:
            head.weight.data[cls_idx] = proto

        support_x.append(X_tgt_atk[chosen])
        support_y.append(np.full(take, cls_idx, dtype=np.int64))

    if not support_x:
        print(f'[Joint{tag}] No target support samples found.')
        return head, current_classes

    sx = to_tensor(normalize(np.vstack(support_x))).to(device)
    sy = torch.tensor(np.concatenate(support_y), dtype=torch.long, device=device)

    teacher = copy.deepcopy(head).to(device)
    teacher.eval()
    old_n = len(old_class_names)

    replay_pack = None
    if replay_mode == 'replay' and replay_buf:
        rz, ry = [], []
        for c_name, zb in replay_buf.items():
            if c_name not in old_class_names:
                continue
            take = min(REPLAY_PER_CLASS, len(zb))
            idx_r = torch.randperm(len(zb))[:take]
            rz.append(zb[idx_r].to(device))
            ry.append(torch.full((take,), current_classes.index(c_name), dtype=torch.long, device=device))
        if rz:
            replay_pack = (torch.cat(rz), torch.cat(ry))
    elif replay_mode == 'proto_replay' and replay_buf:
        replay_pack = sample_gaussian_replay_features(
            replay_buf, current_classes, old_class_names,
            n_per_class=REPLAY_SYNTH_PER_CLASS, seed=seed,
        )

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    focal_criterion = FocalLoss(alpha=0.5, gamma=2.0).to(device)
    last_loss_cls = torch.tensor(0.0, device=device)

    for step in range(steps):
        head.train()
        with torch.no_grad():
            z_tgt = encoder(sx)

        logits_tgt = head(z_tgt)
        loss_cls = focal_criterion(logits_tgt, sy)
        z_ref, y_ref = None, None

        if replay_pack is not None:
            z_ref, y_ref = replay_pack
        elif replay_mode == 'gaussian':
            gauss = sample_gaussian_replay_features(
                old_feature_stats, current_classes, old_class_names,
                n_per_class=GAUSS_REPLAY_PER_CLASS, seed=seed + step,
            )
            if gauss is not None:
                z_ref, y_ref = gauss
        elif replay_mode == 'lwf':
            z_ref = z_tgt

        loss_old_cls = torch.tensor(0.0, device=device)
        if y_ref is not None:
            # Full-logit CE is important: it prevents new classes from stealing old-class regions.
            loss_old_cls = F.cross_entropy(head(z_ref), y_ref)

        loss_d = torch.tensor(0.0, device=device)
        if lam > 0 and old_n > 0 and z_ref is not None and len(z_ref) > 0:
            with torch.no_grad():
                p_old = F.softmax(teacher(z_ref)[:, :old_n] / T, dim=-1)
            p_new = F.log_softmax(head(z_ref)[:, :old_n] / T, dim=-1)
            loss_d = F.kl_div(p_new, p_old, reduction='batchmean') * (T * T)

        loss_ewc = torch.tensor(0.0, device=device)
        if replay_mode == 'ewc' and ewc_state is not None and ewc_lambda > 0:
            loss_ewc = ewc_lambda * head_ewc_penalty(head, ewc_state)

        loss = loss_cls + OLD_CLASS_CLS_LAMBDA * loss_old_cls + lam * loss_d + loss_ewc

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        last_loss_cls = loss_cls.detach()
        if (step + 1) % 20 == 0:
            with torch.no_grad():
                pred = head(z_tgt).argmax(1)
                acc = (pred == sy).float().mean().item()
            print(f'[Joint{tag}|{replay_mode}] Step {step+1}/{steps}  cls_loss={last_loss_cls.item():.4f}  support_acc={acc:.3f}')

    if replay_mode == 'replay' and replay_buf is not None:
        with torch.no_grad():
            for cls in target_classes:
                idx = np.where(y_tgt_atk == cls)[0]
                if len(idx) == 0:
                    continue
                take = min(200, len(idx))
                chosen = rng.choice(idx, take, replace=False)
                xt = to_tensor(normalize(X_tgt_atk[chosen])).to(device)
                replay_buf[cls] = F.normalize(encoder(xt), p=2, dim=1).detach().cpu()

    print(f'[Joint{tag}] mode={replay_mode}  Added={added}  Updated={updated}  cls_loss={last_loss_cls.item():.4f}')
    return head, current_classes


# ?? Evaluation ????????????????????????????????????????????????????????????


def adapt_encoder_on_target(encoder, head, X_tgt_atk, y_tgt_atk, current_classes,
                            target_classes, seed=42, tag='',
                            ewc_state=None, ewc_lambda=0.0,
                            replay_mode='replay', replay_buf=None,
                            old_feature_stats=None, old_class_names=None,
                            distill_lambda=0.0):
    """Light target-domain adaptation of only the final transformer block.

    This is intentionally skipped by run_exp1_direction for no-raw-data modes.
    Without old raw inputs, moving the encoder is the easiest way to destroy old
    classes even when the old head rows are frozen.
    """
    set_seed(seed)
    rng = np.random.RandomState(seed)

    xs, ys = [], []
    for cls in target_classes:
        if cls not in current_classes:
            continue
        idx = np.where(y_tgt_atk == cls)[0]
        if len(idx) == 0:
            continue
        take = target_sample_quota(len(idx), TARGET_ADAPT_PER_CLASS, cls)
        chosen = rng.choice(idx, take, replace=(len(idx) < take))
        xs.append(X_tgt_atk[chosen])
        ys.append(np.full(take, current_classes.index(cls), dtype=np.int64))

    if not xs:
        print(f'[TargetAdapt{tag}] No target adaptation samples found.')
        return encoder, head

    X_adapt = np.vstack(xs)
    y_adapt = np.concatenate(ys)
    ds = TensorDataset(to_tensor(normalize(X_adapt)), torch.tensor(y_adapt, dtype=torch.long))
    ld = DataLoader(ds, batch_size=TARGET_ADAPT_BATCH, shuffle=True, pin_memory=True)

    encoder.unfreeze()
    for p in encoder.parameters():
        p.requires_grad = False
    for p in encoder.transformer.layers[-1].parameters():
        p.requires_grad = True
    for p in encoder.norm.parameters():
        p.requires_grad = True

    teacher = copy.deepcopy(head).to(device)
    teacher.eval()
    old_class_names = list(old_class_names or [])
    old_n = len(old_class_names)

    replay_pack = None
    if replay_mode == 'replay' and replay_buf:
        rz, ry = [], []
        for c_name, zb in replay_buf.items():
            if c_name not in old_class_names:
                continue
            take = min(REPLAY_PER_CLASS, len(zb))
            idx_r = torch.randperm(len(zb))[:take]
            rz.append(zb[idx_r].to(device))
            ry.append(torch.full((take,), current_classes.index(c_name), dtype=torch.long, device=device))
        if rz:
            replay_pack = (torch.cat(rz), torch.cat(ry))
    elif replay_mode == 'proto_replay' and replay_buf:
        replay_pack = sample_gaussian_replay_features(
            replay_buf, current_classes, old_class_names,
            n_per_class=REPLAY_SYNTH_PER_CLASS, seed=seed,
        )

    enc_params = [p for p in encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': enc_params, 'lr': TARGET_ADAPT_ENCODER_LR},
        {'params': head.parameters(), 'lr': TARGET_ADAPT_HEAD_LR},
    ], weight_decay=1e-4)

    best_loss, best_enc, best_head = float('inf'), None, None
    for ep in range(TARGET_ADAPT_EPOCHS):
        encoder.train()
        head.train()
        ep_loss, correct, total = 0.0, 0, 0
        for xb, yb in ld:
            xb = xb.to(device)
            yb = yb.to(device)

            z_cur = encoder(xb)
            logits = head(z_cur)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.04)

            loss_d = torch.tensor(0.0, device=device)
            loss_old_cls = torch.tensor(0.0, device=device)
            if distill_lambda > 0 and old_n > 0:
                if replay_pack is not None:
                    z_ref, y_ref = replay_pack
                elif replay_mode == 'lwf':
                    z_ref, y_ref = z_cur, None
                elif replay_mode == 'gaussian':
                    gauss = sample_gaussian_replay_features(
                        old_feature_stats, current_classes, old_class_names,
                        n_per_class=GAUSS_REPLAY_PER_CLASS, seed=seed + ep,
                    )
                    z_ref, y_ref = gauss if gauss is not None else (None, None)
                else:
                    z_ref, y_ref = None, None

                if z_ref is not None and len(z_ref) > 0:
                    with torch.no_grad():
                        p_old = F.softmax(teacher(z_ref)[:, :old_n] / T_VAL, dim=-1)
                    p_new = F.log_softmax(head(z_ref)[:, :old_n] / T_VAL, dim=-1)
                    loss_d = F.kl_div(p_new, p_old, reduction='batchmean') * (T_VAL * T_VAL)
                    if y_ref is not None:
                        loss_old_cls = F.cross_entropy(head(z_ref), y_ref)

            loss = loss + distill_lambda * loss_d + OLD_CLASS_CLS_LAMBDA * loss_old_cls
            if ewc_state is not None and ewc_lambda > 0:
                loss = loss + ewc_lambda * head_ewc_penalty(head, ewc_state)

            opt.zero_grad()
            loss.backward()
            if FREEZE_OLD_HEAD_ROWS and replay_mode in ['lwf', 'gaussian', 'ewc', 'proto_replay'] and old_n > 0 and head.weight.grad is not None:
                head.weight.grad[:old_n] = 0.0
            torch.nn.utils.clip_grad_norm_(enc_params + list(head.parameters()), 1.0)
            opt.step()

            ep_loss += loss.item()
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += len(yb)

        avg_loss = ep_loss / max(1, len(ld))
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_enc = copy.deepcopy(encoder.state_dict())
            best_head = copy.deepcopy(head.state_dict())

        if (ep + 1) % 3 == 0:
            print(f'[TargetAdapt{tag}] Ep {ep+1}/{TARGET_ADAPT_EPOCHS}  loss={avg_loss:.4f}  acc={correct/total:.3f}')

    encoder.load_state_dict(best_enc)
    head.load_state_dict(best_head)
    encoder.freeze()
    encoder.eval()
    head.eval()
    print(f'[TargetAdapt{tag}] Done. best_loss={best_loss:.4f}  samples={len(y_adapt)}')
    return encoder, head


def calibrate_target_head(encoder, head, X_tgt_atk, y_tgt_atk, current_classes,
                          target_classes, replay_buf=None, seed=42, tag='',
                          ewc_state=None, ewc_lambda=0.0,
                          replay_mode='replay', old_feature_stats=None,
                          old_class_names=None, distill_lambda=0.0):
    """Balanced target-domain calibration for the cosine head."""
    set_seed(seed)
    rng = np.random.RandomState(seed)
    encoder.eval()
    head.train()

    xs, ys = [], []
    for cls in target_classes:
        if cls not in current_classes:
            continue
        idx = np.where(y_tgt_atk == cls)[0]
        if len(idx) == 0:
            continue
        take = target_sample_quota(len(idx), TARGET_CALIB_PER_CLASS, cls)
        chosen = rng.choice(idx, take, replace=(len(idx) < take))
        xs.append(X_tgt_atk[chosen])
        ys.append(np.full(take, current_classes.index(cls), dtype=np.int64))

    if not xs:
        print(f'[TargetCalib{tag}] No target calibration samples found.')
        return head

    X_cal = np.vstack(xs)
    y_cal = np.concatenate(ys)
    ds = TensorDataset(to_tensor(normalize(X_cal)), torch.tensor(y_cal, dtype=torch.long))
    ld = DataLoader(ds, batch_size=TARGET_CALIB_BATCH, shuffle=True, pin_memory=True)

    teacher = copy.deepcopy(head).to(device)
    teacher.eval()
    old_class_names = list(old_class_names or [])
    old_n = len(old_class_names)

    replay_pack = None
    if replay_mode == 'replay' and replay_buf:
        rz, ry = [], []
        for c_name, zb in replay_buf.items():
            if c_name not in old_class_names:
                continue
            take = min(REPLAY_PER_CLASS, len(zb))
            idx_r = torch.randperm(len(zb))[:take]
            rz.append(zb[idx_r].to(device))
            ry.append(torch.full((take,), current_classes.index(c_name), dtype=torch.long, device=device))
        if rz:
            replay_pack = (torch.cat(rz), torch.cat(ry))
    elif replay_mode == 'proto_replay' and replay_buf:
        replay_pack = sample_gaussian_replay_features(
            replay_buf, current_classes, old_class_names,
            n_per_class=REPLAY_SYNTH_PER_CLASS, seed=seed,
        )

    opt = torch.optim.AdamW(head.parameters(), lr=TARGET_CALIB_LR, weight_decay=1e-4)
    best_loss, best_state = float('inf'), None
    focal = FocalLoss(alpha=0.75, gamma=1.5).to(device)

    for ep in range(TARGET_CALIB_EPOCHS):
        ep_loss, correct, total = 0.0, 0, 0
        for xb, yb in ld:
            xb = xb.to(device)
            yb = yb.to(device)
            with torch.no_grad():
                z = encoder(xb)

            logits = head(z)
            loss_cls = focal(logits, yb)

            loss_d = torch.tensor(0.0, device=device)
            loss_old_cls = torch.tensor(0.0, device=device)
            if distill_lambda > 0 and old_n > 0:
                if replay_pack is not None:
                    z_ref, y_ref = replay_pack
                elif replay_mode == 'lwf':
                    z_ref, y_ref = z, None
                elif replay_mode == 'gaussian':
                    gauss = sample_gaussian_replay_features(
                        old_feature_stats, current_classes, old_class_names,
                        n_per_class=GAUSS_REPLAY_PER_CLASS, seed=seed + ep,
                    )
                    z_ref, y_ref = gauss if gauss is not None else (None, None)
                else:
                    z_ref, y_ref = None, None

                if z_ref is not None and len(z_ref) > 0:
                    with torch.no_grad():
                        p_old = F.softmax(teacher(z_ref)[:, :old_n] / T_VAL, dim=-1)
                    p_new = F.log_softmax(head(z_ref)[:, :old_n] / T_VAL, dim=-1)
                    loss_d = F.kl_div(p_new, p_old, reduction='batchmean') * (T_VAL * T_VAL)
                    if y_ref is not None:
                        loss_old_cls = F.cross_entropy(head(z_ref), y_ref)

            loss = loss_cls + distill_lambda * loss_d + OLD_CLASS_CLS_LAMBDA * loss_old_cls
            if ewc_state is not None and ewc_lambda > 0:
                loss = loss + ewc_lambda * head_ewc_penalty(head, ewc_state)

            opt.zero_grad()
            loss.backward()
            if FREEZE_OLD_HEAD_ROWS and replay_mode in ['lwf', 'gaussian', 'ewc', 'proto_replay'] and old_n > 0 and head.weight.grad is not None:
                head.weight.grad[:old_n] = 0.0
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()

            ep_loss += loss.item()
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += len(yb)

        avg_loss = ep_loss / max(1, len(ld))
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = copy.deepcopy(head.state_dict())

        if (ep + 1) % 5 == 0:
            print(f'[TargetCalib{tag}] Ep {ep+1}/{TARGET_CALIB_EPOCHS}  loss={avg_loss:.4f}  acc={correct/total:.3f}')

    head.load_state_dict(best_state)
    head.eval()
    print(f'[TargetCalib{tag}] Done. best_loss={best_loss:.4f}  samples={len(y_cal)}')
    return head


def tune_macro_f1_logit_bias(encoder, head, X_tgt_atk, y_tgt_atk, current_classes,
                             target_classes, seed=42, tag=''):
    """Coordinate-search per-class logit bias to maximize balanced target macro-F1."""
    from sklearn.metrics import f1_score

    set_seed(seed)
    rng = np.random.RandomState(seed)
    encoder.eval()
    head.eval()

    xs, ys = [], []
    active_indices = []
    for cls in target_classes:
        if cls not in current_classes:
            continue
        cls_idx = current_classes.index(cls)
        idx = np.where(y_tgt_atk == cls)[0]
        if len(idx) == 0:
            continue
        take = target_sample_quota(len(idx), TARGET_BIAS_PER_CLASS, cls)
        chosen = rng.choice(idx, take, replace=(len(idx) < take))
        xs.append(X_tgt_atk[chosen])
        ys.append(np.full(take, cls_idx, dtype=np.int64))
        active_indices.append(cls_idx)

    bias = torch.zeros(len(current_classes), dtype=torch.float32, device=device)
    if not xs:
        return bias

    X_cal = np.vstack(xs)
    y_cal = np.concatenate(ys)
    xt = to_tensor(normalize(X_cal)).to(device)

    logits_all = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            logits_all.append(head(encoder(xt[i:i + 512])).cpu())
    logits_all = torch.cat(logits_all, dim=0).numpy()

    active = sorted(set(active_indices))
    inactive = [i for i in range(len(current_classes)) if i not in active]
    logits_all[:, inactive] = -1e9

    bias_np = np.zeros(len(current_classes), dtype=np.float32)

    def objective(b):
        pred = (logits_all + b.reshape(1, -1)).argmax(axis=1)
        mf1 = f1_score(y_cal, pred, labels=active, average='macro', zero_division=0)
        acc = (pred == y_cal).mean()
        return mf1 + MACRO_BIAS_ACC_WEIGHT * acc, mf1, acc

    best_obj, best_f1, best_acc = objective(bias_np)
    for _ in range(MACRO_BIAS_PASSES):
        improved = False
        for cls_idx in active:
            base = bias_np[cls_idx]
            local_best = (best_obj, best_f1, best_acc, base)
            for delta in MACRO_BIAS_GRID:
                bias_np[cls_idx] = base + float(delta)
                obj, mf1, acc = objective(bias_np)
                if obj > local_best[0] + 1e-8:
                    local_best = (obj, mf1, acc, bias_np[cls_idx])
            bias_np[cls_idx] = local_best[3]
            if local_best[0] > best_obj + 1e-8:
                best_obj, best_f1, best_acc = local_best[:3]
                improved = True
        if not improved:
            break

    bias_np[active] = bias_np[active] - bias_np[active].mean()
    bias = torch.tensor(bias_np, dtype=torch.float32, device=device)

    print(f'[MacroBias{tag}] calibration macro_f1={best_f1:.4f} acc={best_acc:.4f}')
    for idx in active:
        print(f'  {current_classes[idx]:>16s}: bias={bias[idx].item():+.3f}')
    return bias

def learn_target_logit_bias(encoder, head, X_tgt_atk, y_tgt_atk, current_classes,
                            target_classes, seed=42, tag=''):
    """Learn a small per-class inference bias on balanced target calibration data."""
    set_seed(seed)
    rng = np.random.RandomState(seed)
    encoder.eval()
    head.eval()

    xs, ys = [], []
    active_indices = []
    for cls in target_classes:
        if cls not in current_classes:
            continue
        cls_idx = current_classes.index(cls)
        idx = np.where(y_tgt_atk == cls)[0]
        if len(idx) == 0:
            continue
        take = target_sample_quota(len(idx), TARGET_BIAS_PER_CLASS, cls)
        chosen = rng.choice(idx, take, replace=(len(idx) < take))
        xs.append(X_tgt_atk[chosen])
        ys.append(np.full(take, cls_idx, dtype=np.int64))
        active_indices.append(cls_idx)

    bias = torch.zeros(len(current_classes), dtype=torch.float32, device=device)
    if not xs:
        return bias

    X_cal = np.vstack(xs)
    y_cal = torch.tensor(np.concatenate(ys), dtype=torch.long, device=device)
    xt = to_tensor(normalize(X_cal)).to(device)

    logits_all = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            logits_all.append(head(encoder(xt[i:i + 512])))
    logits_all = torch.cat(logits_all, dim=0)

    active = torch.tensor(sorted(set(active_indices)), dtype=torch.long, device=device)
    class_counts = torch.bincount(y_cal, minlength=len(current_classes)).float().to(device)
    weights = torch.zeros(len(current_classes), device=device)
    weights[active] = 1.0 / torch.sqrt(class_counts[active].clamp_min(1.0))
    weights[active] = weights[active] / weights[active].mean().clamp_min(1e-8)

    bias_param = torch.zeros(len(current_classes), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([bias_param], lr=TARGET_BIAS_LR)

    for ep in range(TARGET_BIAS_EPOCHS):
        logits = logits_all + bias_param.view(1, -1)
        inactive = torch.ones(len(current_classes), dtype=torch.bool, device=device)
        inactive[active] = False
        logits[:, inactive] = -1e9
        loss = F.cross_entropy(logits, y_cal, weight=weights, label_smoothing=0.02)
        loss = loss + TARGET_BIAS_L2 * (bias_param[active] ** 2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        bias[active] = bias_param[active]
        bias[active] = bias[active] - bias[active].mean()

    print(f'[BiasTune{tag}] learned target logit bias:')
    for idx in active.detach().cpu().numpy().tolist():
        print(f'  {current_classes[idx]:>16s}: bias={bias[idx].item():+.3f}')
    return bias

def make_target_logit_bias(class_order, y_tgt_train, strength=LOGIT_PRIOR_STRENGTH,
                           smooth=LOGIT_PRIOR_SMOOTH):
    """Create log-prior bias to reduce over-prediction of tiny target classes."""
    counts = Counter(y_tgt_train)
    target_set = set(y_tgt_train)
    bias = torch.zeros(len(class_order), dtype=torch.float32, device=device)

    active = [i for i, c in enumerate(class_order) if c in target_set]
    if not active:
        return bias

    vals = []
    for i in active:
        vals.append(math.log(float(counts[class_order[i]]) + smooth))
    vals = torch.tensor(vals, dtype=torch.float32, device=device)
    vals = vals - vals.mean()

    for pos, i in enumerate(active):
        bias[i] = strength * vals[pos]

    # NB15-specific correction: rare oversampling helps Worms/Analysis recall,
    # but can over-predict them and hurt Generic. Apply only when NB15 classes exist.
    if {'Generic', 'Worms', 'Analysis'}.issubset(target_set):
        for cls, delta in NB15_FINAL_BIAS.items():
            if cls in class_order:
                bias[class_order.index(cls)] += float(delta)

    print('Target prior logit bias:')
    for i in active:
        print(f'  {class_order[i]:>16s}: count={counts[class_order[i]]:>7d}, bias={bias[i].item():+.3f}')
    return bias

def make_combined_logit_bias(class_order, y_old_train, y_new_train,
                             strength=EVAL_PRIOR_STRENGTH,
                             smooth=LOGIT_PRIOR_SMOOTH):
    """Small eval prior for catastrophic-forgetting tests using old + new labels.

    The older target-only prior made new classes too attractive during old+new
    evaluation. This one calibrates every class that appears in the combined
    test universe, so it is less biased against old classes.
    """
    counts = Counter(list(y_old_train) + list(y_new_train))
    active = [i for i, c in enumerate(class_order) if c in counts]
    bias = torch.zeros(len(class_order), dtype=torch.float32, device=device)
    if not active or strength <= 0:
        return bias

    vals = torch.tensor(
        [math.log(float(counts[class_order[i]]) + smooth) for i in active],
        dtype=torch.float32,
        device=device,
    )
    vals = vals - vals.mean()
    for pos, i in enumerate(active):
        bias[i] = strength * vals[pos]

    print('Combined old+new eval logit bias:')
    for i in active:
        print(f'  {class_order[i]:>16s}: count={counts[class_order[i]]:>7d}, bias={bias[i].item():+.3f}')
    return bias




def evaluate(encoder, head, X_test, y_test_str, class_order, novel_classes=None, tag='eval'):
    encoder.eval()
    head.eval()
    if novel_classes is None:
        novel_classes = set()
    else:
        novel_classes = set(novel_classes)

    c2i = {c: i for i, c in enumerate(class_order)}
    y_int = np.array([c2i.get(c, -1) for c in y_test_str])
    valid = y_int >= 0

    if valid.sum() == 0:
        print(f'[{tag}] No valid samples!')
        return {'acc': 0.0, 'macro_f1': 0.0}

    Xv, yv = X_test[valid], y_int[valid]
    xt = to_tensor(normalize(Xv)).to(device)

    preds = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            logits = head(encoder(xt[i:i + 512]))
            source_indices = [
                j for j, c in enumerate(class_order)
                if c not in novel_classes and c not in set(y_test_str)
            ]
            if source_indices:
                logits[:, source_indices] = -1e9
            preds.extend(logits.argmax(1).cpu().numpy())
    preds = np.array(preds)

    acc = accuracy_score(yv, preds)
    from sklearn.metrics import f1_score
    mf1 = f1_score(yv, preds, average='macro', zero_division=0)

    display = [f'{c} (unseen)' if c in novel_classes else c for c in class_order]
    labels_idx = np.arange(len(class_order))
    present_classes = np.unique(yv)
    active_labels = [i for i in labels_idx if i in present_classes]
    active_display = [display[i] for i in active_labels]

    print(f'\n[{tag}]  Acc={acc:.4f}  Macro-F1={mf1:.4f}')
    print(classification_report(yv, preds, labels=active_labels, target_names=active_display, zero_division=0))

    cm = confusion_matrix(yv, preds, labels=labels_idx)
    valid_rows = cm.sum(axis=1) > 0
    cm_filtered = cm[valid_rows, :]
    cm_p_filtered = cm_filtered.astype(float) / (cm_filtered.sum(1, keepdims=True) + 1e-8)

    x_display = display
    y_display = [display[i] for i in range(len(display)) if valid_rows[i]]
    ann = [
        [f'{cm_filtered[i, j]}\n({cm_p_filtered[i, j]:.0%})' for j in range(cm_filtered.shape[1])]
        for i in range(cm_filtered.shape[0])
    ]

    fig_w = max(8, len(x_display) * 1.2)
    fig_h = max(4, len(y_display) * 1.2)
    plt.figure(figsize=(fig_w, fig_h))
    sns.heatmap(
        cm_p_filtered,
        annot=np.array(ann),
        fmt='',
        cmap='Blues',
        xticklabels=x_display,
        yticklabels=y_display,
        annot_kws={'size': 13},
        cbar=False,
    )
    plt.title(f'{EXP_TAG}\n{tag}  |  Macro-F1={mf1:.3f}', fontsize=24, fontweight='bold', pad=14)
    plt.xlabel('Predicted', fontsize=15)
    plt.ylabel('True', fontsize=15)
    plt.xticks(rotation=45, ha='right', fontsize=15)
    plt.yticks(rotation=0, fontsize=15)
    plt.tight_layout()
    plt.show()

    return {'acc': acc, 'macro_f1': mf1}


def evaluate_with_mask(encoder, head, X_test, y_test_str,
                       class_order, novel_classes, source_classes, tag,
                       logit_bias=None, display_classes=None):
    encoder.eval()
    head.eval()
    novel_classes = set(novel_classes or [])
    source_classes = set(source_classes or [])

    c2i = {c: i for i, c in enumerate(class_order)}
    y_int = np.array([c2i.get(c, -1) for c in y_test_str])
    valid = y_int >= 0

    if valid.sum() == 0:
        print(f'[{tag}] No valid samples!')
        return {'acc': 0.0, 'macro_f1': 0.0}

    Xv, yv = X_test[valid], y_int[valid]
    xt = to_tensor(normalize(Xv)).to(device)

    test_classes_in_data = set(y_test_str)
    mask_out = [i for i, c in enumerate(class_order) if c in source_classes and c not in test_classes_in_data]

    preds = []
    with torch.no_grad():
        for i in range(0, len(xt), 512):
            logits = head(encoder(xt[i:i + 512]))
            if logit_bias is not None:
                logits = logits + logit_bias.view(1, -1)
            # Optional pairwise rescue for known confusions.
            for prefer, against, thr, bump in PAIRWISE_RESCUE:
                if prefer in class_order and against in class_order:
                    ip = class_order.index(prefer)
                    ia = class_order.index(against)
                    # If against only barely wins, let prefer compete.
                    close = (logits[:, ia] - logits[:, ip]) < float(thr)
                    logits[close, ip] = logits[close, ip] + float(bump)

            if mask_out:
                logits[:, mask_out] = -1e9
            preds.extend(logits.argmax(1).cpu().numpy())
    preds = np.array(preds)

    from sklearn.metrics import f1_score
    acc = accuracy_score(yv, preds)
    mf1 = f1_score(yv, preds, average='macro', zero_division=0)

    display = [f'{c} (unseen)' if c in novel_classes else c for c in class_order]
    labels_idx = np.arange(len(class_order))
    present = np.unique(yv)
    active = [i for i in labels_idx if i in present]
    active_display = [display[i] for i in active]

    print(f'\n[{tag}]  Acc={acc:.4f}  Macro-F1={mf1:.4f}')
    print(classification_report(yv, preds, labels=active, target_names=active_display, zero_division=0))

    _ret = {'acc': acc, 'macro_f1': mf1, 'y_true': np.asarray(yv), 'preds': np.asarray(preds), 'class_order': list(class_order), 'novel_classes': sorted(set(novel_classes)), 'display_classes': (list(display_classes) if display_classes is not None else None)}
    if globals().get('SAVE_TSNE_EMB') and not globals().get('_TSNE_DONE'):
        _idx = np.random.RandomState(0).choice(len(xt), min(3000, len(xt)), replace=False)
        _xts = xt[torch.as_tensor(_idx)]
        with torch.no_grad():
            _z = torch.cat([encoder(_xts[_b:_b + 512]) for _b in range(0, len(_xts), 512)]).cpu().numpy()
        np.savez_compressed('tsne_emb.npz', emb=_z, y=np.asarray(yv)[_idx], class_order=np.array(list(class_order), dtype=object))
        globals()['_TSNE_DONE'] = True
        print('[SAVED tsne_emb.npz] ' + str(_z.shape))
    if not SHOW_PER_SEED_CM:
        return _ret
    if display_classes is None:
        col_indices = [i for i in labels_idx if (i in present or i in np.unique(preds))]
    else:
        col_indices = [c2i[c] for c in display_classes if c in c2i]
        pred_extra = [i for i in np.unique(preds) if i not in col_indices]
        col_indices += pred_extra

    row_indices = active
    all_indices = list(dict.fromkeys(row_indices + col_indices))
    cm_all = confusion_matrix(yv, preds, labels=all_indices)
    row_pos = [all_indices.index(i) for i in row_indices]
    col_pos = [all_indices.index(i) for i in col_indices]
    cm = cm_all[np.ix_(row_pos, col_pos)]
    cm_p = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-8)

    x_disp = [display[i] for i in col_indices]
    y_disp = [display[i] for i in row_indices]
    ann = [[f'{cm[i, j]}\n({cm_p[i, j]:.0%})' for j in range(cm.shape[1])] for i in range(cm.shape[0])]

    fig_w = max(8, len(x_disp) * 1.2)
    fig_h = max(4, len(y_disp) * 1.2)
    plt.figure(figsize=(fig_w, fig_h))
    sns.heatmap(cm_p, annot=np.array(ann), fmt='', cmap='Blues',
                xticklabels=x_disp, yticklabels=y_disp,
                annot_kws={'size': 13}, cbar=False)
    plt.title(f'{EXP_TAG}\n{tag}  |  Macro-F1={mf1:.3f}', fontsize=24, fontweight='bold', pad=14)
    plt.xlabel('Predicted', fontsize=15)
    plt.ylabel('True', fontsize=15)
    plt.xticks(rotation=45, ha='right', fontsize=15)
    plt.yticks(rotation=0, fontsize=15)
    plt.tight_layout()
    plt.show()
    return _ret




def run_exp1_direction(direction, X_pre_ben,
                       X_meta_atk_tr, y_meta_atk_tr,
                       X_meta_atk_te, y_meta_atk_te,
                       X_tgt_atk_tr, y_tgt_atk_tr,
                       X_tgt_atk_te, y_tgt_atk_te,
                       seed=42,
                       replay_mode='replay'):
    print()
    print('=' * 50)
    print(f'  Experiment 1: {direction} (seed={seed}, mode={replay_mode})')
    print('=' * 50)

    encoder = pretrain_autoencoder(X_pre_ben, seed=seed, tag=f'_{direction}_S{seed}_SourceBenign')

    meta_classes = sorted(set(y_meta_atk_tr))
    tgt_atk_classes = sorted(set(y_tgt_atk_tr))
    print(f'  Meta attack classes ({len(meta_classes)}): {meta_classes}')
    print(f'  Target attack classes ({len(tgt_atk_classes)}): {tgt_atk_classes}')

    meta_head, _, n_way_used = meta_train_anil(
        encoder,
        X_meta_atk_tr,
        y_meta_atk_tr,
        n_way=N_WAY,
        k_shot=K_SHOT,
        q_query=Q_QUERY,
        epochs=META_EPOCHS,
        meta_lr=META_LR,
        inner_lr=INNER_LR,
        inner_steps=INNER_STEPS,
        seed=seed,
        tag=f'_{direction}_S{seed}',
    )

    print(f'  Building calibrated target/meta head from ANIL initialization ({n_way_used}-way episodes).')
    head = init_source_head_from_prototypes(
        encoder,
        X_meta_atk_tr,
        y_meta_atk_tr,
        meta_classes,
        meta_head=meta_head,
        seed=seed,
    )
    head = calibrate_source_head(
        encoder,
        head,
        X_meta_atk_tr,
        y_meta_atk_tr,
        meta_classes,
        seed=seed,
        tag=f'_{direction}_S{seed}',
    )

    current_classes = list(meta_classes)
    # E11b: base-F1 BEFORE integrating any novel attack (base-only label space)
    _before_res = evaluate_with_mask(encoder, head, X_meta_atk_te, y_meta_atk_te, list(meta_classes),
                                     novel_classes=set(), source_classes=set(), tag=f'{direction}-BEFORE-S{seed}')
    _base_f1_before = float(_before_res['macro_f1'])
    replay = build_replay(encoder, X_meta_atk_tr, y_meta_atk_tr, seed=seed) if replay_mode == 'replay' else {}
    proto_replay = build_proto_replay(encoder, X_meta_atk_tr, y_meta_atk_tr, seed=seed) if replay_mode == 'proto_replay' else {}
    old_feature_stats = build_feature_stats(
        encoder,
        X_meta_atk_tr,
        y_meta_atk_tr,
        meta_classes,
        per_class=SOURCE_CALIB_PER_CLASS,
        seed=seed,
    ) if replay_mode in ['proto_replay', 'gaussian'] else None

    ewc_state = build_head_ewc_state(
        encoder,
        head,
        X_meta_atk_tr,
        y_meta_atk_tr,
        meta_classes,
        per_class=EWC_PER_CLASS,
        seed=seed,
    ) if replay_mode == 'ewc' else None

    head, current_classes = integrate_targets_joint(
        encoder,
        head,
        X_tgt_atk_tr,
        y_tgt_atk_tr,
        current_classes,
        (proto_replay if replay_mode == 'proto_replay' else replay),
        tgt_atk_classes,
        shots=TARGET_SUPPORT_PER_CLASS,
        steps=TARGET_JOINT_STEPS,
        lr=INNER_LR,
        lam=LAMBDA_VAL,
        T=T_VAL,
        seed=seed,
        tag=f'_{direction}_S{seed}',
        replay_mode=replay_mode,
        old_feature_stats=old_feature_stats,
        ewc_state=ewc_state,
        ewc_lambda=EWC_LAMBDA if replay_mode == 'ewc' else 0.0,
    )

    if replay_mode in SKIP_ENCODER_ADAPT_MODES:
        print(f'[TargetAdapt_{direction}_S{seed}] Skipping encoder target adaptation for {replay_mode}; preserving old-class feature space.')
    else:
        encoder, head = adapt_encoder_on_target(
            encoder,
            head,
            X_tgt_atk_tr,
            y_tgt_atk_tr,
            current_classes,
            tgt_atk_classes,
            seed=seed,
            tag=f'_{direction}_S{seed}',
            ewc_state=ewc_state,
            ewc_lambda=EWC_LAMBDA if replay_mode == 'ewc' else 0.0,
            replay_mode=replay_mode,
            replay_buf=(proto_replay if replay_mode == 'proto_replay' else replay),
            old_feature_stats=old_feature_stats,
            old_class_names=meta_classes,
            distill_lambda=ADAPT_DISTILL_LAMBDA if replay_mode in ['replay', 'proto_replay', 'lwf', 'gaussian'] else 0.0,
        )

    head = calibrate_target_head(
        encoder,
        head,
        X_tgt_atk_tr,
        y_tgt_atk_tr,
        current_classes,
        tgt_atk_classes,
        replay_buf=(proto_replay if replay_mode == 'proto_replay' else (replay if replay_mode == 'replay' else None)),
        seed=seed,
        tag=f'_{direction}_S{seed}',
        ewc_state=ewc_state,
        ewc_lambda=0.5 * EWC_LAMBDA if replay_mode == 'ewc' else 0.0,
        replay_mode=replay_mode,
        old_feature_stats=old_feature_stats,
        old_class_names=meta_classes,
        distill_lambda=CALIB_DISTILL_LAMBDA if replay_mode in ['replay', 'proto_replay', 'lwf', 'gaussian'] else 0.0,
    )

    X_eval = np.vstack([X_meta_atk_te, X_tgt_atk_te])
    y_eval = np.concatenate([y_meta_atk_te, y_tgt_atk_te])
    mask_te = np.isin(y_eval, current_classes)
    novel_eval_classes = {c for c in tgt_atk_classes if c not in meta_classes}

    target_display = [c for c in tgt_atk_classes if c in current_classes]
    source_only_display = [c for c in current_classes if c not in target_display]
    if 'Backdoor' in target_display:
        target_display = ['Backdoor'] + [c for c in target_display if c != 'Backdoor']
    diagnostic_order = source_only_display + target_display

    prior_bias = make_combined_logit_bias(current_classes, y_meta_atk_tr, y_tgt_atk_tr)
    res = evaluate_with_mask(
        encoder,
        head,
        X_eval[mask_te],
        y_eval[mask_te],
        current_classes,
        novel_classes=novel_eval_classes,
        source_classes=set(),
        tag=f'{direction}-{replay_mode}-S{seed}',
        logit_bias=prior_bias,
        display_classes=diagnostic_order,
    )
    res['base_f1_before'] = _base_f1_before
    res['meta_classes'] = list(meta_classes)
    res['novel_classes'] = list(novel_eval_classes)
    res['before_ytrue'] = np.asarray(_before_res['y_true'])
    res['before_preds'] = np.asarray(_before_res['preds'])
    res['before_classes'] = list(_before_res['class_order'])
    return res





SAVE_TSNE_EMB = True   # save encoder embeddings (first eval) -> tsne_emb.npz for the t-SNE figure

# =====================================================================================
#  E6 : K-SHOT SWEEP  (K in {1, 5, 10, 20})   --  ANIL main-line ablation
# -------------------------------------------------------------------------------------
#  Requested by FSL reviewers (1-shot / 5-shot). SAME data + SAME ANIL pipeline as the
#  Base main line; the ONLY variable is K = number of labeled samples per NOVEL
#  (target-only) attack class.
#
#  TRUE few-shot: for every novel class we cap ALL budgets at K -- prototype support,
#  encoder target-adaptation, head calibration, and rare-class oversampling (via the
#  target_sample_quota override below). Old classes (C_old) keep their full memory.
#  Meta-training episodes also use K-shot, so train/test shot is matched (BFS-NID III-C1).
# =====================================================================================
import collections

E6_KS = [10]
E6_MERGED_BENIGN = True   # exp1: False (source benign) | exp3: True (merged benign)
E6_BASE_TAG = EXP_TAG                   # e.g. 'BASE | Exp1'
E6_K = 10
E6_SOURCE_CLASSES = set()

_orig_run_exp1_direction = run_exp1_direction


def target_sample_quota(n, normal_quota, cls=None):
    """E6 override: novel (target-only) classes are limited to E6_K labeled samples."""
    if cls is not None and cls not in E6_SOURCE_CLASSES:
        return min(E6_K, n)
    if cls in TARGET_CLASS_QUOTA:
        return TARGET_CLASS_QUOTA[cls]
    if n < TARGET_RARE_THRESHOLD:
        return TARGET_RARE_PER_CLASS
    return min(normal_quota, n)


def run_e6_direction(direction, X_pre_ben, X_meta_tr, y_meta_tr, X_meta_te, y_meta_te,
                     X_tgt_tr, y_tgt_tr, X_tgt_te, y_tgt_te, seed):
    global E6_SOURCE_CLASSES
    E6_SOURCE_CLASSES = set(sorted(set(y_meta_tr)))   # C_old; everything else is few-shot novel
    return _orig_run_exp1_direction(
        direction=direction, X_pre_ben=X_pre_ben,
        X_meta_atk_tr=X_meta_tr, y_meta_atk_tr=y_meta_tr,
        X_meta_atk_te=X_meta_te, y_meta_atk_te=y_meta_te,
        X_tgt_atk_tr=X_tgt_tr, y_tgt_atk_tr=y_tgt_tr,
        X_tgt_atk_te=X_tgt_te, y_tgt_atk_te=y_tgt_te,
        seed=seed, replay_mode='proto_replay')


def main():
    global K_SHOT, TARGET_SUPPORT_PER_CLASS, E6_K, EXP_TAG

    print('\n' + '=' * 60)
    print('[' + E6_BASE_TAG + '] E6 K-shot sweep  K in ' + str(E6_KS))
    print('=' * 60)

    print('\nLoading datasets...')
    X_ton, y_ton = load_ton()
    X_cic, y_cic = load_cic(splits=('train', 'test'))
    X_ton_ben, X_ton_atk, y_ton_atk = split_benign_attack(X_ton, y_ton)
    X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
    X_ton_atk_tr, X_ton_atk_te, y_ton_atk_tr, y_ton_atk_te = safe_stratified_train_test_split(
        X_ton_atk, y_ton_atk, test_size=0.2, seed=42, tag='TON attack split')
    X_cic_atk_tr, X_cic_atk_te, y_cic_atk_tr, y_cic_atk_te = safe_stratified_train_test_split(
        X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')

    X_ben_merged = np.vstack([X_ton_ben, X_cic_ben])
    pre_cic = X_ben_merged if E6_MERGED_BENIGN else X_cic_ben
    pre_ton = X_ben_merged if E6_MERGED_BENIGN else X_ton_ben

    experiments = [
        ('CIC_to_TON', pre_cic, X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te,
         X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te),
        ('TON_to_CIC', pre_ton, X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te,
         X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te),
    ]

    results = {}
    for K in E6_KS:
        K_SHOT = K
        TARGET_SUPPORT_PER_CLASS = K
        E6_K = K
        EXP_TAG = E6_BASE_TAG + ' K=' + str(K)
        print('\n' + '#' * 60)
        print('###  K = ' + str(K) + '-shot')
        print('#' * 60)
        for seed in SEEDS:
            for exp in experiments:
                direction = exp[0]
                res = run_e6_direction(*exp, seed=seed)
                results[direction + '_K' + str(K) + '_S' + str(seed)] = res

    # ===== aggregate: Macro-F1 vs K =====
    agg = collections.defaultdict(list)
    for key, m in results.items():
        rest, _seed = key.rsplit('_S', 1)
        direction, kpart = rest.rsplit('_K', 1)
        agg[(direction, int(kpart))].append(float(m['macro_f1']))

    # --- E7: per-seed Macro-F1 CSV (for paired significance test) ---
    _ps_rows = []
    for _key, _m in results.items():
        _rest, _seed = _key.rsplit('_S', 1)
        _dir, _kpart = _rest.rsplit('_K', 1)
        _row = {'exp_tag': E6_BASE_TAG, 'experiment': _dir, 'K': int(_kpart),
                'seed': _seed, 'macro_f1': float(_m['macro_f1'])}
        if 'y_true' in _m and 'preds' in _m and 'class_order' in _m:
            from sklearn.metrics import f1_score as _f1s
            _co = list(_m['class_order']); _nov = set(_m.get('novel_classes') or [])
            _pf = _f1s(_m['y_true'], _m['preds'], labels=list(range(len(_co))), average=None, zero_division=0)
            _present = set(np.unique(_m['y_true']).tolist())
            _bi = [i for i, c in enumerate(_co) if c not in _nov and i in _present]
            _ni = [i for i, c in enumerate(_co) if c in _nov and i in _present]
            _row['base_f1'] = float(np.mean([_pf[i] for i in _bi])) if _bi else float('nan')
            _row['novel_f1'] = float(np.mean([_pf[i] for i in _ni])) if _ni else float('nan')
        _ps_rows.append(_row)
    _ps_name = 'per_seed_' + E6_BASE_TAG.replace(' ', '').replace('|', '_') + '.csv'
    pd.DataFrame(_ps_rows).to_csv(_ps_name, index=False)
    print('[SAVED per-seed] ' + _ps_name + '  (rows=' + str(len(_ps_rows)) + ')')

    # --- FULL METRICS (precision/recall/F1 + TP/FP/FN/TN per class) + raw preds (never re-run for a metric again) ---
    from sklearn.metrics import confusion_matrix as _cmf
    _mrows = []; _npz_data = {}
    for _key, _m in results.items():
        if not ('y_true' in _m and 'preds' in _m and 'class_order' in _m):
            continue
        _rest, _seed = _key.rsplit('_S', 1)
        _dir, _kp = _rest.rsplit('_K', 1)
        _co = list(_m['class_order']); _nov = set(_m.get('novel_classes') or [])
        _yt = np.asarray(_m['y_true']); _pr = np.asarray(_m['preds'])
        _cm = _cmf(_yt, _pr, labels=list(range(len(_co))))
        _tot = int(_cm.sum())
        _npz_data[_key + '__ytrue'] = _yt
        _npz_data[_key + '__preds'] = _pr
        _npz_data[_key + '__classes'] = np.array(_co, dtype=object)
        for _i, _c in enumerate(_co):
            _tp = int(_cm[_i, _i]); _fp = int(_cm[:, _i].sum() - _tp); _fn = int(_cm[_i, :].sum() - _tp)
            _tn = int(_tot - _tp - _fp - _fn)
            _prec = _tp / (_tp + _fp) if (_tp + _fp) else 0.0
            _rec = _tp / (_tp + _fn) if (_tp + _fn) else 0.0
            _f1c = 2 * _prec * _rec / (_prec + _rec) if (_prec + _rec) else 0.0
            _mrows.append({'exp_tag': E6_BASE_TAG, 'direction': _dir, 'K': int(_kp), 'seed': _seed,
                           'class': _c, 'group': ('novel' if _c in _nov else 'base'),
                           'support': int(_cm[_i, :].sum()),
                           'precision': round(_prec, 4), 'recall': round(_rec, 4), 'f1': round(_f1c, 4),
                           'TP': _tp, 'FP': _fp, 'FN': _fn, 'TN': _tn})
    _tagf = E6_BASE_TAG.replace(' ', '').replace('|', '_')
    pd.DataFrame(_mrows).to_csv('metrics_' + _tagf + '.csv', index=False)
    np.savez_compressed('preds_' + _tagf + '.npz', **_npz_data)
    print('[SAVED metrics] metrics_' + _tagf + '.csv  (' + str(len(_mrows)) + ' per-class rows)  + preds_' + _tagf + '.npz')

    directions = sorted({d for (d, k) in agg})
    print('\n' + '=' * 66)
    print('[' + E6_BASE_TAG + ']  E6 RESULTS  Macro-F1 vs K  (' + str(len(SEEDS)) + ' seeds)')
    print('=' * 66)

    rows = []
    for d in directions:
        print('\n----- ' + E6_BASE_TAG + '  |  ' + d + '  (Macro-F1 vs K) -----')
        for K in E6_KS:
            vals = np.array(agg[(d, K)], dtype=float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            print('   K=' + str(K).rjust(2) + '-shot : Macro-F1 = ' + format(mean, '.4f') + ' +/- ' + format(std, '.4f') + '  (n=' + str(len(vals)) + ')')
            rows.append({'exp_tag': E6_BASE_TAG, 'direction': d, 'K': K, 'n_runs': len(vals), 'f1_mean': mean, 'f1_std': std})

    # line plot: Macro-F1 vs K, one line per direction
    plt.figure(figsize=(8, 5))
    for d in directions:
        means = [float(np.mean(agg[(d, K)])) for K in E6_KS]
        stds = [float(np.std(agg[(d, K)], ddof=1)) if len(agg[(d, K)]) > 1 else 0.0 for K in E6_KS]
        plt.errorbar(E6_KS, means, yerr=stds, marker='o', capsize=4, linewidth=2, label=d)
    plt.xticks(E6_KS)
    plt.xlabel('K  (labeled shots per novel class)', fontsize=13)
    plt.ylabel('Macro-F1', fontsize=13)
    plt.title(E6_BASE_TAG + '  |  E6 K-shot sweep', fontsize=20, fontweight='bold', pad=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.show()

    summary_df = pd.DataFrame(rows)
    try:
        from IPython.display import display as _display
        _display(summary_df)
    except Exception:
        print(summary_df.to_string(index=False))


# ============ E11b: Base-class retention — BEFORE vs AFTER learning new attacks ============
# BEFORE = base-F1 right after benign pretrain + base meta-training (0 novel classes added).
# AFTER  = base-F1 after integrating ALL novel attacks (our reported retention).
# Also saves PER-CLASS before/after F1 -> shows WHICH base classes degrade (not uniform).
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score as _f1s

RETENTION_TAG = 'BaseRetention | Exp3'


def main_retention():
    print('\n' + '=' * 60)
    print('[' + RETENTION_TAG + '] base-class retention: BEFORE vs AFTER (both directions, '
          + str(len(SEEDS)) + ' seeds)')
    print('=' * 60)
    X_ton, y_ton = load_ton()
    X_cic, y_cic = load_cic(splits=('train', 'test'))
    X_ton_ben, X_ton_atk, y_ton_atk = split_benign_attack(X_ton, y_ton)
    X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
    X_ton_atk_tr, X_ton_atk_te, y_ton_atk_tr, y_ton_atk_te = safe_stratified_train_test_split(
        X_ton_atk, y_ton_atk, test_size=0.2, seed=42, tag='TON attack split')
    X_cic_atk_tr, X_cic_atk_te, y_cic_atk_tr, y_cic_atk_te = safe_stratified_train_test_split(
        X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')

    experiments = [
        ('CIC_to_TON', X_cic_ben, X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te,
         X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te),
        ('TON_to_CIC', X_ton_ben, X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te,
         X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te),
    ]

    rows, pcrows = [], []
    for seed in SEEDS:
        for exp in experiments:
            direction = exp[0]
            res = run_exp1_direction(*exp, seed=seed, replay_mode='proto_replay')
            meta = list(res.get('meta_classes') or [])
            nov = set(res.get('novel_classes') or [])
            # ---- AFTER: per-class F1 in full (base+novel) label space ----
            co = list(res['class_order'])
            yt = np.asarray(res['y_true']); pr = np.asarray(res['preds'])
            pf_after = _f1s(yt, pr, labels=list(range(len(co))), average=None, zero_division=0)
            present_after = set(np.unique(yt).tolist())
            base_idx = [i for i, c in enumerate(co) if c not in nov and i in present_after]
            base_after = float(np.mean([pf_after[i] for i in base_idx])) if base_idx else float('nan')
            base_before = float(res['base_f1_before'])
            rows.append({'exp_tag': RETENTION_TAG, 'experiment': direction, 'seed': seed,
                         'base_f1_before': round(base_before, 4), 'base_f1_after': round(base_after, 4),
                         'retention_pct': round(100.0 * base_after / base_before, 1) if base_before > 0 else float('nan'),
                         'drop': round(base_before - base_after, 4)})
            # ---- BEFORE: per-class F1 in base-only label space ----
            by = np.asarray(res['before_ytrue']); bp = np.asarray(res['before_preds'])
            bco = list(res['before_classes'])
            pf_before = _f1s(by, bp, labels=list(range(len(bco))), average=None, zero_division=0)
            present_before = set(np.unique(by).tolist())
            for c in meta:  # each base class: before vs after
                fb = float(pf_before[bco.index(c)]) if (c in bco and bco.index(c) in present_before) else float('nan')
                fa = float(pf_after[co.index(c)]) if (c in co and co.index(c) in present_after) else float('nan')
                pcrows.append({'exp_tag': RETENTION_TAG, 'experiment': direction, 'seed': seed, 'class': c,
                               'f1_before': round(fb, 4), 'f1_after': round(fa, 4), 'drop': round(fb - fa, 4)})
            print(f'  {direction}  S{seed}:  BEFORE {base_before:.4f}  ->  AFTER {base_after:.4f}  '
                  f'(retention {100.0 * base_after / base_before:.1f}%)')

    df = pd.DataFrame(rows)
    df.to_csv('per_seed_BaseRetention_Exp3.csv', index=False)
    pcdf = pd.DataFrame(pcrows)
    pcdf.to_csv('metrics_BaseRetention_perclass_Exp3.csv', index=False)

    print('\n===== OVERALL (mean over seeds) =====')
    for d in ['CIC_to_TON', 'TON_to_CIC']:
        g = df[df.experiment == d]
        print(f'  {d}:  BEFORE {g.base_f1_before.mean():.3f}  ->  AFTER {g.base_f1_after.mean():.3f}   '
              f'retention {g.retention_pct.mean():.1f}%   drop {g["drop"].mean():.3f}')

    print('\n===== WHICH CLASS DROPS MOST (mean over seeds, per direction) =====')
    for d in ['CIC_to_TON', 'TON_to_CIC']:
        g = pcdf[pcdf.experiment == d].groupby('class')[['f1_before', 'f1_after', 'drop']].mean()
        g = g.sort_values('drop', ascending=False)
        print(f'\n  --- {d} (base classes, biggest drop first) ---')
        for c, r in g.iterrows():
            print(f'    {c:20s} before {r.f1_before:.3f}  after {r.f1_after:.3f}  drop {r["drop"]:+.3f}')
    print('\n[SAVED] per_seed_BaseRetention_Exp3.csv  +  metrics_BaseRetention_perclass_Exp3.csv')


main_retention()

