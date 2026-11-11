# =====================================================================================
#  E11 : CEC baseline  (Continually Evolved Classifiers, Zhang et al. CVPR'21)
#  Same FROZEN meta-encoder as ANIL (fair comparison). CEC replaces our head-adaptation
#  + mu/sigma replay with a Graph-Attention module that EVOLVES class prototypes.
#  Pre-trained on base classes via pseudo-incremental episodes; at each session the
#  base+novel prototypes are jointly refined by the GAT and used as a cosine classifier.
# =====================================================================================
CEC_TAG = 'CEC | Exp3'
CEC_GAT_EPOCHS = 200
CEC_SCALE = 16.0


class CEC_GAT(nn.Module):
    """Single graph-attention layer over prototype nodes (residual + L2)."""

    def __init__(self, dim, hidden=None):
        super().__init__()
        hidden = hidden or dim
        self.q = nn.Linear(dim, hidden)
        self.k = nn.Linear(dim, hidden)
        self.v = nn.Linear(dim, hidden)
        self.o = nn.Linear(hidden, dim)
        self.att_scale = hidden ** -0.5

    def forward(self, protos):                       # protos: (N, dim)
        Q, K, V = self.q(protos), self.k(protos), self.v(protos)
        A = torch.softmax(Q @ K.t() * self.att_scale, dim=1)
        return F.normalize(protos + self.o(A @ V), dim=1)


def _cec_embed(encoder, X):
    """(N,480) -> (N, ENC_DIM) frozen-encoder embeddings."""
    encoder.eval()
    if len(X) == 0:
        return torch.zeros(0, ENC_DIM, device=device)
    xb = to_tensor(normalize(X)).to(device)
    out = []
    with torch.no_grad():
        for i in range(0, len(xb), 512):
            out.append(encoder(xb[i:i + 512]))
    return torch.cat(out)


def _cec_class_pool(encoder, X, y_str, classes, cap, seed):
    rng = np.random.RandomState(seed)
    pool = {}
    for c in classes:
        idx = np.where(y_str == c)[0]
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        pool[c] = _cec_embed(encoder, X[idx])
    return pool


def train_cec_gat(encoder, X_base, y_base, base_classes, seed, epochs=CEC_GAT_EPOCHS):
    """Pseudo-incremental training: each episode = few-shot prototypes of base classes,
    GAT refines them, classify held-out queries -> teaches the GAT to evolve prototypes."""
    set_seed(seed)
    pool = _cec_class_pool(encoder, X_base, y_base, base_classes, cap=MAX_PER_CLASS, seed=seed)
    usable = [c for c in base_classes if len(pool[c]) >= 2]
    gat = CEC_GAT(ENC_DIM).to(device)
    opt = torch.optim.Adam(gat.parameters(), lr=1e-3)
    for ep in range(epochs):
        protos, qx, qy = [], [], []
        for gi, c in enumerate(usable):
            feats = pool[c]
            n = len(feats)
            perm = torch.randperm(n)
            k = min(K_SHOT, n - 1)
            protos.append(F.normalize(feats[perm[:k]].mean(0), dim=0))
            qsel = perm[k:k + Q_QUERY]
            if len(qsel) == 0:
                qsel = perm[:1]
            qx.append(feats[qsel])
            qy += [gi] * len(qsel)
        P = torch.stack(protos)
        Pr = gat(P)
        Q = torch.cat(qx)
        Y = torch.tensor(qy, device=device)
        logits = F.normalize(Q, dim=1) @ Pr.t() * CEC_SCALE
        loss = F.cross_entropy(logits, Y)
        opt.zero_grad(); loss.backward(); opt.step()
    return gat


def run_cec_direction(direction, X_pre_ben, X_meta_tr, y_meta_tr, X_meta_te, y_meta_te,
                      X_tgt_tr, y_tgt_tr, X_tgt_te, y_tgt_te, seed=42):
    print('\n' + '=' * 50)
    print(f'  CEC baseline: {direction} (seed={seed})')
    print('=' * 50)
    # --- same frozen meta-encoder as ANIL (fair comparison) ---
    encoder = pretrain_autoencoder(X_pre_ben, seed=seed, tag=f'_{direction}_S{seed}_CEC')
    meta_classes = sorted(set(y_meta_tr))
    tgt_atk_classes = sorted(set(y_tgt_tr))
    meta_head, _, n_way_used = meta_train_anil(
        encoder, X_meta_tr, y_meta_tr, n_way=N_WAY, k_shot=K_SHOT, q_query=Q_QUERY,
        epochs=META_EPOCHS, meta_lr=META_LR, inner_lr=INNER_LR, inner_steps=INNER_STEPS,
        seed=seed, tag=f'_{direction}_S{seed}_CEC')

    # --- CEC: train the graph-attention evolver on base classes ---
    gat = train_cec_gat(encoder, X_meta_tr, y_meta_tr, meta_classes, seed)
    gat.eval()

    novel_list = [c for c in tgt_atk_classes if c not in meta_classes]
    current = list(meta_classes) + novel_list
    novel_eval_classes = set(novel_list)

    # --- prototypes: base = full class means, novel = K-shot support means ---
    base_pool = _cec_class_pool(encoder, X_meta_tr, y_meta_tr, meta_classes, cap=MAX_PER_CLASS, seed=seed)
    protos = [F.normalize(base_pool[c].mean(0), dim=0) for c in meta_classes]
    rng = np.random.RandomState(seed)
    for c in novel_list:
        idx = np.where(y_tgt_tr == c)[0]
        sel = idx if len(idx) <= K_SHOT else rng.choice(idx, K_SHOT, replace=False)
        emb = _cec_embed(encoder, X_tgt_tr[sel])
        protos.append(F.normalize(emb.mean(0), dim=0) if len(emb) else torch.zeros(ENC_DIM, device=device))
    P = torch.stack(protos).to(device)

    # --- evolve all prototypes jointly, write into a cosine head ---
    with torch.no_grad():
        Pr = gat(P)
    head = CosineHead(ENC_DIM, len(current)).to(device)
    with torch.no_grad():
        head.weight.copy_(Pr)

    X_eval = np.vstack([X_meta_te, X_tgt_te])
    y_eval = np.concatenate([y_meta_te, y_tgt_te])
    mask = np.isin(y_eval, current)
    res = evaluate_with_mask(
        encoder, head, X_eval[mask], y_eval[mask], current,
        novel_classes=novel_eval_classes, source_classes=set(),
        tag=f'{direction}-cec-S{seed}')
    res['novel_classes'] = list(novel_eval_classes)
    return res


def main_cec():
    print('\n' + '=' * 60)
    print('[' + CEC_TAG + '] CEC baseline (both directions, ' + str(len(SEEDS)) + ' seeds)')
    print('=' * 60)
    X_ton, y_ton = load_ton()
    X_cic, y_cic = load_cic(splits=('train', 'test'))
    X_ton_ben, X_ton_atk, y_ton_atk = split_benign_attack(X_ton, y_ton)
    X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
    X_ton_atk_tr, X_ton_atk_te, y_ton_atk_tr, y_ton_atk_te = safe_stratified_train_test_split(
        X_ton_atk, y_ton_atk, test_size=0.2, seed=42, tag='TON attack split')
    X_cic_atk_tr, X_cic_atk_te, y_cic_atk_tr, y_cic_atk_te = safe_stratified_train_test_split(
        X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')
    pre_cic, pre_ton = X_cic_ben, X_ton_ben

    experiments = [
        ('CIC_to_TON', pre_cic, X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te,
         X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te),
        ('TON_to_CIC', pre_ton, X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te,
         X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te),
    ]

    results = {}
    for seed in SEEDS:
        for exp in experiments:
            direction = exp[0]
            res = run_cec_direction(*exp, seed=seed)
            results[f'{direction}_cec_S{seed}'] = res

    # ---- SAVE per-seed + full metrics (P/R/TP/FP/FN/TN) + raw preds ----
    from sklearn.metrics import f1_score as _f1s, confusion_matrix as _cmf
    _ps_rows, _mrows, _npz = [], [], {}
    for _key, _m in results.items():
        _seed = _key.rsplit('_S', 1)[1]
        _exp = _key.rsplit('_S', 1)[0]
        _row = {'exp_tag': CEC_TAG, 'experiment': _exp, 'seed': _seed, 'macro_f1': float(_m['macro_f1'])}
        if 'y_true' in _m and 'preds' in _m and 'class_order' in _m:
            _co = list(_m['class_order']); _nov = set(_m.get('novel_classes') or [])
            _yt = np.asarray(_m['y_true']); _pr = np.asarray(_m['preds'])
            _pf = _f1s(_yt, _pr, labels=list(range(len(_co))), average=None, zero_division=0)
            _pres = set(np.unique(_yt).tolist())
            _bi = [i for i, c in enumerate(_co) if c not in _nov and i in _pres]
            _ni = [i for i, c in enumerate(_co) if c in _nov and i in _pres]
            _row['base_f1'] = float(np.mean([_pf[i] for i in _bi])) if _bi else float('nan')
            _row['novel_f1'] = float(np.mean([_pf[i] for i in _ni])) if _ni else float('nan')
            _cm = _cmf(_yt, _pr, labels=list(range(len(_co)))); _tot = int(_cm.sum())
            _npz[_key + '__ytrue'] = _yt; _npz[_key + '__preds'] = _pr
            _npz[_key + '__classes'] = np.array(_co, dtype=object)
            for _i, _c in enumerate(_co):
                _tp = int(_cm[_i, _i]); _fp = int(_cm[:, _i].sum() - _tp)
                _fn = int(_cm[_i, :].sum() - _tp); _tn = int(_tot - _tp - _fp - _fn)
                _p = _tp / (_tp + _fp) if (_tp + _fp) else 0.0
                _r = _tp / (_tp + _fn) if (_tp + _fn) else 0.0
                _f = 2 * _p * _r / (_p + _r) if (_p + _r) else 0.0
                _mrows.append({'exp_tag': CEC_TAG, 'experiment': _exp, 'seed': _seed, 'class': _c,
                               'group': ('novel' if _c in _nov else 'base'), 'support': int(_cm[_i, :].sum()),
                               'precision': round(_p, 4), 'recall': round(_r, 4), 'f1': round(_f, 4),
                               'TP': _tp, 'FP': _fp, 'FN': _fn, 'TN': _tn})
        _ps_rows.append(_row)
    _tagf = CEC_TAG.replace(' ', '').replace('|', '_')
    pd.DataFrame(_ps_rows).to_csv('per_seed_' + _tagf + '.csv', index=False)
    pd.DataFrame(_mrows).to_csv('metrics_' + _tagf + '.csv', index=False)
    np.savez_compressed('preds_' + _tagf + '.npz', **_npz)
    print('[SAVED] per_seed_' + _tagf + '.csv  metrics_' + _tagf + '.csv  preds_' + _tagf + '.npz')

    # quick summary
    import collections as _cl
    _agg = _cl.defaultdict(list)
    for _r in _ps_rows:
        _agg[_r['experiment']].append(_r['macro_f1'])
    for _e, _v in _agg.items():
        _a = np.array(_v, dtype=float)
        print('  ' + _e + '  Macro-F1 = ' + format(_a.mean(), '.4f') + ' +/- ' +
              format(_a.std(ddof=1) if len(_a) > 1 else 0.0, '.4f'))
