# =====================================================================================
#  Distribution Calibration (DC) for few-shot novel classes
#  Yang et al., ICLR 2021 - "Free Lunch for Few-Shot Learning: Distribution Calibration"
# -------------------------------------------------------------------------------------
#  With only K samples a novel class's feature distribution is badly estimated. DC borrows
#  the per-class statistics of the BASE classes (the mu/sigma we already store for Gaussian
#  replay - no raw source data, so this stays source-data-free) to calibrate the novel
#  class distribution, then samples extra features to train the head on.
#
#  Pipeline hook: we wrap calibrate_target_head, so the normal ANIL flow runs unchanged and
#  DC only adds a head-refinement step afterwards (encoder stays frozen).
#  Set DC_ENABLE = False to reproduce the plain few-shot baseline (= E6_Base).
# =====================================================================================
import collections

DC_KS = [10, 15, 20]          # shot budgets to sweep
DC_ENABLE = True              # False -> plain baseline (ablation)
DC_TOPK = 2                   # nearest base classes used to calibrate
DC_N_GEN = 64                 # generated features per support sample
DC_ALPHA = 0.21               # relative variance inflation (scale-aware)
DC_BASE_STAT_PER_CLASS = 500  # samples used ONCE to estimate base mu/sigma
DC_REPLAY_PER_CLASS = 64      # old-class Gaussian replay features during refinement
DC_EPOCHS = 30
DC_LR = 3e-4
DC_BATCH = 256

DC_K = 10
DC_SRC_X = None
DC_SRC_Y = None
DC_BASE_CLASSES = []
E6_SOURCE_CLASSES = set()

E6_BASE_TAG = EXP_TAG
_orig_run = run_exp1_direction
_orig_quota = target_sample_quota
_orig_calib = calibrate_target_head


def target_sample_quota(n, normal_quota, cls=None):
    """strict few-shot: novel (target-only) classes capped at DC_K; old classes keep memory"""
    if cls is not None and cls not in E6_SOURCE_CLASSES:
        return min(DC_K, n)
    return _orig_quota(n, normal_quota, cls)


def dc_generate(z_sup, base_mu, base_var, rng):
    """Calibrate each support feature with its nearest base classes, then sample."""
    out = []
    gvar = float(base_var.mean())
    for x in z_sup:
        d = np.linalg.norm(base_mu - x[None, :], axis=1)
        k = int(min(DC_TOPK, len(d)))
        idx = np.argsort(d)[:k]
        mu = (base_mu[idx].sum(0) + x) / (k + 1)
        var = base_var[idx].mean(0) + DC_ALPHA * gvar
        out.append(rng.normal(mu, np.sqrt(np.maximum(var, 1e-10)), size=(DC_N_GEN, len(mu))))
    return np.concatenate(out, 0).astype(np.float32)


def dc_refine_head(encoder, head, X_tgt, y_tgt, current_classes, target_classes, seed=42, tag=''):
    set_seed(seed)
    rng = np.random.RandomState(seed)
    encoder.eval()

    stats = build_feature_stats(encoder, DC_SRC_X, DC_SRC_Y, DC_BASE_CLASSES,
                                per_class=DC_BASE_STAT_PER_CLASS, seed=seed)
    base_names = [c for c in DC_BASE_CLASSES if c in stats]
    if not base_names:
        print('[DC' + tag + '] no base stats; skipped.')
        return head
    base_mu = np.stack([stats[c][0].numpy() for c in base_names])
    base_var = np.stack([(stats[c][1].numpy() ** 2) for c in base_names])

    base_set = set(DC_BASE_CLASSES)
    Zs, Ys = [], []
    n_gen_total = 0
    for c in target_classes:
        if c not in current_classes:
            continue
        idx = np.where(y_tgt == c)[0]
        if len(idx) == 0:
            continue
        take = min(DC_K, len(idx))
        ch = rng.choice(idx, take, replace=False)
        xt = to_tensor(normalize(X_tgt[ch])).to(device)
        with torch.no_grad():
            z = encoder(xt).cpu().numpy()
        ci = current_classes.index(c)
        Zs.append(z); Ys.append(np.full(len(z), ci, dtype=np.int64))
        if c not in base_set:                       # novel class -> augment
            gen = dc_generate(z, base_mu, base_var, rng)
            Zs.append(gen); Ys.append(np.full(len(gen), ci, dtype=np.int64))
            n_gen_total += len(gen)

    if not Zs:
        print('[DC' + tag + '] no target features; skipped.')
        return head

    Z = torch.tensor(np.concatenate(Zs, 0), dtype=torch.float32, device=device)
    Y = torch.tensor(np.concatenate(Ys, 0), dtype=torch.long, device=device)

    pack = sample_gaussian_replay_features(stats, current_classes, base_names,
                                           n_per_class=DC_REPLAY_PER_CLASS, seed=seed)
    if pack is not None:
        z_old, y_old = pack
        Z = torch.cat([Z, z_old.to(device)], 0)
        Y = torch.cat([Y, y_old.to(device)], 0)

    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=DC_LR, weight_decay=1e-4)
    focal = FocalLoss(alpha=0.75, gamma=1.5).to(device)
    n = len(Y)
    best_loss, best_state = float('inf'), None
    for ep in range(DC_EPOCHS):
        perm = torch.randperm(n, device=device)
        tot, nb = 0.0, 0
        for i in range(0, n, DC_BATCH):
            b = perm[i:i + DC_BATCH]
            loss = focal(head(Z[b]), Y[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            tot += loss.item(); nb += 1
        avg = tot / max(1, nb)
        if avg < best_loss:
            best_loss, best_state = avg, copy.deepcopy(head.state_dict())
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    print('[DC' + tag + '] refined head on ' + str(n) + ' features (' + str(n_gen_total) +
          ' generated)  best_loss=' + format(best_loss, '.4f'))
    return head


def calibrate_target_head(*args, **kwargs):
    head = _orig_calib(*args, **kwargs)
    if DC_ENABLE and len(args) >= 6:
        head = dc_refine_head(args[0], head, args[2], args[3], args[4], args[5],
                              seed=kwargs.get('seed', 42), tag=kwargs.get('tag', ''))
    return head


def run_dc_direction(direction, X_pre_ben, X_meta_tr, y_meta_tr, X_meta_te, y_meta_te,
                     X_tgt_tr, y_tgt_tr, X_tgt_te, y_tgt_te, seed):
    global DC_SRC_X, DC_SRC_Y, DC_BASE_CLASSES, E6_SOURCE_CLASSES
    DC_SRC_X, DC_SRC_Y = X_meta_tr, y_meta_tr
    DC_BASE_CLASSES = sorted(set(y_meta_tr))
    E6_SOURCE_CLASSES = set(DC_BASE_CLASSES)
    return _orig_run(direction=direction, X_pre_ben=X_pre_ben,
                     X_meta_atk_tr=X_meta_tr, y_meta_atk_tr=y_meta_tr,
                     X_meta_atk_te=X_meta_te, y_meta_atk_te=y_meta_te,
                     X_tgt_atk_tr=X_tgt_tr, y_tgt_atk_tr=y_tgt_tr,
                     X_tgt_atk_te=X_tgt_te, y_tgt_atk_te=y_tgt_te,
                     seed=seed, replay_mode='proto_replay')


def main():
    global DC_K, K_SHOT, EXP_TAG
    print('>>> This run SAVES result files at the end (CSV+PNG+TXT) - safe to leave running.')
    print('=' * 62)
    print('[' + E6_BASE_TAG + '] ANIL + Distribution Calibration   K in ' + str(DC_KS) +
          '   DC_ENABLE=' + str(DC_ENABLE))
    print('=' * 62)

    print('Loading datasets...')
    X_ton, y_ton = load_ton(); X_cic, y_cic = load_cic(splits=('train', 'test'))
    X_ton_ben, X_ton_atk, y_ton_atk = split_benign_attack(X_ton, y_ton)
    X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
    X_ton_atk_tr, X_ton_atk_te, y_ton_atk_tr, y_ton_atk_te = safe_stratified_train_test_split(
        X_ton_atk, y_ton_atk, test_size=0.2, seed=42, tag='TON attack split')
    X_cic_atk_tr, X_cic_atk_te, y_cic_atk_tr, y_cic_atk_te = safe_stratified_train_test_split(
        X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')
    X_ben_merged = np.vstack([X_ton_ben, X_cic_ben])

    experiments = [
        ('CIC_to_TON', X_ben_merged, X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te,
         X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te),
        ('TON_to_CIC', X_ben_merged, X_ton_atk_tr, y_ton_atk_tr, X_ton_atk_te, y_ton_atk_te,
         X_cic_atk_tr, y_cic_atk_tr, X_cic_atk_te, y_cic_atk_te)]

    results = {}
    for K in DC_KS:
        DC_K = K
        K_SHOT = K
        EXP_TAG = E6_BASE_TAG + ' DC K=' + str(K)
        print('#' * 62)
        print('###  K = ' + str(K) + '-shot   (DC_ENABLE=' + str(DC_ENABLE) + ')')
        print('#' * 62)
        for seed in SEEDS:
            for exp in experiments:
                d = exp[0]
                results[d + '|K' + str(K) + '|S' + str(seed)] = run_dc_direction(*exp, seed=seed)

    agg = collections.defaultdict(list)
    for key, m in results.items():
        d, rest = key.split('|K', 1); kp = rest.split('|S', 1)[0]
        agg[(d, int(kp))].append(float(m['macro_f1']))
    dirs = sorted({d for (d, k) in agg})

    print('=' * 66)
    print('[' + E6_BASE_TAG + ']  ANIL+DC RESULTS  Macro-F1 vs K  (' + str(len(SEEDS)) + ' seeds)')
    print('=' * 66)
    rows = []
    for d in dirs:
        print('----- ' + d + ' -----')
        for K in DC_KS:
            v = np.array(agg[(d, K)], dtype=float)
            mu = float(v.mean()); sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            flag = '  >90%' if mu > 0.90 else ''
            print('   K=' + str(K).rjust(2) + ' : Macro-F1 = ' + format(mu, '.4f') +
                  ' +/- ' + format(sd, '.4f') + '  (n=' + str(len(v)) + ')' + flag)
            rows.append({'direction': d, 'K': K, 'dc_enabled': DC_ENABLE,
                         'f1_mean': round(mu, 4), 'f1_std': round(sd, 4), 'n': len(v)})

    _tag = 'DC' if DC_ENABLE else 'noDC'
    _pref = 'DC_Base_exp3_' + _tag
    plt.figure(figsize=(8, 5))
    for d in dirs:
        ms = [float(np.mean(agg[(d, K)])) for K in DC_KS]
        ss = [float(np.std(agg[(d, K)], ddof=1)) if len(agg[(d, K)]) > 1 else 0.0 for K in DC_KS]
        plt.errorbar(DC_KS, ms, yerr=ss, marker='o', capsize=4, linewidth=2, label=d)
    plt.axhline(0.90, color='red', linestyle=':', linewidth=1.6)
    plt.text(DC_KS[0], 0.902, '90%', color='red', fontsize=10)
    plt.xticks(DC_KS)
    plt.xlabel('K  (labeled shots per novel class)', fontsize=13)
    plt.ylabel('Macro-F1', fontsize=13)
    plt.title(E6_BASE_TAG + '  |  ANIL + Distribution Calibration', fontsize=16, fontweight='bold', pad=12)
    plt.grid(True, alpha=0.3); plt.legend(fontsize=12); plt.tight_layout()
    plt.savefig(_pref + '_fewshot.png', dpi=160, bbox_inches='tight')
    plt.show()

    _df = pd.DataFrame(rows)
    _df.to_csv(_pref + '_results.csv', index=False)
    with open(_pref + '_summary.txt', 'w', encoding='utf-8') as _f:
        _f.write(_df.to_string(index=False))
    print('[SAVED FILES] ' + _pref + '_results.csv | ' + _pref + '_fewshot.png | ' + _pref + '_summary.txt')
    try:
        from IPython.display import display as _display; _display(_df)
    except Exception:
        print(_df.to_string(index=False))
