# ================= E8c: Meta-training (offline, one-time) wall-clock =================
# Answers "how long does the meta-learning itself take?" — the one-time OFFLINE cost,
# separate from the per-novel-class adaptation cost (E8b). Times the real pipeline:
# encoder pretrain + ANIL meta-training, on CIC->ToN, averaged over a few seeds.
import time
import numpy as np
import pandas as pd
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device =', device)

TIMING_SEEDS = SEEDS            # all 8 seeds (matches the paper's convention); >=5 is the required minimum, drop to SEEDS[:5] if short on time

print('Loading datasets...')
X_cic, y_cic = load_cic(splits=('train', 'test'))
X_cic_ben, X_cic_atk, y_cic_atk = split_benign_attack(X_cic, y_cic)
X_cic_atk_tr, _, y_cic_atk_tr, _ = safe_stratified_train_test_split(
    X_cic_atk, y_cic_atk, test_size=0.2, seed=42, tag='CIC attack split')
print(f'meta attack classes: {sorted(set(y_cic_atk_tr))}')

rows = []
for seed in TIMING_SEEDS:
    # --- phase 1: encoder pretrain (benign autoencoder) ---
    t0 = time.perf_counter()
    enc = pretrain_autoencoder(X_cic_ben, seed=seed, tag=f'_timing_S{seed}')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_pre = time.perf_counter() - t0

    # --- phase 2: ANIL meta-training (episodic) ---
    t1 = time.perf_counter()
    meta_head, _, n_way_used = meta_train_anil(
        enc, X_cic_atk_tr, y_cic_atk_tr,
        n_way=N_WAY, k_shot=K_SHOT, q_query=Q_QUERY,
        epochs=META_EPOCHS, meta_lr=META_LR, inner_lr=INNER_LR, inner_steps=INNER_STEPS,
        seed=seed, tag=f'_timing_S{seed}')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t_meta = time.perf_counter() - t1

    rows.append({'seed': seed, 'pretrain_s': round(t_pre, 1), 'metatrain_s': round(t_meta, 1),
                 'meta_epochs': META_EPOCHS, 'total_offline_s': round(t_pre + t_meta, 1)})
    print(f'  seed {seed}:  pretrain {t_pre:.1f}s   meta-train {t_meta:.1f}s   (total offline {t_pre + t_meta:.1f}s)')

df = pd.DataFrame(rows)
df.to_csv('E8c_metatrain_timing.csv', index=False)
print('\n' + df.to_string(index=False))
print(f'\nMEAN  pretrain = {df.pretrain_s.mean():.1f}s   meta-train = {df.metatrain_s.mean():.1f}s '
      f'(+/-{df.metatrain_s.std(ddof=1) if len(df) > 1 else 0:.1f})   total offline = {df.total_offline_s.mean():.1f}s')
print('[SAVED] E8c_metatrain_timing.csv')
print('NOTE: this is a ONE-TIME offline cost (done once before deployment), '
      'not paid per new attack. Per-attack adaptation is E8b (~17 ms/class).')
