# ================= E8b: Adaptation time vs K  (per novel class) =================
# Answers "how long to learn a novel class, and how does it scale with K?"
# Controlled microbenchmark (synthetic support batch, fixed STEPS) so the ONLY
# thing that varies is K. Reports total adaptation time AND time / novel class.
import time
import numpy as np
import pandas as pd
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device =', device)

N_CLASSES, STEPS, REPS = 10, 30, 8      # 10 novel classes, 30 update steps, 8 repeats
K_LIST = [1, 5, 10, 15, 20]             # same K grid as the E6 sensitivity sweep


def _bench(update_encoder, K, n_classes=N_CLASSES):
    ts, ms = [], []
    for _ in range(REPS):
        enc = TabTransformerEncoder().to(device)
        head = CosineHead(ENC_DIM, n_classes).to(device)
        for p in enc.parameters():
            p.requires_grad_(update_encoder)
        params = ([p for p in enc.parameters()] if update_encoder else []) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        x = torch.randn(n_classes * K, 1, IMG_H, IMG_W, device=device)
        y = torch.arange(n_classes, device=device).repeat_interleave(K)
        if device.type == 'cuda':
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(STEPS):
            opt.zero_grad(); loss = F.cross_entropy(head(enc(x)), y); loss.backward(); opt.step()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
        ms.append(torch.cuda.max_memory_allocated() / 1e6 if device.type == 'cuda' else float('nan'))
    return float(np.mean(ts)), float(np.std(ts)), float(np.mean(ms))


def _rfs_bench(K, n_classes=N_CLASSES):
    from sklearn.linear_model import LogisticRegression
    enc = TabTransformerEncoder().to(device).eval()
    x = torch.randn(n_classes * K, 1, IMG_H, IMG_W, device=device)
    with torch.no_grad():
        z = enc(x).cpu().numpy()
    yv = torch.arange(n_classes).repeat_interleave(K).numpy()
    rt = []
    for _ in range(REPS):
        t0 = time.perf_counter(); LogisticRegression(max_iter=2000).fit(z, yv); rt.append(time.perf_counter() - t0)
    return float(np.mean(rt)), float(np.std(rt))


# CUDA warmup once (so the first timed K does not absorb one-time CUDA init)
if device.type == 'cuda':
    _we = TabTransformerEncoder().to(device); _wh = CosineHead(ENC_DIM, N_CLASSES).to(device)
    _wx = torch.randn(N_CLASSES, 1, IMG_H, IMG_W, device=device)
    _wy = torch.arange(N_CLASSES, device=device)
    for _ in range(3):
        F.cross_entropy(_wh(_we(_wx)), _wy).backward()
    torch.cuda.synchronize(); del _we, _wh, _wx, _wy

rows = []
for K in K_LIST:
    for name, upd in [('ANIL (head only)', False), ('MAML (encoder+head)', True)]:
        t, tsd, m = _bench(upd, K)
        rows.append({'method': name, 'K': K, 'n_novel': N_CLASSES, 'steps': STEPS,
                     'adapt_time_s': round(t, 4), 'adapt_time_std': round(tsd, 4),
                     'time_per_novel_class_s': round(t / N_CLASSES, 5), 'peak_mem_MB': round(m, 1)})
        print(f'K={K:2d}  {name:22s} total={t:.3f}s  per-class={t / N_CLASSES:.4f}s  mem={m:.0f}MB')
    rt, rsd = _rfs_bench(K)
    rows.append({'method': 'RFS (LogReg refit)', 'K': K, 'n_novel': N_CLASSES, 'steps': STEPS,
                 'adapt_time_s': round(rt, 4), 'adapt_time_std': round(rsd, 4),
                 'time_per_novel_class_s': round(rt / N_CLASSES, 5), 'peak_mem_MB': float('nan')})
    print(f'K={K:2d}  RFS (LogReg refit)     total={rt:.3f}s  per-class={rt / N_CLASSES:.4f}s')

df = pd.DataFrame(rows)
df.to_csv('E8b_timing_vs_K.csv', index=False)
print('\n' + df.to_string(index=False))
print('[SAVED] E8b_timing_vs_K.csv')
