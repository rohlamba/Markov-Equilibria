"""
Corrected exhaustive equilibrium search for "Accountability Without Saints".
Main corrections relative to the original prototype:
- true nearest-grid snapping for posterior indices
- safe handling of empty initial masks
- genuine Search A implementation with a_H ≡ 0
- initializations aligned with the written specification
- richer refinement diagnostics
- explicit search_class bookkeeping
"""
import numpy as np
from scipy.stats import binom
from collections import Counter, defaultdict
import json
import csv
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class Params:
    def __init__(self, T=10, p=0.7, q=0.3, beta=0.5,
                 kL=0.15, kH=0.8, c=0.1, pi0=0.4, w=1.0):
        self.T = T
        self.p, self.q = p, q
        self.beta = beta
        self.kL, self.kH = kL, kH
        self.c = c
        self.pi0 = pi0
        self.w = w
        self.tgtL = w * kL
        self.tgtH = w * kH
        K = np.arange(T + 1)
        self.f1 = binom.pmf(K, T, p)
        self.f0 = binom.pmf(K, T, q)
        # Safe lambda for diagnostics only
        with np.errstate(divide='ignore', invalid='ignore'):
            self.lam = np.divide(self.f1, self.f0,
                                 out=np.full_like(self.f1, np.inf),
                                 where=self.f0 > 0)
        self.df = self.f1 - self.f0
        self.Kvals = K

    def label(self):
        return (f"T={self.T}_p={self.p}_q={self.q}_beta={self.beta}"
                f"_kL={self.kL}_kH={self.kH}_c={self.c}_pi0={self.pi0}")

    def dict(self):
        return dict(T=self.T, p=self.p, q=self.q, beta=self.beta,
                    kL=self.kL, kH=self.kH, c=self.c, pi0=self.pi0)


def make_grid(N, pi0):
    pg = np.linspace(1e-6, 1 - 1e-6, N)
    pg = np.sort(np.unique(np.append(pg, pi0)))
    return pg


def nearest_grid_indices(pg, vals):
    idx_right = np.searchsorted(pg, vals, side='left')
    idx_right = np.clip(idx_right, 0, len(pg) - 1)
    idx_left = np.clip(idx_right - 1, 0, len(pg) - 1)
    choose_left = np.abs(vals - pg[idx_left]) <= np.abs(pg[idx_right] - vals)
    return np.where(choose_left, idx_left, idx_right)


def compute_phi_idx(WL, WH, pg, par):
    aL = WL.astype(np.float64)
    aH = WH.astype(np.float64)
    fL_dist = aL[:, None] * par.f1[None, :] + (1 - aL[:, None]) * par.f0[None, :]
    fH_dist = aH[:, None] * par.f1[None, :] + (1 - aH[:, None]) * par.f0[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        comp_lr = np.divide(fL_dist, fH_dist,
                            out=np.ones_like(fL_dist),
                            where=fH_dist > 0)
    odds = pg / (1 - pg)
    phi_odds = odds[:, None] * comp_lr
    phi_vals = phi_odds / (1 + phi_odds)
    phi_idx = nearest_grid_indices(pg, phi_vals)
    return phi_idx, fL_dist, fH_dist


def solve_general(WL, WH, pg, par, max_vi=5000, tol=1e-10):
    N = len(pg)
    aL = WL.astype(np.float64)
    aH = WH.astype(np.float64)
    g = pg * aL + (1.0 - pg) * aH
    i0 = np.argmin(np.abs(pg - par.pi0))
    G0 = float(g[i0] - par.c)
    phi_idx, fL_dist, fH_dist = compute_phi_idx(WL, WH, pg, par)
    ret = g[phi_idx] >= G0
    VL = np.full(N, par.w)
    VH = np.full(N, par.w)
    flowL = par.w * (1 - par.kL * aL)
    flowH = par.w * (1 - par.kH * aH)
    vi_iters = 0
    for vi_iters in range(1, max_vi + 1):
        VLp = VL[phi_idx]
        VHp = VH[phi_idx]
        contL = np.sum(fL_dist * ret * VLp, axis=1)
        contH = np.sum(fH_dist * ret * VHp, axis=1)
        VLn = flowL + par.beta * contL
        VHn = flowH + par.beta * contH
        diff = max(np.max(np.abs(VLn - VL)), np.max(np.abs(VHn - VH)))
        VL, VH = VLn, VHn
        if diff < tol:
            break
    VLp = VL[phi_idx]
    VHp = VH[phi_idx]
    MBL = par.beta * np.sum(par.df[None, :] * ret * VLp, axis=1)
    MBH = par.beta * np.sum(par.df[None, :] * ret * VHp, axis=1)
    TWL = MBL >= par.tgtL
    TWH_raw = MBH >= par.tgtH
    overlap = TWL & TWH_raw
    TWH = TWH_raw & ~overlap
    return dict(
        VL=VL, VH=VH, MBL=MBL, MBH=MBH, G0=G0, g=g, ret=ret,
        TWL=TWL, TWH=TWH, TWH_raw=TWH_raw,
        overlap=int(np.sum(overlap)), phi_idx=phi_idx,
        fL_dist=fL_dist, fH_dist=fH_dist, vi_iters=vi_iters,
        mode='general'
    )


def solve_cost_monotone(WL, pg, par, max_vi=5000, tol=1e-10):
    N = len(pg)
    WH = np.zeros(N, dtype=bool)
    aL = WL.astype(np.float64)
    aH = np.zeros(N, dtype=np.float64)
    g = pg * aL
    i0 = np.argmin(np.abs(pg - par.pi0))
    G0 = float(g[i0] - par.c)
    phi_idx, fL_dist, fH_dist = compute_phi_idx(WL, WH, pg, par)
    ret = g[phi_idx] >= G0
    VL = np.full(N, par.w)
    VH = np.full(N, par.w)
    flowL = par.w * (1 - par.kL * aL)
    flowH = np.full(N, par.w)
    vi_iters = 0
    for vi_iters in range(1, max_vi + 1):
        VLp = VL[phi_idx]
        VHp = VH[phi_idx]
        contL = np.sum(fL_dist * ret * VLp, axis=1)
        contH = np.sum(fH_dist * ret * VHp, axis=1)
        VLn = flowL + par.beta * contL
        VHn = flowH + par.beta * contH
        diff = max(np.max(np.abs(VLn - VL)), np.max(np.abs(VHn - VH)))
        VL, VH = VLn, VHn
        if diff < tol:
            break
    VLp = VL[phi_idx]
    VHp = VH[phi_idx]
    MBL = par.beta * np.sum(par.df[None, :] * ret * VLp, axis=1)
    MBH = par.beta * np.sum(par.df[None, :] * ret * VHp, axis=1)
    TWL = MBL >= par.tgtL
    TWH = np.zeros(N, dtype=bool)
    return dict(
        VL=VL, VH=VH, MBL=MBL, MBH=MBH, G0=G0, g=g, ret=ret,
        TWL=TWL, TWH=TWH, TWH_raw=np.zeros(N, dtype=bool),
        overlap=0, phi_idx=phi_idx,
        fL_dist=fL_dist, fH_dist=fH_dist, vi_iters=vi_iters,
        mode='cost_monotone'
    )


def iterate(WL, WH, pg, par, search_class='general', max_iter=50):
    WL = WL.copy()
    WH = WH.copy()
    hist = []
    res = None
    for it in range(max_iter):
        nL, nH = int(np.sum(WL)), int(np.sum(WH))
        if search_class == 'cost_monotone':
            res = solve_cost_monotone(WL, pg, par)
            TWL, TWH = res['TWL'], np.zeros_like(WL, dtype=bool)
        else:
            if nL == 0 and nH == 0:
                res = solve_general(WL, WH, pg, par)
                hist.append(dict(iter=it, nL=0, nH=0, nTL=0, nTH=0,
                                 G0=float(res['G0']), overlap=res['overlap'],
                                 status='converged'))
                return WL, WH, res, hist
            res = solve_general(WL, WH, pg, par)
            TWL, TWH = res['TWL'], res['TWH']
        nTL, nTH = int(np.sum(TWL)), int(np.sum(TWH))
        hist.append(dict(iter=it, nL=nL, nH=nH, nTL=nTL, nTH=nTH,
                         G0=float(res['G0']), overlap=res['overlap'],
                         vi_iters=int(res['vi_iters'])))
        if np.array_equal(WL, TWL) and np.array_equal(WH, TWH):
            hist[-1]['status'] = 'converged'
            return WL, WH, res, hist
        WL, WH = TWL.copy(), TWH.copy()
    hist[-1]['status'] = 'max_iter'
    return WL, WH, res, hist


def count_components(mask):
    if not np.any(mask):
        return 0
    d = np.diff(mask.astype(int))
    return int(np.sum(d == 1)) + (1 if mask[0] else 0)


def is_interval(mask):
    return count_components(mask) == 1


def check_upper_tail_regular(mask, pg, threshold=0.95):
    tail = pg > threshold
    if not np.any(tail):
        return True
    vals = mask[tail]
    return bool(np.all(vals == vals[0]))


def mask_bounds(mask, pg):
    if not np.any(mask):
        return None, None
    idx = np.where(mask)[0]
    return float(pg[idx[0]]), float(pg[idx[-1]])


def diagnose(WL, WH, pg, par, res=None):
    nL, nH = int(np.sum(WL)), int(np.sum(WH))
    if res is None:
        res = solve_general(WL, WH, pg, par)
    if nL == 0 and nH == 0:
        cl = 'trivial'
    elif nL > 0 and nH == 0:
        cl = 'cost_monotone'
    elif nL == 0 and nH > 0:
        cl = 'pure_reversed'
    else:
        idxL = np.where(WL)[0]
        idxH = np.where(WH)[0]
        if idxH[0] > idxL[-1]:
            cl = 'reversed_band'
        else:
            cl = 'mixed'
    G0 = float(res['G0'])
    acc_active = (nL > 0) and (G0 > 0)
    compL = count_components(WL)
    compH = count_components(WH)
    utrL = check_upper_tail_regular(WL, pg)
    utrH = check_upper_tail_regular(WH, pg)
    intervalL = is_interval(WL) if nL > 0 else True
    intervalH = is_interval(WH) if nH > 0 else True
    infL, supL = mask_bounds(WL, pg)
    infH, supH = mask_bounds(WH, pg)
    MB_at_supL = None if supL is None else float(res['MBL'][np.where(WL)[0][-1]])
    MB_at_supH = None if supH is None else float(res['MBH'][np.where(WH)[0][-1]])
    erosion_frac = None
    if nL > 5:
        idx_supL = np.where(WL)[0][-1]
        retained = res['ret'][idx_supL, :]
        if np.any(retained):
            erosion_frac = float(np.mean(par.lam[retained] <= 1.0))
    return dict(
        classification=cl, nL=nL, nH=nH,
        G0=G0, acc_active=acc_active,
        compL=compL, compH=compH,
        utrL=utrL, utrH=utrH,
        intervalL=intervalL, intervalH=intervalH,
        infL=infL, supL=supL, infH=infH, supH=supH,
        MB_at_supL=MB_at_supL, MB_at_supH=MB_at_supH,
        erosion_frac=erosion_frac,
        is_fixed_point=(np.array_equal(WL, res['TWL']) and np.array_equal(WH, res['TWH'])),
        overlap_raw=res['overlap']
    )


def refine_check(WL, WH, pg, par, N_fine, search_class='general', max_iter=50):
    pg_fine = make_grid(N_fine, par.pi0)
    WL_fine = np.interp(pg_fine, pg, WL.astype(float)) > 0.5
    WH_fine = np.interp(pg_fine, pg, WH.astype(float)) > 0.5
    if search_class == 'cost_monotone':
        WH_fine[:] = False
    else:
        overlap = WL_fine & WH_fine
        WH_fine = WH_fine & ~overlap
    WL_out, WH_out, res_f, hist_f = iterate(
        WL_fine, WH_fine, pg_fine, par, search_class=search_class, max_iter=max_iter
    )
    diag_f = diagnose(WL_out, WH_out, pg_fine, par, res_f)
    coarse_supL = mask_bounds(WL, pg)[1]
    fine_supL = diag_f['supL']
    if coarse_supL is None or fine_supL is None:
        supL_close = coarse_supL == fine_supL
        supL_diff = None if coarse_supL is None and fine_supL is None else np.inf
    else:
        supL_diff = abs(coarse_supL - fine_supL)
        supL_close = supL_diff <= 0.05
    comp_similar = (diag_f['compL'] <= max(2 * max(1, count_components(WL)), 1) and
                    diag_f['compH'] <= max(2 * max(1, count_components(WH)), 1))
    return dict(
        N_fine=N_fine,
        nontrivial=((diag_f['nL'] > 0) or (diag_f['nH'] > 0)),
        classification=diag_f['classification'],
        compL=diag_f['compL'], compH=diag_f['compH'],
        nL=diag_f['nL'], nH=diag_f['nH'],
        supL=diag_f['supL'],
        supL_diff=supL_diff,
        supL_close=supL_close,
        comp_similar=comp_similar,
        intervalL=diag_f['intervalL'], intervalH=diag_f['intervalH'],
        utrL=diag_f['utrL'], utrH=diag_f['utrH'],
        n_iters=len(hist_f),
        status=hist_f[-1].get('status', 'unknown') if hist_f else 'unknown'
    )


# -------- Initializations --------
def init_cost_monotone_wide(pg, par):
    return (pg >= 0.01) & (pg < 0.99), np.zeros(len(pg), dtype=bool), 'cm_wide'

def init_cost_monotone_medium(pg, par):
    return (pg >= par.pi0 * 0.5) & (pg < 0.8), np.zeros(len(pg), dtype=bool), 'cm_medium'

def init_cost_monotone_narrow(pg, par):
    return (pg >= par.pi0) & (pg < 0.6), np.zeros(len(pg), dtype=bool), 'cm_narrow'

def init_random_mask(pg, par, rng, p_in=0.4):
    WL = rng.random(len(pg)) < p_in
    return WL, np.zeros(len(pg), dtype=bool), 'cm_random'

def init_reversed(pg, par):
    WL = (pg >= par.pi0) & (pg < 0.5)
    WH = (pg >= 0.5) & (pg < 0.9)
    return WL, WH, 'reversed'

def init_reversed_narrow(pg, par):
    WL = (pg >= par.pi0) & (pg < 0.4)
    WH = (pg >= 0.6) & (pg < 0.8)
    return WL, WH, 'reversed_narrow'

def init_H_only(pg, par):
    return np.zeros(len(pg), dtype=bool), (pg >= 0.3) & (pg < 0.7), 'H_only'

def init_random_pair(pg, par, rng):
    r = rng.random(len(pg))
    WL = r < 0.3
    WH = (r >= 0.3) & (r < 0.5)
    return WL, WH, 'random_pair'

def init_targeted_reversed(pg, par, pi_mid, pi_high):
    WL = (pg >= par.pi0) & (pg < pi_mid)
    WH = (pg >= pi_mid) & (pg < pi_high)
    return WL, WH, f'targeted_{pi_mid:.2f}_{pi_high:.2f}'


def build_initializations(pg, par, rng, random_a=20, random_b=20, targeted_pairs=None):
    if targeted_pairs is None:
        targeted_pairs = [(pm, ph)
                          for pm in [0.4, 0.5, 0.6]
                          for ph in [0.7, 0.8, 0.9]
                          if pm < ph]
    inits = []

    # Search A
    A = [init_cost_monotone_wide(pg, par),
         init_cost_monotone_medium(pg, par),
         init_cost_monotone_narrow(pg, par)]
    for _ in range(random_a):
        A.append(init_random_mask(pg, par, rng))
    for WL, WH, name in A:
        inits.append(dict(search_class='A_cost_monotone', WL=WL, WH=WH, init=name))

    # Search B
    B = [init_cost_monotone_wide(pg, par),
         init_reversed(pg, par),
         init_reversed_narrow(pg, par),
         init_H_only(pg, par)]
    for _ in range(random_b):
        B.append(init_random_pair(pg, par, rng))
    for WL, WH, name in B:
        overlap = WL & WH
        WH = WH & ~overlap
        inits.append(dict(search_class='B_general', WL=WL, WH=WH, init=name))

    # Search C
    for pm, ph in targeted_pairs:
        WL, WH, name = init_targeted_reversed(pg, par, pm, ph)
        inits.append(dict(search_class='C_targeted_reversed', WL=WL, WH=WH, init=name))

    return inits


def plot_mb_profile(pg, par, res, WL, WH, diag, outpath):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(pg, res['MBL'], lw=1.5, label='$MB_L$')
    ax1.axhline(par.tgtL, ls='--', lw=1, label=f'$w\\kappa_L={par.tgtL:.3f}$')
    ax1.axhline(0, ls='-', lw=0.5)
    ax1.fill_between(pg, np.min(res['MBL']), np.max(res['MBL']),
                      where=WL, alpha=0.15, label='$W_L$')
    ax1.set_ylabel('$MB_L(\\pi)$')
    ax1.legend(fontsize=9)
    ax1.set_title(f'{par.label()} | {diag["classification"]} | '
                  f'G0={diag["G0"]:.3f} | compL={diag["compL"]}')
    ax2.plot(pg, res['MBH'], lw=1.5, label='$MB_H$')
    ax2.axhline(par.tgtH, ls='--', lw=1, label=f'$w\\kappa_H={par.tgtH:.3f}$')
    ax2.axhline(0, ls='-', lw=0.5)
    ax2.fill_between(pg, np.min(res['MBH']), np.max(res['MBH']),
                      where=WH, alpha=0.15, label='$W_H$')
    ax2.set_xlabel('$\\pi$')
    ax2.set_ylabel('$MB_H(\\pi)$')
    ax2.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()


def build_parameter_grid():
    configs = []
    for T in [10, 20]:
        for p in [0.55, 0.6, 0.65, 0.7]:
            for q in [0.3, 0.35, 0.4, 0.45]:
                if q >= p:
                    continue
                for beta in [0.3, 0.5, 0.7, 0.9]:
                    for kL in [0.03, 0.05, 0.1, 0.15]:
                        for c in [0.05, 0.1]:
                            for pi0 in [0.3, 0.4, 0.5]:
                                configs.append(Params(
                                    T=T, p=p, q=q, beta=beta,
                                    kL=kL, kH=0.8, c=c, pi0=pi0
                                ))
    return configs


def clean(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_single_config(args):
    """Run all initializations for a single config. Used by multiprocessing."""
    ci, par, grid_size, random_a, random_b, targeted_pairs, output_dir, max_plots_remaining = args
    rng = np.random.default_rng(seed=2026 + ci)
    pg = make_grid(grid_size, par.pi0)
    inits = build_initializations(pg, par, rng, random_a=random_a, random_b=random_b,
                                  targeted_pairs=targeted_pairs)

    config_results = []
    config_hits = []
    plot_count = 0

    for spec in inits:
        WL_init = spec['WL']
        WH_init = spec['WH']
        search_class = spec['search_class']
        engine = 'cost_monotone' if search_class == 'A_cost_monotone' else 'general'

        WL_f, WH_f, res, hist = iterate(WL_init, WH_init, pg, par, search_class=engine)
        nL_f, nH_f = int(np.sum(WL_f)), int(np.sum(WH_f))
        nontrivial = (nL_f > 0) or (nH_f > 0)

        entry = dict(
            config_idx=ci,
            search_class=search_class,
            init=spec['init'],
            nL=nL_f, nH=nH_f,
            nontrivial=nontrivial,
            n_iters=len(hist),
            final_status=hist[-1].get('status', 'unknown') if hist else 'unknown',
            **par.dict(),
        )

        if nontrivial:
            diag = diagnose(WL_f, WH_f, pg, par, res)
            entry.update(diag)
            for N_fine in [2 * grid_size, 4 * grid_size]:
                ref = refine_check(WL_f, WH_f, pg, par, N_fine, search_class=engine)
                prefix = f'refined_{N_fine}'
                for k, v in ref.items():
                    if k != 'N_fine':
                        entry[f'{prefix}_{k}'] = v
            config_hits.append(entry)
            if plot_count < max_plots_remaining and output_dir:
                try:
                    plot_mb_profile(pg, par, res, WL_f, WH_f, diag,
                                    os.path.join(output_dir, 'plots',
                                                 f'hit_cfg{ci:04d}_{plot_count:02d}.png'))
                    plot_count += 1
                except Exception:
                    pass

        config_results.append(entry)

    return config_results, config_hits


def run_sweep(output_dir, grid_size=800, configs=None, random_a=20, random_b=20,
              targeted_pairs=None, max_plots=20, subsample_stride=1, n_workers=1):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)

    if configs is None:
        configs = build_parameter_grid()

    if subsample_stride > 1:
        # Shuffle deterministically before striding to avoid aliasing with
        # the innermost loop dimension (pi0 has 3 values, so stride=3 would
        # sample only one pi0 value).
        rng_shuffle = np.random.default_rng(seed=42)
        idx = rng_shuffle.permutation(len(configs))
        configs = [configs[i] for i in idx[::subsample_stride]]

    print(f"Total parameter configurations: {len(configs)}")
    print(f"Random inits: A={random_a}, B={random_b}")
    print(f"Grid size: {grid_size}, Workers: {n_workers}")

    # Prepare arguments for each config
    work_args = []
    for ci, par in enumerate(configs):
        plots_remaining = max(0, max_plots - ci)  # rough limit
        work_args.append((ci, par, grid_size, random_a, random_b,
                          targeted_pairs, output_dir, plots_remaining))

    all_results = []
    nontrivial_hits = []

    if n_workers > 1:
        from multiprocessing import Pool
        chunksize = max(1, len(work_args) // (n_workers * 4))
        print(f"Running with multiprocessing pool (chunksize={chunksize})...")
        with Pool(n_workers) as pool:
            for i, (config_res, config_hits) in enumerate(
                    pool.imap_unordered(run_single_config, work_args, chunksize=chunksize)):
                all_results.extend(config_res)
                nontrivial_hits.extend(config_hits)
                if (i + 1) % 50 == 0:
                    print(f"  Completed {i+1}/{len(configs)} configs, "
                          f"{len(nontrivial_hits)} nontrivial hits so far...")
                    # Incremental save
                    _save_results(output_dir, all_results, nontrivial_hits, configs)
    else:
        for i, args in enumerate(work_args):
            config_res, config_hits = run_single_config(args)
            all_results.extend(config_res)
            nontrivial_hits.extend(config_hits)
            if (i + 1) % 20 == 0:
                print(f"  Config {i+1}/{len(configs)}... "
                      f"{len(nontrivial_hits)} nontrivial hits so far")
                _save_results(output_dir, all_results, nontrivial_hits, configs)

    # Final save
    summary = _save_results(output_dir, all_results, nontrivial_hits, configs)
    print(f"\nDone. Summary: {json.dumps(summary, indent=2)}")
    return summary, nontrivial_hits, all_results


def _save_results(output_dir, all_results, nontrivial_hits, configs):
    """Save current results to disk (called incrementally)."""
    summary = {
        'total_configs': len(configs),
        'total_searches': len(all_results),
        'nontrivial_hits': sum(1 for r in all_results if r.get('nontrivial')),
    }
    by_class = defaultdict(int)
    for r in nontrivial_hits:
        by_class[r.get('classification', 'unknown')] += 1
    for k, v in by_class.items():
        summary[f'class_{k}'] = v

    # Search class breakdown
    by_search = defaultdict(lambda: {'total': 0, 'nontrivial': 0})
    for r in all_results:
        sc = r.get('search_class', 'unknown')
        by_search[sc]['total'] += 1
        if r.get('nontrivial'):
            by_search[sc]['nontrivial'] += 1
    summary['by_search_class'] = dict(by_search)

    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump({k: clean(v) for k, v in summary.items()}, f, indent=2)

    hits_clean = [{k: clean(v) for k, v in h.items()} for h in nontrivial_hits]
    with open(os.path.join(output_dir, 'nontrivial_hits.json'), 'w') as f:
        json.dump(hits_clean, f, indent=2)

    if hits_clean:
        fieldnames = sorted({k for row in hits_clean for k in row.keys()})
        with open(os.path.join(output_dir, 'nontrivial_table.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(hits_clean)

    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Corrected exhaustive equilibrium search')
    parser.add_argument('--output_dir', type=str, default='./eq_search_results_corrected')
    parser.add_argument('--grid_size', type=int, default=800)
    parser.add_argument('--random_a', type=int, default=20)
    parser.add_argument('--random_b', type=int, default=20)
    parser.add_argument('--subsample_stride', type=int, default=1,
                        help='Take every Nth config from the parameter grid (1=all)')
    parser.add_argument('--n_workers', type=int, default=1,
                        help='Number of parallel workers')
    args = parser.parse_args()

    run_sweep(args.output_dir, args.grid_size,
              random_a=args.random_a, random_b=args.random_b,
              subsample_stride=args.subsample_stride,
              n_workers=args.n_workers)
