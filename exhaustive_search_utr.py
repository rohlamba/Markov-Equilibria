"""
Full-grid exhaustive search with upper-tail regularity (UTR) diagnostics.

Runs the complete parameter grid (3072 configs × ~50 inits = ~150K searches)
and tallies:
  1. Total nontrivial fixed points
  2. Reversed-accountability hits
  3. How many satisfy upper-tail regularity (constant W_L on (π̄,1))
  4. Tail oscillation statistics for every nontrivial hit

This is a single consolidated run replacing the earlier 4 sweeps.
"""
import numpy as np
import json
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, '.')
from exhaustive_search_corrected import (
    Params, make_grid, iterate, count_components, check_upper_tail_regular,
    build_initializations, build_parameter_grid, diagnose
)


def count_switches(mask):
    if len(mask) < 2:
        return 0
    return int(np.sum(mask[1:] != mask[:-1]))


def tail_diagnostics(WL, pg):
    """Check UTR at multiple thresholds and count oscillations."""
    result = {}
    for thr in [0.99, 0.97, 0.95, 0.90]:
        tail_mask = pg > thr
        n_pts = int(np.sum(tail_mask))
        if n_pts == 0:
            result[thr] = {'n_pts': 0, 'constant': True, 'val': None, 'switches': 0}
            continue
        vals = WL[tail_mask]
        is_const = bool(np.all(vals == vals[0]))
        result[thr] = {
            'n_pts': n_pts,
            'constant': is_const,
            'val': int(vals[0]) if is_const else None,
            'switches': count_switches(vals),
            'n_active': int(np.sum(vals)),
        }
    return result


def run_config(ci, par, grid_size, random_a, random_b):
    """Run all initializations for one config, return summary + hits."""
    rng = np.random.default_rng(seed=2026 + ci)
    pg = make_grid(grid_size, par.pi0)
    inits = build_initializations(pg, par, rng,
                                  random_a=random_a, random_b=random_b)

    hits = []
    n_trivial = 0
    n_nontrivial = 0
    n_reversed = 0
    n_cost_monotone = 0
    n_utr = 0

    for spec in inits:
        WL_init = spec['WL']
        WH_init = spec['WH']
        search_class = spec['search_class']
        engine = 'cost_monotone' if search_class == 'A_cost_monotone' else 'general'

        WL_f, WH_f, res, hist = iterate(WL_init, WH_init, pg, par,
                                         search_class=engine, max_iter=50)
        nL = int(np.sum(WL_f))
        nH = int(np.sum(WH_f))

        if nL == 0 and nH == 0:
            n_trivial += 1
            continue

        n_nontrivial += 1

        # Classification
        if nL > 0 and nH == 0:
            classification = 'cost_monotone'
            n_cost_monotone += 1
        elif nL == 0 and nH > 0:
            classification = 'pure_reversed'
            n_reversed += 1
        else:
            classification = 'mixed'
            n_reversed += 1

        # Components
        compL = count_components(WL_f)
        compH = count_components(WH_f)

        # UTR check at multiple thresholds
        utr_95 = check_upper_tail_regular(WL_f, pg, threshold=0.95)
        utr_99 = check_upper_tail_regular(WL_f, pg, threshold=0.99)
        utr_90 = check_upper_tail_regular(WL_f, pg, threshold=0.90)

        # Detailed tail diagnostics
        tail = tail_diagnostics(WL_f, pg)

        # Is it UTR at any threshold?
        is_utr = utr_95  # Definition 1(iii) standard
        if is_utr:
            n_utr += 1

        # Fixed-point check
        status = hist[-1].get('status', 'unknown') if hist else 'unknown'
        is_fp = (status == 'converged')

        # G0
        g = pg * WL_f.astype(float) + (1 - pg) * WH_f.astype(float)
        i0 = np.argmin(np.abs(pg - par.pi0))
        G0 = float(g[i0] - par.c)

        # supL
        active_idx = np.where(WL_f)[0]
        supL = float(pg[active_idx[-1]]) if nL > 0 else None

        hit = {
            'config_idx': ci,
            'search_class': search_class,
            'init': spec['init'],
            'classification': classification,
            'nL': nL, 'nH': nH,
            'compL': compL, 'compH': compH,
            'is_fixed_point': is_fp,
            'G0': G0,
            'supL': supL,
            'utr_90': utr_90, 'utr_95': utr_95, 'utr_99': utr_99,
            'tail_0.99_switches': tail[0.99]['switches'],
            'tail_0.95_switches': tail[0.95]['switches'],
            'tail_0.90_switches': tail[0.90]['switches'],
            'tail_0.99_constant': tail[0.99]['constant'],
            'tail_0.95_constant': tail[0.95]['constant'],
            'tail_0.90_constant': tail[0.90]['constant'],
            'switches_total': count_switches(WL_f),
            **par.dict(),
        }
        hits.append(hit)

    return {
        'config_idx': ci,
        'n_searches': len(inits),
        'n_trivial': n_trivial,
        'n_nontrivial': n_nontrivial,
        'n_reversed': n_reversed,
        'n_cost_monotone': n_cost_monotone,
        'n_utr': n_utr,
    }, hits


def main():
    output_dir = 'utr_search_results'
    os.makedirs(output_dir, exist_ok=True)

    grid_size = 800
    random_a = 20  # random cost-monotone inits
    random_b = 20  # random general pair inits

    configs = build_parameter_grid()
    n_configs = len(configs)

    # Each config gets: 3 deterministic A + 20 random A + 4 deterministic B
    # + 20 random B + 9 targeted C = ~56 inits
    estimated_searches = n_configs * 56
    print(f"Parameter configs: {n_configs}")
    print(f"Estimated total searches: ~{estimated_searches:,}")
    print(f"Grid size: {grid_size}")
    print("=" * 80)

    all_summaries = []
    all_hits = []
    t0 = time.time()

    for ci, par in enumerate(configs):
        summary, hits = run_config(ci, par, grid_size, random_a, random_b)
        all_summaries.append(summary)
        all_hits.extend(hits)

        if (ci + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (ci + 1) / elapsed
            eta = (n_configs - ci - 1) / rate
            total_nontrivial = sum(s['n_nontrivial'] for s in all_summaries)
            total_reversed = sum(s['n_reversed'] for s in all_summaries)
            total_utr = sum(s['n_utr'] for s in all_summaries)
            print(f"  [{ci+1:4d}/{n_configs}] {elapsed:.0f}s elapsed, ETA {eta:.0f}s | "
                  f"hits={total_nontrivial} reversed={total_reversed} UTR={total_utr}")

        if (ci + 1) % 500 == 0:
            # Incremental save
            _save(output_dir, all_summaries, all_hits, ci + 1, n_configs)

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s")

    # Final save and report
    _save(output_dir, all_summaries, all_hits, n_configs, n_configs)
    _print_report(all_summaries, all_hits)


def _save(output_dir, summaries, hits, done, total):
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.bool_): return bool(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    def clean(d):
        if isinstance(d, dict): return {k: clean(v) for k, v in d.items()}
        if isinstance(d, list): return [clean(v) for v in d]
        return convert(d)

    with open(os.path.join(output_dir, 'hits.json'), 'w') as f:
        json.dump(clean(hits), f)
    with open(os.path.join(output_dir, 'summaries.json'), 'w') as f:
        json.dump(clean(summaries), f)
    print(f"    [saved {done}/{total}]")


def _print_report(summaries, hits):
    total_searches = sum(s['n_searches'] for s in summaries)
    total_nontrivial = sum(s['n_nontrivial'] for s in summaries)
    total_reversed = sum(s['n_reversed'] for s in summaries)
    total_cm = sum(s['n_cost_monotone'] for s in summaries)
    total_utr = sum(s['n_utr'] for s in summaries)
    n_configs = len(summaries)
    configs_with_hits = sum(1 for s in summaries if s['n_nontrivial'] > 0)

    print("\n" + "=" * 80)
    print("EXHAUSTIVE SEARCH WITH UTR DIAGNOSTICS — FINAL REPORT")
    print("=" * 80)
    print(f"Parameter configurations:    {n_configs:,}")
    print(f"Total searches:              {total_searches:,}")
    print(f"Configs with nontrivial FP:  {configs_with_hits:,}")
    print()
    print(f"--- Fixed Point Counts ---")
    print(f"Total nontrivial:            {total_nontrivial:,}")
    print(f"  Cost-monotone (W_H≡0):     {total_cm:,}")
    print(f"  Reversed or mixed (W_H>0): {total_reversed:,}")
    print()
    print(f"--- Upper-Tail Regularity ---")
    print(f"UTR satisfied (π̄=0.95):      {total_utr:,} / {total_nontrivial:,}")
    if total_nontrivial > 0:
        utr99 = sum(1 for h in hits if h.get('utr_99'))
        utr90 = sum(1 for h in hits if h.get('utr_90'))
        print(f"UTR satisfied (π̄=0.99):      {utr99:,} / {total_nontrivial:,}")
        print(f"UTR satisfied (π̄=0.90):      {utr90:,} / {total_nontrivial:,}")
    print()

    if hits:
        # Classification breakdown
        classes = Counter(h['classification'] for h in hits)
        print(f"--- Classification ---")
        for cl, n in classes.most_common():
            print(f"  {cl}: {n:,}")

        # Components
        compLs = [h['compL'] for h in hits]
        print(f"\n--- Fragmentation (compL) ---")
        print(f"  min={min(compLs)} max={max(compLs)} "
              f"mean={sum(compLs)/len(compLs):.1f}")

        # Tail switches
        sw99 = [h['tail_0.99_switches'] for h in hits]
        sw95 = [h['tail_0.95_switches'] for h in hits]
        sw90 = [h['tail_0.90_switches'] for h in hits]
        print(f"\n--- Tail Oscillations ---")
        print(f"  Switches in (0.99,1): min={min(sw99)} max={max(sw99)} mean={sum(sw99)/len(sw99):.1f}")
        print(f"  Switches in (0.95,1): min={min(sw95)} max={max(sw95)} mean={sum(sw95)/len(sw95):.1f}")
        print(f"  Switches in (0.90,1): min={min(sw90)} max={max(sw90)} mean={sum(sw90)/len(sw90):.1f}")

        # Constant tail
        c99 = sum(1 for h in hits if h['tail_0.99_constant'])
        c95 = sum(1 for h in hits if h['tail_0.95_constant'])
        c90 = sum(1 for h in hits if h['tail_0.90_constant'])
        print(f"\n--- Tail Constancy ---")
        print(f"  Constant on (0.99,1): {c99}/{len(hits)}")
        print(f"  Constant on (0.95,1): {c95}/{len(hits)}")
        print(f"  Constant on (0.90,1): {c90}/{len(hits)}")

        # G0
        g0s = [h['G0'] for h in hits]
        print(f"\n--- G0 (retention gain) ---")
        print(f"  G0>0: {sum(1 for g in g0s if g > 0)}/{len(hits)}")
        print(f"  G0=0: {sum(1 for g in g0s if g == 0)}/{len(hits)}")
        print(f"  G0<0: {sum(1 for g in g0s if g < 0)}/{len(hits)}")

    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
