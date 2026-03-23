"""
Tail-regularity diagnostic for nontrivial fixed points.

For each refinement-stable hit, re-solve the fixed point at multiple grid
resolutions and examine:
1. Whether W_L is constant on (π̄, 1) for any π̄ < 1
2. Switch counts in the top 1%, 5%, 10% of the grid
3. How the tail structure changes across grid resolutions
4. Whether fragmentation near π=1 persists or resolves at finer grids
"""
import numpy as np
from scipy.stats import binom
import json
import sys

# Import core solver from the search script
sys.path.insert(0, '.')
from exhaustive_search_corrected import (
    Params, make_grid, solve_cost_monotone, solve_general, iterate,
    count_components, check_upper_tail_regular
)


def count_switches(mask):
    """Count 0->1 and 1->0 transitions in a boolean mask."""
    if len(mask) < 2:
        return 0
    return int(np.sum(mask[1:] != mask[:-1]))


def tail_analysis(WL, pg, thresholds=[0.99, 0.95, 0.90, 0.80, 0.70]):
    """Detailed analysis of mask behavior near π=1."""
    results = {}
    for thr in thresholds:
        tail_mask = pg > thr
        n_tail = int(np.sum(tail_mask))
        if n_tail == 0:
            results[f'tail_{thr}'] = {'n_points': 0}
            continue
        vals = WL[tail_mask]
        n_active = int(np.sum(vals))
        n_switches = count_switches(vals)
        is_constant = bool(np.all(vals == vals[0]))
        constant_val = int(vals[0]) if is_constant else None
        # Find the longest constant run from the right (π=1 side)
        run_from_right = 0
        if len(vals) > 0:
            last_val = vals[-1]
            for i in range(len(vals) - 1, -1, -1):
                if vals[i] == last_val:
                    run_from_right += 1
                else:
                    break
        results[f'tail_{thr}'] = {
            'n_points': n_tail,
            'n_active': n_active,
            'frac_active': n_active / n_tail if n_tail > 0 else 0,
            'n_switches': n_switches,
            'is_constant': is_constant,
            'constant_val': constant_val,
            'right_run_length': run_from_right,
            'right_run_val': int(vals[-1]) if len(vals) > 0 else None,
            'right_run_frac': run_from_right / n_tail if n_tail > 0 else 0,
        }
    return results


def find_last_switch(WL, pg):
    """Find the highest π at which a switch occurs."""
    switches = np.where(WL[1:] != WL[:-1])[0]
    if len(switches) == 0:
        return None, None
    last_idx = switches[-1]
    return float(pg[last_idx]), float(pg[last_idx + 1])


def reconstruct_and_analyze(hit, grid_sizes=[800, 1600, 3200, 6400]):
    """Re-solve the fixed point at multiple resolutions and analyze tail."""
    par = Params(
        T=hit['T'], p=hit['p'], q=hit['q'], beta=hit['beta'],
        kL=hit['kL'], kH=hit['kH'], c=hit['c'], pi0=hit['pi0']
    )

    results_by_N = {}
    for N in grid_sizes:
        pg = make_grid(N, par.pi0)

        # Use cost_monotone search since all hits are cost-monotone
        # Start from a wide initialization
        WL_init = (pg >= 0.01) & (pg <= 0.99)
        WH_init = np.zeros(len(pg), dtype=bool)

        WL, WH, res, hist = iterate(WL_init, WH_init, pg, par,
                                      search_class='cost_monotone', max_iter=50)
        status = hist[-1].get('status', 'unknown') if hist else 'no_hist'

        nL = int(np.sum(WL))
        nH = int(np.sum(WH))
        comp = count_components(WL)
        n_switches_total = count_switches(WL)

        # Tail analysis
        tail = tail_analysis(WL, pg)

        # Find last switch point
        last_sw_lo, last_sw_hi = find_last_switch(WL, pg)

        # Check if mask is eventually 0 near π=1
        # (which is what the dead tail predicts)
        top_1pct = pg > 0.99
        top_5pct = pg > 0.95
        eventually_zero_1pct = bool(np.all(WL[top_1pct] == 0)) if np.any(top_1pct) else None
        eventually_zero_5pct = bool(np.all(WL[top_5pct] == 0)) if np.any(top_5pct) else None

        # Density of W_L in different regions
        regions = [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 1.0)]
        density = {}
        for lo, hi in regions:
            region_mask = (pg >= lo) & (pg < hi)
            n_region = int(np.sum(region_mask))
            n_active_region = int(np.sum(WL[region_mask])) if n_region > 0 else 0
            density[f'{lo}-{hi}'] = {
                'n_points': n_region,
                'n_active': n_active_region,
                'density': n_active_region / n_region if n_region > 0 else 0
            }

        results_by_N[N] = {
            'N': N,
            'grid_points': len(pg),
            'nL': nL,
            'nH': nH,
            'converged': status,
            'n_iters': len(hist),
            'components': comp,
            'n_switches_total': n_switches_total,
            'last_switch_lo': last_sw_lo,
            'last_switch_hi': last_sw_hi,
            'eventually_zero_1pct': eventually_zero_1pct,
            'eventually_zero_5pct': eventually_zero_5pct,
            'tail': tail,
            'density': density,
            'supL': float(pg[np.where(WL)[0][-1]]) if nL > 0 else None,
            'infL': float(pg[np.where(WL)[0][0]]) if nL > 0 else None,
        }

    return results_by_N


def main():
    # Load the 100K sweep hits
    with open('eq_search_results_100k/nontrivial_hits.json') as f:
        hits = json.load(f)

    # Filter to refinement-stable hits
    stable = [h for h in hits
              if h.get('refined_1600_nontrivial') and h.get('refined_3200_nontrivial')]
    print(f"Total nontrivial hits: {len(hits)}")
    print(f"Refinement-stable hits: {len(stable)}")

    # Get unique parameter configurations among stable hits
    configs = {}
    for h in stable:
        key = (h['T'], h['p'], h['q'], h['beta'], h['kL'], h['c'], h['pi0'])
        if key not in configs:
            configs[key] = h
    print(f"Unique parameter configs among stable: {len(configs)}")

    # Sample: take up to 50 unique configs (or all if fewer)
    sample_keys = sorted(configs.keys())[:50]
    print(f"Analyzing {len(sample_keys)} configurations at 4 grid resolutions...")
    print("=" * 80)

    all_results = []
    grid_sizes = [800, 1600, 3200, 6400]

    for i, key in enumerate(sample_keys):
        hit = configs[key]
        T, p, q, beta, kL, c, pi0 = key
        print(f"\n[{i+1}/{len(sample_keys)}] T={T}, p={p}, q={q}, β={beta}, "
              f"κL={kL}, c={c}, π₀={pi0}")

        results = reconstruct_and_analyze(hit, grid_sizes)

        for N in grid_sizes:
            r = results[N]
            print(f"  N={N:5d}: nL={r['nL']:4d}, comp={r['components']:4d}, "
                  f"switches={r['n_switches_total']:4d}, "
                  f"last_switch={r['last_switch_hi']:.4f}" if r['last_switch_hi'] else
                  f"  N={N:5d}: nL={r['nL']:4d} (trivial)", end="")
            if r['nL'] > 0:
                t99 = r['tail']['tail_0.99']
                t95 = r['tail']['tail_0.95']
                print(f", tail>0.99: {t99['n_switches']}sw/{t99['n_points']}pts "
                      f"({'const='+str(t99['constant_val']) if t99['is_constant'] else 'OSCILLATING'}), "
                      f"tail>0.95: {t95['n_switches']}sw/{t95['n_points']}pts "
                      f"({'const='+str(t95['constant_val']) if t95['is_constant'] else 'OSCILLATING'})")
            else:
                print(" -> collapsed to trivial")

        all_results.append({
            'params': dict(T=T, p=p, q=q, beta=beta, kL=kL, c=c, pi0=pi0),
            'results': {str(N): results[N] for N in grid_sizes}
        })

    # ---- AGGREGATE SUMMARY ----
    print("\n" + "=" * 80)
    print("AGGREGATE TAIL-REGULARITY SUMMARY")
    print("=" * 80)

    for N in grid_sizes:
        nontrivial_at_N = [r for ar in all_results
                           for r in [ar['results'][str(N)]]
                           if r['nL'] > 0]
        trivial_at_N = len(all_results) - len(nontrivial_at_N)

        if not nontrivial_at_N:
            print(f"\nN={N}: All {len(all_results)} collapsed to trivial")
            continue

        # Tail regularity checks
        const_99 = sum(1 for r in nontrivial_at_N if r['tail']['tail_0.99']['is_constant'])
        const_95 = sum(1 for r in nontrivial_at_N if r['tail']['tail_0.95']['is_constant'])
        const_90 = sum(1 for r in nontrivial_at_N if r['tail']['tail_0.9']['is_constant'])

        zero_99 = sum(1 for r in nontrivial_at_N
                      if r['tail']['tail_0.99']['is_constant']
                      and r['tail']['tail_0.99']['constant_val'] == 0)
        one_99 = sum(1 for r in nontrivial_at_N
                     if r['tail']['tail_0.99']['is_constant']
                     and r['tail']['tail_0.99']['constant_val'] == 1)

        switches_99 = [r['tail']['tail_0.99']['n_switches'] for r in nontrivial_at_N]
        switches_95 = [r['tail']['tail_0.95']['n_switches'] for r in nontrivial_at_N]

        comps = [r['components'] for r in nontrivial_at_N]
        last_switches = [r['last_switch_hi'] for r in nontrivial_at_N
                         if r['last_switch_hi'] is not None]

        print(f"\nN={N}: {len(nontrivial_at_N)} nontrivial, {trivial_at_N} trivial")
        print(f"  Constant on (0.99, 1): {const_99}/{len(nontrivial_at_N)} "
              f"(all-0: {zero_99}, all-1: {one_99})")
        print(f"  Constant on (0.95, 1): {const_95}/{len(nontrivial_at_N)}")
        print(f"  Constant on (0.90, 1): {const_90}/{len(nontrivial_at_N)}")
        print(f"  Switches in (0.99, 1): min={min(switches_99)}, max={max(switches_99)}, "
              f"mean={sum(switches_99)/len(switches_99):.1f}")
        print(f"  Switches in (0.95, 1): min={min(switches_95)}, max={max(switches_95)}, "
              f"mean={sum(switches_95)/len(switches_95):.1f}")
        print(f"  Components: min={min(comps)}, max={max(comps)}, "
              f"mean={sum(comps)/len(comps):.0f}")
        if last_switches:
            print(f"  Last switch point: min={min(last_switches):.6f}, "
                  f"max={max(last_switches):.6f}")

    # Save full results
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    def clean_dict(d):
        if isinstance(d, dict):
            return {k: clean_dict(v) for k, v in d.items()}
        if isinstance(d, list):
            return [clean_dict(v) for v in d]
        return convert(d)

    with open('tail_regularity_results.json', 'w') as f:
        json.dump(clean_dict(all_results), f, indent=2)
    print(f"\nDetailed results saved to tail_regularity_results.json")


if __name__ == '__main__':
    main()
