"""
Tail-regularity diagnostic v2.
Reconstructs the exact fixed points by replaying the search seeding,
then analyzes tail structure at multiple grid resolutions.
"""
import numpy as np
import json
import sys
sys.path.insert(0, '.')
from exhaustive_search_corrected import (
    Params, make_grid, iterate, count_components,
    build_initializations, build_parameter_grid
)


def count_switches(mask):
    if len(mask) < 2:
        return 0
    return int(np.sum(mask[1:] != mask[:-1]))


def tail_analysis(WL, pg):
    results = {}
    for thr in [0.99, 0.95, 0.90, 0.80]:
        tail_mask = pg > thr
        n_tail = int(np.sum(tail_mask))
        if n_tail == 0:
            results[thr] = {'n_points': 0, 'is_constant': None, 'n_switches': 0}
            continue
        vals = WL[tail_mask]
        n_active = int(np.sum(vals))
        n_sw = count_switches(vals)
        is_const = bool(np.all(vals == vals[0]))
        const_val = int(vals[0]) if is_const else None
        # Right-run: longest constant run from π=1 side
        rr = 0
        if len(vals) > 0:
            last = vals[-1]
            for i in range(len(vals)-1, -1, -1):
                if vals[i] == last:
                    rr += 1
                else:
                    break
        results[thr] = {
            'n_points': n_tail, 'n_active': n_active,
            'n_switches': n_sw, 'is_constant': is_const,
            'constant_val': const_val,
            'right_run': rr, 'right_run_val': int(vals[-1]) if len(vals) > 0 else None,
            'right_run_frac': rr / n_tail
        }
    return results


def reconstruct_hit(hit, all_params, grid_size=800, random_a=8, random_b=8):
    """Reconstruct the exact WL mask by replaying the search."""
    ci = hit['config_idx']
    par = all_params[ci]
    pg = make_grid(grid_size, par.pi0)
    rng = np.random.default_rng(2026 + ci)
    inits = build_initializations(pg, par, rng,
                                  random_a=random_a, random_b=random_b)

    # Find the matching init
    init_name = hit['init']
    search_class = hit['search_class']
    matches = [ini for ini in inits
               if ini['init'] == init_name and ini['search_class'] == search_class]

    if not matches:
        return None, None, None, "no_match"

    # If multiple matches (random inits share names), try all
    for ini in matches:
        WL_init = ini['WL']
        WH_init = ini['WH']
        sc = 'cost_monotone' if search_class == 'A_cost_monotone' else 'general'
        WL, WH, res, hist = iterate(WL_init, WH_init, pg, par,
                                     search_class=sc, max_iter=50)
        nL = int(np.sum(WL))
        if nL == hit['nL']:
            return WL, pg, par, "matched"
        # Close enough?
        if nL > 0 and abs(nL - hit['nL']) <= 5:
            return WL, pg, par, "close_match"

    # Return last attempt even if not exact match
    return WL, pg, par, f"approx_nL={nL}_vs_{hit['nL']}"


def refine_mask(WL_base, pg_base, par, target_N):
    """Take a coarse-grid mask and refine to target_N by iterating."""
    pg_fine = make_grid(target_N, par.pi0)
    # Interpolate: for each fine grid point, use nearest coarse grid point's value
    from exhaustive_search_corrected import nearest_grid_indices
    coarse_idx = nearest_grid_indices(pg_base, pg_fine)
    WL_init = WL_base[coarse_idx]
    WH_init = np.zeros(len(pg_fine), dtype=bool)

    WL, WH, res, hist = iterate(WL_init, WH_init, pg_fine, par,
                                 search_class='cost_monotone', max_iter=50)
    return WL, pg_fine, hist


def main():
    with open('eq_search_results_100k/nontrivial_hits.json') as f:
        hits = json.load(f)

    stable = [h for h in hits
              if h.get('refined_1600_nontrivial') and h.get('refined_3200_nontrivial')]
    print(f"Total hits: {len(hits)}, refinement-stable: {len(stable)}")

    all_params = build_parameter_grid()
    print(f"Parameter grid: {len(all_params)} configs")

    # Get unique configs
    seen = set()
    unique_stable = []
    for h in stable:
        key = h['config_idx']
        if key not in seen:
            seen.add(key)
            unique_stable.append(h)
    print(f"Unique configs among stable: {len(unique_stable)}")

    # Take a sample
    sample = unique_stable[:30]
    print(f"Sampling {len(sample)} configs for deep tail analysis")
    print("=" * 90)

    grid_sizes = [800, 1600, 3200, 6400]
    all_results = []

    for i, hit in enumerate(sample):
        ci = hit['config_idx']
        par = all_params[ci]
        print(f"\n[{i+1}/{len(sample)}] config={ci} T={par.T} p={par.p} q={par.q} "
              f"β={par.beta} κL={par.kL} c={par.c} π₀={par.pi0}")

        # Reconstruct the base mask
        WL_base, pg_base, _, status = reconstruct_hit(hit, all_params)
        if WL_base is None or int(np.sum(WL_base)) == 0:
            print(f"  Failed to reconstruct: {status}")
            continue
        nL_base = int(np.sum(WL_base))
        print(f"  Reconstructed: nL={nL_base}, status={status}")

        hit_result = {'config_idx': ci, 'params': par.dict()}
        grid_results = {}

        # Analyze at base resolution
        for N in grid_sizes:
            if N == 800:
                WL, pg = WL_base, pg_base
            else:
                WL, pg, hist_r = refine_mask(WL_base, pg_base, par, N)

            nL = int(np.sum(WL))
            if nL == 0:
                print(f"  N={N:5d}: collapsed to trivial")
                grid_results[N] = {'nL': 0, 'trivial': True}
                continue

            comp = count_components(WL)
            n_sw = count_switches(WL)
            tail = tail_analysis(WL, pg)

            # Find last switch
            switches = np.where(WL[1:] != WL[:-1])[0]
            last_sw = float(pg[switches[-1]+1]) if len(switches) > 0 else None

            # supL
            active_idx = np.where(WL)[0]
            supL = float(pg[active_idx[-1]])

            # Density in top regions
            density = {}
            for lo, hi in [(0.9, 0.95), (0.95, 0.99), (0.99, 1.0)]:
                rmask = (pg >= lo) & (pg < hi)
                nr = int(np.sum(rmask))
                na = int(np.sum(WL[rmask])) if nr > 0 else 0
                density[f'{lo}-{hi}'] = na / nr if nr > 0 else 0

            # Key diagnostic: is the mask eventually constant near π=1?
            # Check progressively smaller tails
            eventually_const = {}
            for thr in [0.99, 0.98, 0.97, 0.96, 0.95, 0.90, 0.80]:
                tmask = pg > thr
                if np.any(tmask):
                    tv = WL[tmask]
                    eventually_const[thr] = {
                        'constant': bool(np.all(tv == tv[0])),
                        'val': int(tv[0]) if np.all(tv == tv[0]) else None,
                        'n_switches': count_switches(tv),
                        'n_points': int(np.sum(tmask))
                    }

            grid_results[N] = {
                'nL': nL, 'trivial': False,
                'components': comp, 'switches': n_sw,
                'supL': supL, 'last_switch': last_sw,
                'tail': {str(k): v for k, v in tail.items()},
                'density_top': density,
                'eventually_const': {str(k): v for k, v in eventually_const.items()}
            }

            # Print summary
            t99 = tail[0.99]
            t95 = tail[0.95]
            print(f"  N={N:5d}: nL={nL:4d} comp={comp:4d} supL={supL:.6f} "
                  f"tail>0.99: {t99['n_switches']}sw/{t99['n_points']}pts "
                  f"{'CONST=' + str(t99['constant_val']) if t99['is_constant'] else 'OSCIL'} | "
                  f"tail>0.95: {t95['n_switches']}sw/{t95['n_points']}pts "
                  f"{'CONST=' + str(t95['constant_val']) if t95['is_constant'] else 'OSCIL'}")

        all_results.append({'config_idx': ci, 'grids': {str(k): v for k, v in grid_results.items()}})

    # ---- AGGREGATE ----
    print("\n" + "=" * 90)
    print("AGGREGATE TAIL-REGULARITY VERDICT")
    print("=" * 90)

    for N in grid_sizes:
        entries = [(ar, ar['grids'].get(str(N), {})) for ar in all_results]
        nontrivial = [(ar, g) for ar, g in entries if g.get('nL', 0) > 0]
        trivial = len(entries) - len(nontrivial)

        if not nontrivial:
            print(f"\nN={N}: ALL {len(entries)} collapsed to trivial")
            continue

        # UTR checks at various thresholds
        print(f"\nN={N}: {len(nontrivial)} nontrivial, {trivial} trivial")
        for thr in [0.99, 0.95, 0.90]:
            n_const = 0
            n_const_zero = 0
            n_const_one = 0
            sw_list = []
            for ar, g in nontrivial:
                ec = g.get('eventually_const', {}).get(str(thr), {})
                if ec.get('constant'):
                    n_const += 1
                    if ec.get('val') == 0:
                        n_const_zero += 1
                    else:
                        n_const_one += 1
                sw_list.append(ec.get('n_switches', -1))
            sw_valid = [s for s in sw_list if s >= 0]
            print(f"  Constant on ({thr}, 1): {n_const}/{len(nontrivial)} "
                  f"(all-0: {n_const_zero}, all-1: {n_const_one})")
            if sw_valid:
                print(f"    switches: min={min(sw_valid)} max={max(sw_valid)} "
                      f"mean={sum(sw_valid)/len(sw_valid):.1f}")

        # Components
        comps = [g['components'] for _, g in nontrivial]
        print(f"  Components: min={min(comps)} max={max(comps)} mean={sum(comps)/len(comps):.0f}")

        # supL
        sups = [g['supL'] for _, g in nontrivial]
        print(f"  supL: min={min(sups):.6f} max={max(sups):.6f}")

    # Save
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return obj

    def clean(d):
        if isinstance(d, dict): return {k: clean(v) for k, v in d.items()}
        if isinstance(d, list): return [clean(v) for v in d]
        return convert(d)

    with open('tail_regularity_results_v2.json', 'w') as f:
        json.dump(clean(all_results), f, indent=2)
    print(f"\nSaved to tail_regularity_results_v2.json")


if __name__ == '__main__':
    main()
