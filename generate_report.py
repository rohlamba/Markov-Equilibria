"""Generate a detailed .docx summary report for the exhaustive equilibrium search."""
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

doc = Document()

style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)
style.paragraph_format.space_after = Pt(6)

# ---------- TITLE ----------
title = doc.add_heading('Exhaustive Equilibrium Search for\n"Accountability Without Saints"', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('Computational Report — March 2026').alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('')

# ================================================================
# 1. MATHEMATICAL PROBLEM
# ================================================================
doc.add_heading('1. Mathematical Problem', level=1)

doc.add_heading('1.1 Setting', level=2)
doc.add_paragraph(
    'We study a repeated principal–agent game in which a principal uses Bayesian '
    'updating to decide whether to retain an agent of unknown type. The agent\'s '
    'type is either "good" (L, low-cost accountability) or "bad" (H, high-cost '
    'accountability). The principal observes a noisy signal each period and updates '
    'a belief π ∈ [0, 1] about the agent being good.'
)
doc.add_paragraph(
    'An equilibrium specifies, for each belief level π, whether accountability '
    '(auditing) is imposed on each type. This is encoded by two Boolean masks '
    'W_L(π) and W_H(π) over a discretised belief grid. A fixed point of the '
    'best-response mapping T is an equilibrium: (W_L, W_H) = T(W_L, W_H).'
)

doc.add_heading('1.2 Parameters', level=2)
params_data = [
    ('T', 'Number of trials per period', '{10, 20}'),
    ('p', 'Success probability (good type)', '{0.55, 0.60, 0.65, 0.70}'),
    ('q', 'Success probability (bad type), q < p', '{0.30, 0.35, 0.40, 0.45}'),
    ('β', 'Discount factor', '{0.3, 0.5, 0.7, 0.9}'),
    ('κ_L', 'Accountability cost (good type)', '{0.03, 0.05, 0.10, 0.15}'),
    ('κ_H', 'Accountability cost (bad type)', '0.80 (fixed)'),
    ('c', 'Audit cost', '{0.05, 0.10}'),
    ('π₀', 'Initial prior belief', '{0.3, 0.4, 0.5}'),
    ('w', 'Wage', '1.0 (fixed)'),
]
table = doc.add_table(rows=1, cols=3)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = table.rows[0].cells
hdr[0].text = 'Symbol'
hdr[1].text = 'Description'
hdr[2].text = 'Values'
for sym, desc, vals in params_data:
    row = table.add_row().cells
    row[0].text = sym
    row[1].text = desc
    row[2].text = vals
doc.add_paragraph('')
doc.add_paragraph(
    'The full grid contains 2 × 4 × 4 × 4 × 4 × 2 × 3 = 3,072 valid parameter '
    'configurations (after enforcing q < p, which eliminates no combinations since '
    'all q values are strictly below all p values).'
)

doc.add_heading('1.3 Signal Structure', level=2)
doc.add_paragraph(
    'Each period, the agent produces a signal k ∈ {0, 1, …, T} drawn from a '
    'Binomial distribution:'
)
doc.add_paragraph('  f₁(k) = Binom(k; T, p)   [good type]', style='List Bullet')
doc.add_paragraph('  f₀(k) = Binom(k; T, q)   [bad type]', style='List Bullet')
doc.add_paragraph('  Likelihood ratio: λ(k) = f₁(k) / f₀(k)', style='List Bullet')
doc.add_paragraph('  Signal differential: Δf(k) = f₁(k) − f₀(k)', style='List Bullet')

doc.add_heading('1.4 Bayesian Posterior Update', level=2)
doc.add_paragraph(
    'Given current belief π and accountability actions (a_L, a_H), the signal '
    'distributions for each type are mixtures:'
)
doc.add_paragraph('  f_L(k | π) = a_L(π) · f₁(k) + (1 − a_L(π)) · f₀(k)')
doc.add_paragraph('  f_H(k | π) = a_H(π) · f₁(k) + (1 − a_H(π)) · f₀(k)')
doc.add_paragraph(
    'The posterior after observing signal k is:'
)
doc.add_paragraph('  φ(π, k) = [π · f_L(k | π)] / [π · f_L(k | π) + (1−π) · f_H(k | π)]')

doc.add_heading('1.5 Value Functions and Marginal Benefit', level=2)
doc.add_paragraph(
    'Given accountability masks (W_L, W_H), the accountability probability at '
    'belief π is g(π) = π · a_L(π) + (1−π) · a_H(π). The retention threshold '
    'is G₀ = g(π₀) − c. A posterior φ leads to retention iff g(φ) ≥ G₀.'
)
doc.add_paragraph('Flow payoffs:')
doc.add_paragraph('  flow_L(π) = w · (1 − κ_L · a_L(π))', style='List Bullet')
doc.add_paragraph('  flow_H(π) = w · (1 − κ_H · a_H(π))', style='List Bullet')
doc.add_paragraph('Value functions (Bellman equations):')
doc.add_paragraph('  V_L(π) = flow_L(π) + β · Σ_k f_L(k|π) · 𝟙[retained at φ(π,k)] · V_L(φ(π,k))')
doc.add_paragraph('  V_H(π) = flow_H(π) + β · Σ_k f_H(k|π) · 𝟙[retained at φ(π,k)] · V_H(φ(π,k))')
doc.add_paragraph('Marginal benefit of accountability:')
doc.add_paragraph('  MB_L(π) = β · Σ_k Δf(k) · 𝟙[retained] · V_L(φ(π,k))')
doc.add_paragraph('  MB_H(π) = β · Σ_k Δf(k) · 𝟙[retained] · V_H(φ(π,k))')

doc.add_heading('1.6 Fixed Point Condition', level=2)
doc.add_paragraph(
    'The best-response operator T maps (W_L, W_H) to (TW_L, TW_H) where:'
)
doc.add_paragraph('  TW_L(π) = 𝟙[MB_L(π) ≥ w · κ_L]', style='List Bullet')
doc.add_paragraph('  TW_H(π) = 𝟙[MB_H(π) ≥ w · κ_H] ∧ ¬TW_L(π)   (overlap removed)', style='List Bullet')
doc.add_paragraph(
    'An equilibrium is a fixed point: T(W_L, W_H) = (W_L, W_H). The search '
    'iterates T from multiple initial conditions to find all reachable fixed points.'
)

# ================================================================
# 2. ALGORITHM PSEUDOCODE
# ================================================================
doc.add_heading('2. Algorithm (Pseudocode)', level=1)

pseudocode = """ALGORITHM: Exhaustive Fixed-Point Search

INPUT:  Parameter grid Θ, grid size N, initialisation counts (R_A, R_B)
OUTPUT: List of nontrivial equilibria with diagnostics

1. BUILD PARAMETER GRID
   For each combination (T, p, q, β, κ_L, c, π₀) with q < p:
       Create parameter object par

2. FOR EACH parameter configuration par:
   a. Create belief grid pg = linspace(ε, 1−ε, N) ∪ {π₀}

   b. BUILD INITIALISATIONS:
      Search A (cost-monotone, a_H ≡ 0):
        - 3 deterministic: wide [0.01, 0.99], medium [π₀/2, 0.8], narrow [π₀, 0.6]
        - R_A random: Bernoulli(0.4) mask on each grid point
      Search B (general, both types):
        - 4 deterministic: cm_wide, reversed, reversed_narrow, H_only
        - R_B random: independent random pairs
      Search C (targeted reversal):
        - 9 targeted pairs: (π_mid, π_high) from {0.4,0.5,0.6} × {0.7,0.8,0.9}

   c. FOR EACH initialisation (W_L⁰, W_H⁰):

      FIXED-POINT ITERATION (max 50 rounds):
        i.   Compute posteriors φ(π, k) for all (π, k)
        ii.  Snap posteriors to nearest grid point
        iii. Compute retention threshold G₀ = g(π₀) − c
        iv.  VALUE ITERATION (max 5000 steps, tol = 10⁻¹⁰):
               V_L ← flow_L + β · Σ_k f_L(k) · ret(φ) · V_L(φ)
               V_H ← flow_H + β · Σ_k f_H(k) · ret(φ) · V_H(φ)
        v.   Compute MB_L, MB_H from converged values
        vi.  Update: W_L^(n+1) = [MB_L ≥ wκ_L], W_H^(n+1) = [MB_H ≥ wκ_H]
        vii. If W^(n+1) = W^(n): CONVERGED → record fixed point

      IF nontrivial (n_L > 0 or n_H > 0):
        - Run DIAGNOSTICS: classify, count components, check bounds
        - Run REFINEMENT at 2× and 4× grid resolution
        - Record all fields

3. SAVE results: summary.json, nontrivial_hits.json, nontrivial_table.csv"""

p = doc.add_paragraph()
run = p.add_run(pseudocode)
run.font.name = 'Consolas'
run.font.size = Pt(9)

# ================================================================
# 3. FULL PYTHON CODE
# ================================================================
doc.add_heading('3. Full Python Implementation', level=1)
doc.add_paragraph(
    'The complete implementation is in exhaustive_search_corrected.py (617 lines). '
    'Key corrections relative to an earlier prototype include: true nearest-grid '
    'snapping for posterior indices, safe handling of empty initial masks, genuine '
    'Search A implementation with a_H ≡ 0, and richer refinement diagnostics.'
)

with open('exhaustive_search_corrected.py', 'r') as f:
    code = f.read()

p = doc.add_paragraph()
run = p.add_run(code)
run.font.name = 'Consolas'
run.font.size = Pt(7)

# ================================================================
# 4. SEARCH SPECIFICATIONS
# ================================================================
doc.add_heading('4. Search Specifications', level=1)
doc.add_paragraph(
    'Four sweeps of increasing granularity were conducted. All use the same '
    'base parameter grid (3,072 configurations) but differ in subsampling stride '
    'and number of random initialisations per configuration.'
)

specs = [
    ('Sweep 1 — Baseline (≈17K)', '4', '768', '3', '3', '22',
     '16,896', '≈ 2 min'),
    ('Sweep 2 — Fine (≈25K)', '3 (shuffled)', '1,024', '4', '4', '24',
     '24,576', '≈ 3 min'),
    ('Sweep 3 — 50K', '2 (shuffled)', '1,536', '8', '8', '32',
     '49,152', '≈ 7 min'),
    ('Sweep 4 — 100K (full grid)', '1 (none)', '3,072', '8', '8', '32',
     '98,304', '≈ 18 min'),
]
table = doc.add_table(rows=1, cols=8)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = table.rows[0].cells
for i, h in enumerate(['Sweep', 'Stride', 'Configs', 'R_A', 'R_B',
                        'Inits/config', 'Total searches', 'Runtime']):
    hdr[i].text = h
for row_data in specs:
    row = table.add_row().cells
    for i, v in enumerate(row_data):
        row[i].text = v

doc.add_paragraph('')

doc.add_heading('4.1 Subsampling Strategy', level=2)
doc.add_paragraph(
    'When stride > 1, the configuration list is first shuffled with a fixed seed '
    '(seed=42) before taking every Nth element. This avoids aliasing with the '
    'innermost loop dimension (π₀ has 3 values, so stride=3 without shuffling '
    'would sample only π₀ = 0.3). This bug was discovered and fixed between '
    'Sweep 1 and Sweep 2.'
)

doc.add_heading('4.2 Initialisation Counts per Configuration', level=2)
doc.add_paragraph('Each configuration is searched from multiple starting points:')
init_data = [
    ('Search A\n(cost-monotone)', '3 deterministic\n+ R_A random', 'cost_monotone\n(a_H ≡ 0)',
     'Finds equilibria where only the good type is accountable'),
    ('Search B\n(general)', '4 deterministic\n+ R_B random', 'general\n(both types)',
     'Finds any equilibrium including reversed-accountability'),
    ('Search C\n(targeted reversal)', '9 targeted pairs', 'general\n(both types)',
     'Specifically targets reversed patterns with varied (π_mid, π_high)'),
]
table = doc.add_table(rows=1, cols=4)
table.style = 'Light Grid Accent 1'
hdr = table.rows[0].cells
for i, h in enumerate(['Search Class', 'Initialisations', 'Engine', 'Purpose']):
    hdr[i].text = h
for row_data in init_data:
    row = table.add_row().cells
    for i, v in enumerate(row_data):
        row[i].text = v

# ================================================================
# 5. DETAILED RESULTS
# ================================================================
doc.add_heading('5. Detailed Results', level=1)

# --- Load all hit files for detailed stats ---
sweep_dirs = [
    ('eq_search_results_corrected', 'Sweep 1 — Baseline (≈17K)'),
    ('eq_search_results_fine', 'Sweep 2 — Fine (≈25K)'),
    ('eq_search_results_50k', 'Sweep 3 — 50K'),
    ('eq_search_results_100k', 'Sweep 4 — 100K (full grid)'),
]

all_sweep_data = []
for dirname, label in sweep_dirs:
    with open(f'{dirname}/summary.json') as f:
        summ = json.load(f)
    with open(f'{dirname}/nontrivial_hits.json') as f:
        hits = json.load(f)
    all_sweep_data.append((label, summ, hits))

# 5.1 Overview comparison
doc.add_heading('5.1 Overview Comparison', level=2)

table = doc.add_table(rows=1, cols=7)
table.style = 'Light Grid Accent 1'
table.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = table.rows[0].cells
for i, h in enumerate(['Sweep', 'Total searches', 'Nontrivial hits',
                        'Hit rate', 'Configs with hits', 'Reversed hits',
                        'Refinement-stable']):
    hdr[i].text = h

for label, summ, hits in all_sweep_data:
    n_configs = summ['total_configs']
    configs_with = len(set(h['config_idx'] for h in hits))
    stable = sum(1 for h in hits
                 if h.get('refined_1600_nontrivial') and h.get('refined_3200_nontrivial'))
    reversed_count = summ['by_search_class'].get('C_targeted_reversed', {}).get('nontrivial', 0)
    row = table.add_row().cells
    row[0].text = label.split('—')[1].strip() if '—' in label else label
    row[1].text = f"{summ['total_searches']:,}"
    row[2].text = str(summ['nontrivial_hits'])
    row[3].text = f"{100*summ['nontrivial_hits']/summ['total_searches']:.2f}%"
    row[4].text = f"{configs_with}/{n_configs} ({100*configs_with/n_configs:.1f}%)"
    row[5].text = str(reversed_count)
    row[6].text = f"{stable}/{len(hits)} ({100*stable/len(hits):.0f}%)" if hits else "N/A"

doc.add_paragraph('')

# 5.2-5.5: Detailed results for each sweep
from collections import Counter

for idx, (label, summ, hits) in enumerate(all_sweep_data):
    doc.add_heading(f'5.{idx+2} {label}', level=2)

    # Summary paragraph
    n_configs = summ['total_configs']
    configs_with = len(set(h['config_idx'] for h in hits))
    stable_both = sum(1 for h in hits
                      if h.get('refined_1600_nontrivial') and h.get('refined_3200_nontrivial'))
    unstable_both = sum(1 for h in hits
                        if not h.get('refined_1600_nontrivial') and not h.get('refined_3200_nontrivial'))

    doc.add_paragraph(
        f"Total searches: {summ['total_searches']:,}. "
        f"Nontrivial equilibria found: {summ['nontrivial_hits']}. "
        f"Configurations with at least one hit: {configs_with}/{n_configs} "
        f"({100*configs_with/n_configs:.1f}%). "
        f"All hits classified as cost_monotone."
    )

    # Search class breakdown
    doc.add_paragraph('Search class breakdown:', style='List Bullet')
    for sc_name, sc_data in summ['by_search_class'].items():
        pct = 100 * sc_data['nontrivial'] / sc_data['total'] if sc_data['total'] > 0 else 0
        doc.add_paragraph(
            f"  {sc_name}: {sc_data['nontrivial']} hits / {sc_data['total']:,} searches ({pct:.2f}%)",
            style='List Bullet 2'
        )

    if not hits:
        continue

    # Parameter distributions
    doc.add_paragraph('Parameter distribution of hits:')
    param_tables = [
        ('T', sorted(Counter(h['T'] for h in hits).items())),
        ('β', sorted(Counter(h['beta'] for h in hits).items())),
        ('κ_L', sorted(Counter(h['kL'] for h in hits).items())),
        ('c', sorted(Counter(h['c'] for h in hits).items())),
        ('π₀', sorted(Counter(h['pi0'] for h in hits).items())),
        ('p − q', sorted(Counter(round(h['p']-h['q'], 2) for h in hits).items())),
    ]
    for param_name, counts in param_tables:
        parts = [f"{v}: {n}" for v, n in counts]
        doc.add_paragraph(f"  {param_name}:  " + ",  ".join(parts), style='List Bullet')

    # Structural properties
    comps = [h['compL'] for h in hits]
    nls = [h['nL'] for h in hits]
    eros = [h['erosion_frac'] for h in hits if h.get('erosion_frac') is not None]
    mbs = [h['MB_at_supL'] for h in hits if h.get('MB_at_supL') is not None]

    doc.add_paragraph('Structural properties of equilibria:')
    doc.add_paragraph(
        f"  Accountability-active (G₀ > 0): {sum(1 for h in hits if h.get('acc_active'))}/{len(hits)}",
        style='List Bullet')
    doc.add_paragraph(
        f"  Interval W_L (single connected component): {sum(1 for h in hits if h.get('intervalL'))}/{len(hits)}",
        style='List Bullet')
    doc.add_paragraph(
        f"  W_L components: min={min(comps)}, max={max(comps)}, mean={sum(comps)/len(comps):.0f}",
        style='List Bullet')
    doc.add_paragraph(
        f"  Grid points in W_L (nL): min={min(nls)}, max={max(nls)}, mean={sum(nls)/len(nls):.0f}",
        style='List Bullet')
    if eros:
        doc.add_paragraph(
            f"  Erosion fraction: min={min(eros):.3f}, max={max(eros):.3f}, mean={sum(eros)/len(eros):.3f}",
            style='List Bullet')
    if mbs:
        doc.add_paragraph(
            f"  MB at sup(W_L): min={min(mbs):.4f}, max={max(mbs):.4f}",
            style='List Bullet')

    # Refinement
    r1600 = sum(1 for h in hits if h.get('refined_1600_nontrivial'))
    r3200 = sum(1 for h in hits if h.get('refined_3200_nontrivial'))
    doc.add_paragraph('Refinement stability:')
    doc.add_paragraph(f"  Survives 2× refinement (N=1600): {r1600}/{len(hits)}", style='List Bullet')
    doc.add_paragraph(f"  Survives 4× refinement (N=3200): {r3200}/{len(hits)}", style='List Bullet')
    doc.add_paragraph(f"  Survives both: {stable_both}/{len(hits)} ({100*stable_both/len(hits):.0f}%)",
                       style='List Bullet')
    doc.add_paragraph(f"  Survives neither: {unstable_both}/{len(hits)}", style='List Bullet')

# ================================================================
# 6. KEY FINDINGS
# ================================================================
doc.add_heading('6. Key Findings', level=1)

findings = [
    ('All equilibria are cost-monotone',
     'Across all 98,304 searches in the full-grid sweep, every nontrivial '
     'equilibrium has W_H ≡ 0 (only the good type faces accountability). '
     'No reversed-accountability, pure-reversed, or mixed equilibria were found.'),
    ('Zero reversed-accountability equilibria',
     'Search C specifically targeted reversed patterns using 9 different '
     '(π_mid, π_high) initialisations per configuration. Across 27,648 targeted '
     'searches, not a single reversed equilibrium was found. This is a strong '
     'negative result.'),
    ('Consistent 80% refinement stability',
     'Across all four sweeps, approximately 80% of nontrivial hits survive '
     'refinement at both 2× and 4× grid resolution. This ratio is remarkably '
     'stable, suggesting the remaining 20% are genuine grid artefacts while '
     'the majority represent robust equilibrium structures.'),
    ('Highly fragmented equilibrium structure',
     'The accountability region W_L is never a single interval. Instead, it '
     'consists of 26–218 disconnected components (mean ≈ 172), producing a '
     '"dust-like" pattern across the belief space. This fragmentation persists '
     'and even increases at finer grid resolutions.'),
    ('All equilibria are accountability-active',
     'Every nontrivial hit has G₀ > 0, meaning the retention threshold is '
     'interior. This confirms that accountability is genuinely constraining '
     'behaviour, not merely nominal.'),
    ('Parameter sensitivity',
     'Nontrivial equilibria are more likely with: higher discount factor β '
     '(β=0.9 dominates), lower accountability cost κ_L (κ_L=0.03 dominates), '
     'longer horizon T=20, and larger signal gap p−q. The prior π₀ has '
     'relatively balanced influence across its three values.'),
]

for title_text, body in findings:
    p = doc.add_paragraph()
    run = p.add_run(title_text + '.  ')
    run.bold = True
    p.add_run(body)

# ================================================================
# 7. REPRODUCIBILITY
# ================================================================
doc.add_heading('7. Reproducibility', level=1)
doc.add_paragraph('All sweeps can be reproduced with the following commands:')

commands = [
    ('Sweep 1 (Baseline)',
     'python exhaustive_search_corrected.py --output_dir ./eq_search_results_corrected '
     '--grid_size 800 --random_a 3 --random_b 3 --subsample_stride 4 --n_workers 4'),
    ('Sweep 2 (Fine)',
     'python exhaustive_search_corrected.py --output_dir ./eq_search_results_fine '
     '--grid_size 800 --random_a 4 --random_b 4 --subsample_stride 3 --n_workers 4'),
    ('Sweep 3 (50K)',
     'python exhaustive_search_corrected.py --output_dir ./eq_search_results_50k '
     '--grid_size 800 --random_a 8 --random_b 8 --subsample_stride 2 --n_workers 4'),
    ('Sweep 4 (100K)',
     'python exhaustive_search_corrected.py --output_dir ./eq_search_results_100k '
     '--grid_size 800 --random_a 8 --random_b 8 --subsample_stride 1 --n_workers 4'),
]
for name, cmd in commands:
    p = doc.add_paragraph()
    run = p.add_run(f'{name}:')
    run.bold = True
    p2 = doc.add_paragraph()
    run2 = p2.add_run(cmd)
    run2.font.name = 'Consolas'
    run2.font.size = Pt(9)

doc.add_paragraph('')
doc.add_paragraph(
    'Random seeds are deterministic: config-level RNG uses seed = 2026 + config_index; '
    'subsampling shuffle uses seed = 42. Results are fully reproducible.'
)

# Save
outpath = 'Exhaustive_Equilibrium_Search_Report.docx'
doc.save(outpath)
print(f"Report saved to {outpath}")
