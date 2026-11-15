"""Regenerate Data_Sheet_2.csv (Liu, Wang & Kong, Front. Public Health 2026) from NumPy's legacy
generator with seed 2024, and compare every regenerated cell with the published one.

One program, one seed, drawn in this order (NumPy only, no rngdetect needed):
  1. ten categorical columns: random_sample(278) each, cut at cumulative thresholds;
  2. ten blocks of 20 + 20 items: standard_normal((278, 4)) @ cholesky(cov).T + mean,
     clipped to [1, 5] and rounded to 2 decimals;
  3. the derived columns (means, gaps, counts, z-score, dummies), computed from the draws.

Writes compare.csv (id, then <col>_published, <col>_generated, <col>_diff for every reproduced
column) and exits non-zero unless every cell equals the published value at its printed precision.
Columns that this recipe does not explain are listed at the end (see README, "Not explained").
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = next(HERE.glob('*-residential-care-sports.csv'))
SEED = 2024
N = 278

# ---- 1. categorical columns ------------------------------------------------------------
# (text column, code column, [(label, code), ...], cumulative thresholds on u).
# category = first k with u < cum[k]   (np.random.choice(labels, p=diff(cum)) does the same).
CATEGORICAL = [
    ('gender', 'gender_code', [('male', 1), ('female', 0)], [0.45, 1.0]),
    ('age', 'age_code', [('60-69', 1), ('70-79', 2), ('80-89', 3), ('90+', 4)], [0.20, 0.60, 0.90, 1.0]),
    ('education', 'education_code', [('primary', 1), ('junior_high', 2), ('high_school', 3), ('college', 4)],
     [0.50, 0.75, 0.92, 1.0]),
    ('income', 'income_code', [('below_2000', 1), ('2000_3000', 2), ('3000_5000', 3), ('above_5000', 4)],
     [0.30, 0.59, 0.90, 1.0]),
    ('health', 'health_code', [('very_poor', 1), ('poor', 2), ('fair', 3), ('good', 4), ('very_good', 5)],
     [0.05, 0.25, 0.68, 0.91, 1.0]),                     # <- the column the screen flagged
    ('residence_time', 'residence_code', [('below_1yr', 1), ('1_3yr', 2), ('above_3yr', 3)], [0.21, 0.73, 1.0]),
    ('self_care', 'self_care_code', [('dependent', 1), ('partial', 2), ('full', 3)], [0.48, 0.72, 1.0]),
    ('marital_status', None, [('married', None), ('widowed', None), ('single', None)], [0.35, 0.95, 1.0]),
    ('chronic_disease', 'chronic_code', [('none', 0), ('one', 1), ('two', 2), ('three_plus', 3)],
     [0.08, 0.30, 0.60, 1.0]),
    ('institution_type', None, [('public', None), ('private', None), ('ppp', None)], [0.40, 0.71, 1.0]),
]

# ---- 2. the 40 Likert-type items: 10 blocks of four correlated items ---------------------
DIMS = ['场地设施', '健身指导', '活动组织', '信息咨询', '体质监测']   # facilities, fitness guidance, activity
ITEMS = {                                                          # organisation, information, monitoring
    '场地设施': ['室内活动室', '户外场地', '适老化器材', '无障碍设施'],
    '健身指导': ['专业教练', '运动处方', '康复训练', '安全防护'],
    '活动组织': ['集体活动', '兴趣小组', '竞赛表演', '联谊活动'],
    '信息咨询': ['健康讲座', '项目咨询', '效果评估', '风险提示'],
    '体质监测': ['定期测试', '健康档案', '能力评估', '慢病监控'],
}
# (mean, sd, alpha) per block, in draw order: five demand blocks, then five satisfaction blocks.
# The mean and sd are the values printed in the paper's Table 4. The four items of a block share
# one correlation rho = alpha / (4 - 3 * alpha) (Spearman-Brown for four items, compound symmetry).
BLOCKS = [
    ('demand', '场地设施', 4.03, 0.42, 0.81), ('demand', '健身指导', 4.05, 0.44, 0.81),
    ('demand', '活动组织', 3.57, 0.51, 0.80), ('demand', '信息咨询', 3.51, 0.56, 0.83),
    ('demand', '体质监测', 3.48, 0.62, 0.85),
    ('satisfaction', '场地设施', 3.00, 0.60, 0.80), ('satisfaction', '健身指导', 3.03, 0.57, 0.79),
    ('satisfaction', '活动组织', 3.30, 0.61, 0.83), ('satisfaction', '信息咨询', 3.19, 0.62, 0.80),
    ('satisfaction', '体质监测', 3.21, 0.63, 0.81),
]


def generate():
    rs = np.random.RandomState(SEED)
    g = {}                      # column -> list of 278 generated values (exact, before rounding)
    for text, code, cats, cum in CATEGORICAL:
        u = rs.random_sample(N)
        k = np.searchsorted(np.array(cum), u, side='right')
        g[text] = [cats[i][0] for i in k]
        if code:
            g[code] = [float(cats[i][1]) for i in k]
    dm, sm = {}, {}
    for kind, dim, mu, sd, alpha in BLOCKS:
        rho = alpha / (4 - 3 * alpha)
        cov = sd ** 2 * (rho * np.ones((4, 4)) + (1 - rho) * np.eye(4))
        x = np.clip(mu + rs.standard_normal((N, 4)) @ np.linalg.cholesky(cov).T, 1, 5)
        for j, item in enumerate(ITEMS[dim]):
            g[f'{kind}_{dim}_{item}'] = x[:, j]
        (dm if kind == 'demand' else sm)[dim] = x.mean(axis=1)       # mean of the unrounded items
        g[f'{kind}_{dim}_mean'] = x.mean(axis=1)
    # derived columns -------------------------------------------------------------------
    gap = {d: dm[d] - sm[d] for d in DIMS}
    for d in DIMS:
        g[f'gap_{d}'] = gap[d]
    g['total_gap'] = sum(gap[d] for d in DIMS)
    g['overall_satisfaction'] = np.mean([sm[d] for d in DIMS], axis=0)
    g['demand_overall'] = np.mean([np.round(dm[d], 2) for d in DIMS], axis=0)   # mean of the printed means
    urgent = {d: (np.round(dm[d], 2) > 4).astype(float) for d in DIMS}
    adequate = {d: (np.round(sm[d], 2) > 3.5).astype(float) for d in DIMS}
    for d in DIMS:
        g[f'urgent_{d}'] = urgent[d]
        g[f'adequate_{d}'] = adequate[d]
        g[f'urgent_{d}_new'] = urgent[d]
    g['urgent_count'] = sum(urgent.values())
    g['adequate_count'] = sum(adequate.values())
    g['gap_new'] = g['urgent_count'] - g['adequate_count']
    g['gap_binary_new'] = (g['gap_new'] > 0).astype(float)
    g['urgent_count_new'] = g['urgent_count']
    os2 = np.round(g['overall_satisfaction'], 2)                      # z-score of the printed column
    g['satisfaction_z'] = (os2 - os2.mean()) / os2.std(ddof=1)
    g['inst_private'] = [float(t == 'private') for t in g['institution_type']]
    g['inst_ppp'] = [float(t == 'ppp') for t in g['institution_type']]
    return g


def decimals(col):
    if col in ('demand_overall',):
        return 3
    if col == 'satisfaction_z':
        return None                      # printed at full float precision
    if col.startswith(('demand_', 'satisfaction_', 'gap_')) or col in ('total_gap', 'overall_satisfaction'):
        if col in ('gap_new', 'gap_binary_new'):
            return 0
        return 2
    return 0


def main():
    g = generate()
    with open(DATA, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N
    cols = [c for c in rows[0] if c in g]                              # CSV order
    out = [{'id': r['id']} for r in rows]
    tally = {}
    for c in cols:
        text = isinstance(g[c][0], str)
        dec = decimals(c)
        ok = 0
        for i, r in enumerate(rows):
            pub, gen = r[c], g[c][i]
            if text:
                good = pub == gen
                out[i].update({c + '_published': pub, c + '_generated': gen, c + '_diff': ''})
            else:
                p, gv = float(pub), float(gen)
                good = abs(p - (gv if dec is None else round(gv, dec))) < 1e-9
                d = p - gv
                out[i].update({c + '_published': pub, c + '_generated': repr(gv),
                               c + '_diff': '0' if d == 0 else f'{d:.2e}'})
            ok += good
        kind = ('categorical (labels and codes)' if c in {x[0] for x in CATEGORICAL} or c.endswith('_code')
                else 'item scores' if c.split('_')[0] in ('demand', 'satisfaction') and not c.endswith('_mean')
                and c != 'demand_overall' and c != 'satisfaction_z'
                else 'derived columns')
        t = tally.setdefault(kind, [0, 0])
        t[0] += ok
        t[1] += N
    with open(HERE / 'compare.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for kind, (ok, n) in tally.items():
        print(f'{kind}: {ok} of {n} cells reproduced')
    ok = sum(v[0] for v in tally.values())
    n = sum(v[1] for v in tally.values())
    print(f'\n{ok} of {n} cells reproduced ({len(cols)} columns; every cell equals the published value'
          f' at its printed precision).' if ok == n else f'\n{ok} of {n} cells reproduced.')
    not_gen = [c for c in rows[0] if c not in g and c != 'id']
    print(f'Not reproduced by this recipe ({len(not_gen)} columns): ' + ', '.join(not_gen))
    sys.exit(0 if ok == n else 1)


if __name__ == '__main__':
    main()
