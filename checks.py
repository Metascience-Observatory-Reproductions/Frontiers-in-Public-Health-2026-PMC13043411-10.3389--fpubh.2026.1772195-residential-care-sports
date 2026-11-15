"""Consistency checks on Data_Sheet_2.csv and the paper's tables. No random-number generator is used.
Every number quoted in README.md's "Supporting observations" comes from this script's output."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
d = pd.read_csv(next(HERE.glob('*-residential-care-sports.csv')))
DIMS = ['场地设施', '健身指导', '活动组织', '信息咨询', '体质监测']
EN = ['Facilities', 'Fitness guidance', 'Activity organization', 'Information consultation', 'Physical monitoring']


def icols(k, x):
    return [c for c in d.columns if c.startswith(f'{k}_{x}_') and not c.endswith('_mean')]


f = lambda v, n=3: f'{v:.{n}f}'


def head(s):
    print('\n' + s)


# 1 ---------------------------------------------------------------------------------------
head('1. The outcome variable of Tables 8 and 10 follows from the CSV columns')
sup = d[[f'supply_{x}' for x in DIMS]]
print('   supply_count == sum of the five supply_* columns:', int((sup.sum(axis=1) == d.supply_count).sum()), 'of 278')
print('   gap_planB == supply_count - urgent_count_new     :', int((d.supply_count - d.urgent_count_new == d.gap_planB).sum()), 'of 278')
print('   gap_binary_planB == (gap_planB <= 0)             :', int(((d.gap_planB <= 0).astype(int) == d.gap_binary_planB).sum()), 'of 278')
print('   gap <= 0:', int((d.gap_planB <= 0).sum()), f'({100 * (d.gap_planB <= 0).mean():.1f}%); gap > 0:',
      int((d.gap_planB > 0).sum()), f'({100 * (d.gap_planB > 0).mean():.1f}%)   [paper: 97 (34.9%) and 181 (65.1%)]')
print('   Table 8 frequencies, -2..+5 (paper: 4, 27, 66, 79, 52, 35, 12, 3):',
      [int((d.gap_planB == v).sum()) for v in range(-2, 6)])
print('   Table 7 overall accessibility % (paper: 44.6, 34.5, 79.1, 61.9, 51.8):',
      [float(round(100 * d[f'supply_{x}'].mean(), 1)) for x in DIMS])

# 2 ---------------------------------------------------------------------------------------
head("2. Table 1 (Cronbach's alpha) recomputed from the 40 items")


def alpha(X):
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1))


paper_a = {'demand': [0.822, 0.767, 0.816, 0.830, 0.845], 'satisfaction': [0.812, 0.798, 0.822, 0.784, 0.837]}
for k in ('demand', 'satisfaction'):
    got = [float(round(alpha(d[icols(k, x)].values), 3)) for x in DIMS]
    print(f'   {k:12s} computed {got}   paper {paper_a[k]}   equal: {got == paper_a[k]}')

# 3 ---------------------------------------------------------------------------------------
head('3. Table 2 counts recomputed (paper values in brackets)')
t2 = [('gender', [155, 123], ['female', 'male']), ('age', [53, 119, 85, 21], ['60-69', '70-79', '80-89', '90+']),
      ('education', [136, 79, 46, 17], ['primary', 'junior_high', 'high_school', 'college']),
      ('income', [71, 80, 85, 42], ['below_2000', '2000_3000', '3000_5000', 'above_5000']),
      ('self_care', [136, 70, 72], ['dependent', 'partial', 'full']),
      ('residence_time', [61, 136, 81], ['below_1yr', '1_3yr', 'above_3yr']),
      ('institution_type', [114, 92, 72], ['public', 'private', 'ppp'])]
allq = True
for col, paper, labs in t2:
    got = [int((d[col] == lab).sum()) for lab in labs]
    allq &= got == paper
    print(f'   {col:17s} {got}  paper {paper}')
print('   all equal:', allq)

# 4 ---------------------------------------------------------------------------------------
head('4. Table 4 (and 5, 9) against the data: the printed M and SD are not the data statistics')
t4 = {'demand': [(4.03, .42), (4.05, .44), (3.57, .51), (3.51, .56), (3.48, .62)],
      'satisfaction': [(3.00, .60), (3.03, .57), (3.30, .61), (3.19, .62), (3.21, .63)]}
print('   dimension                 | paper M (SD)  | data: mean of the 4 items | SD of all item scores | SD of the 278 dimension means')
for k in ('demand', 'satisfaction'):
    for i, x in enumerate(DIMS):
        v = d[icols(k, x)].values
        print(f'   {k[:3]} {EN[i]:24s}| {t4[k][i][0]:.2f} ({t4[k][i][1]:.2f})  | {v.mean():.3f}'
              f'                     | {v.std(ddof=1):.3f}                 | {d[f"{k}_{x}_mean"].std(ddof=1):.3f}')
gaps = [round(a[0] - b[0], 2) for a, b in zip(t4['demand'], t4['satisfaction'])]
print('   Table 5 gaps (paper: 1.03, 1.02, 0.27, 0.32, 0.27) are the differences of the printed Table 4 means:', gaps)
print('   gap of the data, mean of gap_* columns:', [float(round(d[f'gap_{x}'].mean(), 2)) for x in DIMS])
print('   Table 4 means - data means (demand, satisfaction):',
      [float(round(t4['demand'][i][0] - d[icols('demand', x)].values.mean(), 3)) for i, x in enumerate(DIMS)],
      [float(round(t4['satisfaction'][i][0] - d[icols('satisfaction', x)].values.mean(), 3)) for i, x in enumerate(DIMS)])

# 5 ---------------------------------------------------------------------------------------
head('5. Rounding and clipping of the 40 item columns')
allv = d[[c for k in ('demand', 'satisfaction') for x in DIMS for c in icols(k, x)]].values
print('   item scores:', allv.size, '| min', allv.min(), '| max', allv.max(),
      '| exactly 5.00:', int((allv == 5).sum()), '| exactly 1.00:', int((allv == 1).sum()),
      '| not on a 0.01 grid:', int((np.abs(allv * 100 - np.round(allv * 100)) > 1e-6).sum()),
      '| whole numbers:', int((allv == np.round(allv)).sum()))
print(f'   whole-number item scores: {100 * (allv == np.round(allv)).mean():.1f}% of all item scores. The paper describes "a 5-point Likert scale"'
      ' (1-5); responses on such a scale are whole numbers.')
dmean = d[[f'demand_{x}_mean' for x in DIMS]].values
print('   respondent-level dimension means that are a multiple of 0.25 (the only values the mean of four whole-number responses can take):',
      int((np.abs(dmean * 4 - np.round(dmean * 4)) < 1e-9).sum()), 'of', dmean.size)
m = d[icols('demand', DIMS[0])].mean(axis=1)
print('   demand_场地设施_mean == round(mean of the four printed items, 2):',
      int((np.round(m, 2) == d['demand_场地设施_mean']).sum()), 'of 278')
print('   total_gap == sum of the five gap_* columns, as printed:',
      int((np.round(d[[f'gap_{x}' for x in DIMS]].sum(axis=1), 2) == d.total_gap).sum()), 'of 278')

# 6 ---------------------------------------------------------------------------------------
head('6. Table 10 (logistic regression) recomputed from the CSV, DV = gap_binary_planB')
X = np.c_[np.ones(278), d.gender_code, d.age_code, d.education_code, d.income_code, d.self_care_code,
          d.residence_code, d.satisfaction_z, d.inst_private, d.inst_ppp]
y = d.gap_binary_planB.values.astype(float)


def fit(X, y):
    nll = lambda b: -(y * (X @ b) - np.log1p(np.exp(X @ b))).sum()
    r = minimize(nll, np.zeros(X.shape[1]), method='BFGS', options={'gtol': 1e-10})
    b = r.x
    p = 1 / (1 + np.exp(-X @ b))
    se = np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)))
    return b, se, 2 * r.fun, p


b, se, m2ll, p = fit(X, y)
names = ['Constant', 'Gender', 'Age group', 'Education', 'Income', 'Self-care', 'Length of stay', 'Overall satisfaction (z)',
         'Private', 'PPP']
paper = [(1.482, .769), (-.092, .278), (.050, .164), (-.491, .159), (-.503, .139), (-.095, .167), (.001, .195), (-.725, .157),
         (-.222, .330), (-.081, .345)]
for n, bb, ss, (pb, ps) in zip(names, b, se, paper):
    print(f'   {n:26s} B {bb:+.3f} (paper {pb:+.3f})   SE {ss:.3f} (paper {ps:.3f})')
null = fit(np.ones((278, 1)), y)[2]
llr = null - m2ll
nag = (1 - np.exp((m2ll - null) / 278)) / (1 - np.exp(-null / 278))
print(f'   -2LL {m2ll:.2f} (paper 310.55) | LLR chi2 {llr:.2f} (paper 49.06) | Nagelkerke R2 {nag:.3f} (paper 0.223)'
      f' | accuracy {100 * ((p > .5) == (y == 1)).mean():.1f}% (paper 69.1%)')

# 7 ---------------------------------------------------------------------------------------
head('7. Table 3 recomputed from the CSV, by institution type (public / private / PPP); paper values in brackets')
order = ['public', 'private', 'ppp']
paper3 = {'self_care_code': ['1.65 (0.85)', '1.93 (0.81)', '1.75 (0.82)'],
          'income_code': ['2.17 (1.03)', '2.62 (0.96)', '2.31 (1.03)'],
          'age_code': ['2.22 (0.81)', '2.35 (0.92)', '2.24 (0.85)'],
          'education_code': ['1.78 (0.93)', '1.89 (0.93)', '1.71 (0.93)'],
          'health_code': ['3.16 (1.05)', '3.16 (0.94)', '2.88 (1.02)'],
          'overall_satisfaction': ['3.139 (0.23)', '3.123 (0.21)', '3.126 (0.24)']}
for col, pv in paper3.items():
    cells = []
    for g, ptxt in zip(order, pv):
        v = d.loc[d.institution_type == g, col]
        cells.append(f'{v.mean():.2f} ({v.std(ddof=1):.2f}) [{ptxt}]' if col != 'overall_satisfaction' else
                     f'{v.mean():.3f} ({v.std(ddof=1):.2f}) [{ptxt}]')
    H = stats.kruskal(*[d.loc[d.institution_type == g, col] for g in order])
    print(f'   {col:21s}', ' | '.join(cells), f'| H = {H.statistic:.3f}, p = {H.pvalue:.3f}')
male = [100 * d.loc[d.institution_type == g, 'gender_code'].mean() for g in order]
print('   male proportion %:', [float(round(v, 1)) for v in male], ' [paper 45.6, 41.3, 45.8]')
rate = [100 * d.loc[d.institution_type == g, 'gap_binary_planB'].mean() for g in order]
print('   supply-demand gap rate %:', [float(round(v, 1)) for v in rate], ' [paper 36.8, 31.5, 36.1]')
print('   chi2 for gap rate:', round(stats.chi2_contingency(pd.crosstab(d.institution_type, d.gap_binary_planB))[0], 3), '[paper 0.698]')
print('   chi2 for male proportion:', round(stats.chi2_contingency(pd.crosstab(d.institution_type, d.gender_code))[0], 3), '[paper 0.483]')

# 8 ---------------------------------------------------------------------------------------
head('8. Table 6 item means (demand, satisfaction) against the CSV')
t6 = [('场地设施', '无障碍设施', 4.25, 2.81), ('健身指导', '安全防护', 4.12, 2.92), ('场地设施', '适老化器材', 3.99, 2.87),
      ('场地设施', '室内活动室', 4.13, 3.06), ('健身指导', '运动处方', 3.94, 2.90), ('健身指导', '专业教练', 4.15, 3.13),
      ('健身指导', '康复训练', 4.12, 3.22), ('信息咨询', '效果评估', 3.64, 2.93), ('体质监测', '慢病监控', 3.60, 2.92),
      ('场地设施', '户外场地', 3.94, 3.28)]
for dim, it, pd_, ps_ in t6:
    print(f'   {dim}/{it}: paper {pd_:.2f}, {ps_:.2f} | CSV {d[f"demand_{dim}_{it}"].mean():.2f}, '
          f'{d[f"satisfaction_{dim}_{it}"].mean():.2f}')

# 9 ---------------------------------------------------------------------------------------
head('9. Self-rated health (the column the screen flagged)')
print('   health_code distribution 1..5:', [int((d.health_code == v).sum()) for v in range(1, 6)],
      '| text label and code agree on all 278 rows:',
      bool((d.health.map({'very_poor': 1, 'poor': 2, 'fair': 3, 'good': 4, 'very_good': 5}) == d.health_code).all()))
