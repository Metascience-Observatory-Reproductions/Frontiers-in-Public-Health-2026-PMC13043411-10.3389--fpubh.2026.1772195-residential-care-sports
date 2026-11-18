# Reproducing data in "Supply-demand structural analysis of sports services in Chinese residential care facilities: a cross-sectional study in Zhengzhou" with a random number generator

**Summary**

- The supplementary file `Data_Sheet_2.csv` (278 respondents, 109 columns) is reproduced in **99 columns, 27,522 cells**, by one NumPy legacy-generator program with `np.random.seed(2024)`. `replay.py` regenerates every one of those cells and the published value equals it.
- The reproduced cells are the ten respondent characteristics (including self-rated health, the column the screen flagged), all 40 demand and satisfaction item scores, and every column derived from them (means, gaps, counts, z-score).
- The paper presents these values as answers to a face-to-face survey of 278 older adults. It does not say they were simulated or generated.
- The generator's parameters are the numbers in the paper's Table 4: the printed mean and SD of each dimension are the mean and SD of the normal draws, not the data's own statistics. Table 1, Table 2, Table 8 and Table 10 are, in contrast, reproduced from the CSV exactly.
- Nine columns (the five accessibility items `supply_*` and four columns built on them or beside them) are not explained.

## Paper

Liu S., Wang H., Kong Y. "Supply-demand structural analysis of sports services in Chinese residential care facilities: a cross-sectional study in Zhengzhou." *Frontiers in Public Health* 2026; 14: 1772195 (published 19 March 2026).
[doi:10.3389/fpubh.2026.1772195](https://doi.org/10.3389/fpubh.2026.1772195) · [Europe PMC](https://europepmc.org/article/PMC/PMC13043411).

## Dataset

`Data_Sheet_2.csv` is the paper's supplementary data. The Data availability statement says: "The original contributions presented in the study are included in the article/Supplementary material, further inquiries can be directed to the corresponding author." The CSV has one row per respondent (`id` 1-278), ten characteristics, 20 demand and 20 satisfaction items, and derived columns. `Frontiers-in-Public-Health-2026-PMC13043411-10.3389--fpubh.2026.1772195-residential-care-sports.csv` is that file unchanged.

What the paper says the values are:

- Methods, Data collection: "The survey was administered through face-to-face interviews, in which trained interviewers posed each question sequentially and recorded responses." and "yielding 278 valid questionnaires (effective response rate: 89.1%)".
- Methods, Measurement instruments: "Self-rated health status was measured on a 5-point scale (1 = very poor, 5 = very good)". "All demand items employed a 5-point Likert scale (1 = not needed at all, 2 = not much needed, 3 = somewhat needed, 4 = quite needed, 5 = very much needed)".
- Table 4 caption: "Demand and satisfaction by service dimension (N = 278)."
- The only randomness the paper describes is for choosing institutions: "Computer-generated random numbers were used for random sampling within each stratum" (Methods, Study area and sampling design). It describes no generated or simulated respondent values.

## Finding

One program, seeded once, draws the columns in this order:

```python
rs = np.random.RandomState(2024)                       # np.random.seed(2024)
# 1. ten categorical columns, in CSV order: gender, age, education, income, health,
#    residence_time, self_care, marital_status, chronic_disease, institution_type
u = rs.random_sample(278)
category = labels[np.searchsorted(cum, u, side="right")]   # e.g. health: cum = .05 .25 .68 .91 1
# 2. ten blocks of four correlated items: five demand dimensions, then five satisfaction dimensions
rho = alpha / (4 - 3 * alpha)
L = np.linalg.cholesky(sd**2 * (rho * np.ones((4, 4)) + (1 - rho) * np.eye(4)))
x = mu + rs.standard_normal((278, 4)) @ L.T
item = np.round(np.clip(x, 1, 5), 2)
# 3. the remaining columns are computed from the unrounded x
```

- **Self-rated health (`health`, `health_code`).** Each respondent's code is a step function of one uniform draw: very poor below 0.05, poor below 0.25, fair below 0.68, good below 0.91, very good above. These draws are stream positions 1112-1389, which is why the screen's fit by a straight line (`1.596 + 3.058 * u`) misses 36 of its 258 values by one unit while the step function reproduces all 278.
- **Other characteristics.** The cut-points are in `replay.py`. Each column takes the next 278 draws, so the ten columns occupy draws 0-2779 without gaps.
- **Items.** The 40 item scores are 10 blocks of `standard_normal((278, 4))`. Within a block the four items share one correlation (0.485-0.586, which is Spearman-Brown for alpha 0.79-0.85). Values are clipped to [1, 5] and rounded to two decimals, giving 53 scores of exactly 5.00 and 2 of exactly 1.00.
- **Means, gaps and counts.** Each `_mean` is the mean of the four unrounded items (rounded to two decimals); `gap_*` is demand mean minus satisfaction mean, from unrounded means; `total_gap` and `overall_satisfaction` are likewise from unrounded values. `urgent_*` is "demand mean > 4" and `adequate_*` is "satisfaction mean > 3.5", on the printed means. `satisfaction_z` is the z-score of the printed `overall_satisfaction`.
- **Parameters.** The five demand blocks use (mean, SD) = (4.03, 0.42), (4.05, 0.44), (3.57, 0.51), (3.51, 0.56), (3.48, 0.62), and the satisfaction blocks (3.00, 0.60), (3.03, 0.57), (3.30, 0.61), (3.19, 0.62), (3.21, 0.63). These are the values in Table 4.
- The paper does not say that any of these values were generated.

Run `python replay.py` (NumPy only). It writes `compare.csv` and prints:

```
categorical (labels and codes): 5004 of 5004 cells reproduced
item scores: 11120 of 11120 cells reproduced
derived columns: 11398 of 11398 cells reproduced

27522 of 27522 cells reproduced (99 columns; every cell equals the published value at its printed precision).
```

## Published vs generated values

Generated values are shown rounded as printed. `compare.csv` has every column's published value, exact generated value and difference for all 278 rows.

<table>
<tr><th rowspan="2">id</th><th colspan="2">health</th><th colspan="2">health_code</th><th colspan="2">institution_type</th><th colspan="2">demand_场地设施_室内活动室</th><th colspan="2">satisfaction_场地设施_室内活动室</th><th colspan="2">demand_场地设施_mean</th><th colspan="2">gap_场地设施</th><th colspan="2">total_gap</th><th colspan="2">overall_satisfaction</th></tr>
<tr><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th><th>pub.</th><th>gen.</th></tr>
<tr><td>1</td><td>very_good</td><td>very_good</td><td>5</td><td>5</td><td>private</td><td>private</td><td>3.65</td><td>3.65</td><td>2.83</td><td>2.83</td><td>3.82</td><td>3.82</td><td>0.58</td><td>0.58</td><td>2.66</td><td>2.66</td><td>3.15</td><td>3.15</td></tr>
<tr><td>2</td><td>poor</td><td>poor</td><td>2</td><td>2</td><td>public</td><td>public</td><td>3.93</td><td>3.93</td><td>1.38</td><td>1.38</td><td>4.11</td><td>4.11</td><td>2.20</td><td>2.20</td><td>5.98</td><td>5.98</td><td>2.63</td><td>2.63</td></tr>
<tr><td>3</td><td>very_good</td><td>very_good</td><td>5</td><td>5</td><td>ppp</td><td>ppp</td><td>4.07</td><td>4.07</td><td>3.17</td><td>3.17</td><td>4.23</td><td>4.23</td><td>1.40</td><td>1.40</td><td>1.77</td><td>1.77</td><td>3.46</td><td>3.46</td></tr>
<tr><td>277</td><td>fair</td><td>fair</td><td>3</td><td>3</td><td>ppp</td><td>ppp</td><td>3.90</td><td>3.90</td><td>2.29</td><td>2.29</td><td>4.19</td><td>4.19</td><td>1.73</td><td>1.73</td><td>4.55</td><td>4.55</td><td>3.05</td><td>3.05</td></tr>
<tr><td>278</td><td>fair</td><td>fair</td><td>3</td><td>3</td><td>private</td><td>private</td><td>4.42</td><td>4.42</td><td>3.40</td><td>3.40</td><td>4.31</td><td>4.31</td><td>0.78</td><td>0.78</td><td>1.00</td><td>1.00</td><td>3.42</td><td>3.42</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Table 4 gives the generator's parameters, not the data's statistics.** The printed demand means are 4.03, 4.05, 3.57, 3.51, 3.48; the data's item means are 4.057, 4.021, 3.610, 3.538, 3.506. For satisfaction, printed 3.00, 3.03, 3.30, 3.19, 3.21 against 2.978, 2.984, 3.294, 3.158, 3.238. The printed gaps in Table 5 (1.03, 1.02, 0.27, 0.32, 0.27) are differences of the printed Table 4 means; the data's mean gaps are 1.08, 1.04, 0.32, 0.38, 0.27 (facilities, fitness guidance, activity organization, information consultation, physical monitoring).
2. **The scores are not whole-number Likert responses.** The paper describes 5-point scales. Only 167 of 11,120 item scores (1.5%) are whole numbers; the rest have two decimals between 1.00 and 5.00.
3. **The means come from unrounded items.** `demand_场地设施_mean` equals the rounded mean of its four printed items in only 232 of 278 rows, and `total_gap` equals the sum of the printed `gap_*` columns in 151 of 278. The recipe's unrounded values give 278 of 278 for both.
4. **Much of the paper is computed from this CSV.** Recomputing from the file gives Table 1's ten alphas exactly, Table 2's counts exactly, Table 7's overall accessibility percentages, Table 8's frequencies (97 with gap <= 0, 181 above), and every coefficient and standard error of Table 10 with -2LL 310.55, LLR chi2 49.06, Nagelkerke R2 0.223 and 69.1% accuracy. The dataset is what the paper analysed.
5. **Some tables do not follow from the CSV.** Table 3's mean monthly income by institution type (printed 2.17, 2.62, 2.31; CSV 2.39, 2.30, 2.35), self-care (1.65, 1.93, 1.75 against 1.64, 1.88, 1.83), male proportion (45.6, 41.3, 45.8% against 43.9, 43.5, 45.8) and its chi2 (0.483 against 0.102) differ; its age, education and self-rated health rows are within 0.04 of the CSV, and its overall-satisfaction and gap-rate rows match. Table 6's item means do not match the CSV either (for example barrier-free facilities: 4.25 and 2.81 printed, 4.04 and 2.97 in the CSV).

## Technical notes

- `random_sample` returns one 53-bit double from two 32-bit Mersenne Twister words. The ten categorical columns use 2,780 doubles. `standard_normal` then uses NumPy's legacy polar method, which turns pairs of doubles into pairs of normals and rejects some pairs, so the ten item blocks (11,120 normals) end at uniform-stream position 16,987 in `search_unexplained.py`'s count.
- The cut-points are the roundest values consistent with the data, for example income 0.30 / 0.59 / 0.90 and institution type 0.40 / 0.71. Each lies inside the interval the 278 draws allow, and `replay.py` fails if any label differs.
- The Cholesky factor is lower-triangular and applied as `z @ L.T`. The correlation is written as alpha/(4-3 alpha) because that reproduces every value with two-decimal alphas; any parametrisation giving the same correlations would do.
- `rngdetect_replay_kit/` replays only the screen's own fit for `health_code`: a straight line through the draws, which reproduces 222 of its 258 claimed values at the printed precision (see "Generator details"). The step-function recipe in `replay.py` reproduces all 278 values of that column; the kit does not depend on `replay.py`.

## Not explained

- **`supply_场地设施` ... `supply_体质监测`** (the accessibility items SA1-SA5, described as "newly developed service accessibility items" in Methods, Variable measurement). No window of the seed-2024 uniform or normal streams correlates with them above chance (`search_unexplained.py`: largest |r| 0.27-0.32). They may come from another seed or a different construction.
- **`gap_binary`.** It correlates -0.64 with the uniform stream at position 17,346, 358 draws after the end of the item blocks, which is far above chance, but it is not a single-threshold function of those draws, so no recipe was found.
- **`supply_count`, `gap_planB`, `gap_binary_planB`.** They follow exactly from the published `supply_*` columns (278 of 278 each; `checks.py` 1) and are not reproduced independently. Table 10's outcome is `gap_binary_planB`.
- Why Table 4 and the generator share their parameters; which Table 3 and Table 6 values differ and why.
- The parametrisation of the item correlations is inferred, not known.

## Open checks

- Whether an earlier version (thesis, preprint, conference paper) of this dataset exists; none was searched for.
- Whether the supply columns come from the same program with another stream order.
- The authors' raw questionnaires, which would settle what the CSV is. The authors have not been contacted.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | , column 'health_code' | `np.random.seed(2024)`, then `1.5959343428824408 + 3.0581067086265463 * np.random.random_sample(1390)` | `rng(2024)`, then `1.5959343428824408 + 3.0581067086265463 * rand(1390, 1)` | 1113–1389 | 222 of 258 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Frontiers-in-Public-Health-2026-PMC13043411-10.3389--fpubh.2026.1772195-residential-care-sports.csv` | the published `Data_Sheet_2.csv`, unchanged |
| `replay.py` | regenerates 99 columns with NumPy and compares every cell; writes `compare.csv` |
| `compare.csv` | published, generated and difference for every reproduced cell |
| `checks.py` | recomputes the paper's Tables 1-8 and 10 from the CSV |
| `search_unexplained.py` | correlation search for the columns that are not reproduced |
| `requirements.txt` | `numpy`, `scipy` |
| `sources/` | the article XML and the supplementary CSV (not committed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python search_unexplained.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "The author(s) declared that financial support was not received for this work and/or its publication."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
