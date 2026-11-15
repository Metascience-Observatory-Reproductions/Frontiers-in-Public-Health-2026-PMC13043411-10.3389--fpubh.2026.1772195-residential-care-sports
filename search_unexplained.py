"""Where do the columns that replay.py does not reproduce come from? A search, not a result.

For each unexplained column this slides the 278 published values along (a) NumPy's legacy
uniform stream and (b) its standard-normal stream, seed 2024, over the first 400,000 positions,
and reports the strongest correlation. A column that is a thresholded draw from the stream
(like the ten columns replay.py reproduces) would show a correlation far above the
chance level of about 0.3 at its position.  Needs NumPy and SciPy; takes about a minute.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
d = pd.read_csv(next(HERE.glob('*-residential-care-sports.csv')))
DIMS = ['场地设施', '健身指导', '活动组织', '信息咨询', '体质监测']
LEN = 400_000


def slide(x, s):
    x = (x - x.mean()) / x.std()
    n = len(x)
    c, c2 = np.cumsum(np.r_[0, s]), np.cumsum(np.r_[0, s * s])
    m = (c[n:] - c[:-n]) / n
    v = (c2[n:] - c2[:-n]) / n - m * m
    return fftconvolve(s, x[::-1], mode='valid') / n / np.sqrt(v)


u = np.random.RandomState(2024).random_sample(LEN)
z = np.random.RandomState(2024).standard_normal(LEN)

# where replay.py's draws end: the next uniform double after 2,780 uniforms + 10 normal blocks
rs = np.random.RandomState(2024)
rs.random_sample(2780)
for _ in range(10):
    rs.standard_normal((278, 4))
nxt = rs.random_sample(1)[0]
end = int(np.where(u == nxt)[0][0])
print(f'replay.py consumes uniform-stream positions 0..{end - 1}; the next draw would be position {end}.\n')
print('column                    stream   best offset   correlation   (offset - end of replay.py draws)')
for c in [f'supply_{x}' for x in DIMS] + ['gap_binary']:
    x = d[c].values.astype(float)
    for name, s in (('uniform', u), ('normal', z)):
        r = slide(x, s)
        i = int(np.argmax(np.abs(r)))
        print(f'{c:24s}  {name:7s}  {i:9d}   {r[i]:+.3f}       {i - end if name == "uniform" else ""}')
print('\nChance level: the largest |correlation| among 400,000 windows of 278 random values is about 0.3.')
print('Only gap_binary stands out (uniform stream); the five supply_* columns do not.')
