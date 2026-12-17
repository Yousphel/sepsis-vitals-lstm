import numpy as np, pandas as pd

VITALS = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp']
STATIC = ['Age','Gender']
NV = len(VITALS)
VAL = list(range(0, NV)); MSK = list(range(NV, 2*NV)); DLT = list(range(2*NV, 3*NV))
ALL = VAL + MSK + DLT
HORIZONS = [6, 12, 24]
DELTA_CAP = 48.0

# STARTER plausibility ranges. CONFIRM WITH A CLINICIAN, then list the final values in Appendix B.
RANGES = {'HR':(20,300), 'O2Sat':(50,100), 'Temp':(25,45), 'SBP':(30,300),
          'MAP':(20,250), 'DBP':(10,200), 'Resp':(3,80)}

def add_onset(df):
    """Sepsis-3 onset = first labelled hour + 6 (labels in the files are shifted 6 h early)."""
    first = df[df.SepsisLabel == 1].groupby('patient_id')['hour'].min() + 6
    df = df.copy(); df['onset'] = df['patient_id'].map(first)   # NaN if never septic
    return df

def clean(df):
    df = df.copy()
    for v, (lo, hi) in RANGES.items():
        df.loc[(df[v] < lo) | (df[v] > hi), v] = np.nan
    return df

def fit_stats(train_df):
    med = train_df[VITALS].median()
    filled = train_df.groupby('patient_id')[VITALS].ffill().fillna(med)
    st = train_df.groupby('patient_id')[STATIC].first()
    return {'median': med, 'mean': filled.mean(), 'std': filled.std().replace(0, 1),
            'static_mean': st.mean(), 'static_std': st.std().replace(0, 1)}

def build_arrays(df, stats):
    """df must be sorted by patient_id, hour with a fresh 0..n-1 index."""
    assert (df.index == np.arange(len(df))).all()
    g = df['patient_id']
    raw = df[VITALS].to_numpy(np.float32)
    mask = (~np.isnan(raw)).astype(np.float32)
    delta = np.empty_like(raw)
    for j, v in enumerate(VITALS):                       # hours since last observation
        oh = df['hour'].where(df[v].notna()).groupby(g).ffill()
        d = (df['hour'] - oh).fillna(df['hour'] + 1)
        delta[:, j] = np.minimum(d.to_numpy(), DELTA_CAP) / DELTA_CAP
    filled = df.groupby('patient_id')[VITALS].ffill().fillna(stats['median'])
    vals = ((filled - stats['mean']) / stats['std']).to_numpy(np.float32)
    feat = np.concatenate([vals, mask, delta], axis=1).astype(np.float32)
    pid = g.to_numpy()
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1]
    lens = np.diff(np.r_[starts, len(df)])
    st = df.groupby('patient_id', sort=True)[STATIC].first()
    st = ((st - stats['static_mean']) / stats['static_std']).fillna(0).to_numpy(np.float32)
    hours = df['hour'].to_numpy(); onset = df['onset'].to_numpy(dtype=float)
    out = {'feat': feat, 'static': st,
           'pidx': np.repeat(np.arange(len(starts)), lens),
           'rstart': np.repeat(starts, lens),
           'pid_row': pid, 'hours': hours, 'onset': onset,
           'hospital': df['hospital'].to_numpy().astype('U1'),
           'split': df['split'].to_numpy().astype('U6'),
           'valid': np.isnan(onset) | (hours < onset)}
    for H in HORIZONS:
        out[f'y{H}'] = ((~np.isnan(onset)) & (hours < onset) & (onset <= hours + H)).astype(np.int8)
    return out

def load_arrays(path):
    z = np.load(path); A = {k: z[k] for k in z.files}
    A['y'] = {H: A[f'y{H}'] for H in HORIZONS}; return A

PADROW = np.zeros(3*NV, np.float32); PADROW[DLT] = 1.0   # padded hour: unobserved, max gap

def batch_windows(A, rows, cols, L=24):
    """Return a (B, L, len(cols)) window ending at each row, left-padded at the start of a stay."""
    idx = rows[:, None] + np.arange(-L + 1, 1)[None, :]
    pad = idx < A['rstart'][rows][:, None]
    idx = np.where(pad, rows[:, None], idx)
    w = A['feat'][idx]
    w[pad] = PADROW
    return w[:, :, cols]

def rows_of(A, split, hospital=None):
    m = A['valid'] & (A['split'] == split)
    if hospital is not None: m &= (A['hospital'] == hospital)
    return np.flatnonzero(m)

def window_features(df, windows=(6, 12, 24)):
    """Summary features for the baselines (computed on cleaned, NON-imputed values)."""
    g = df.groupby('patient_id')
    out = {}
    na = df[VITALS].isna().astype(np.float32); na['patient_id'] = df['patient_id']
    for w in windows:
        r = g[VITALS].rolling(w, min_periods=1)
        for stat in ['mean', 'std', 'min', 'max', 'skew', 'kurt']:
            res = getattr(r, stat)().reset_index(level=0, drop=True)
            for v in VITALS: out[f'{v}_{stat}_{w}'] = res[v].astype(np.float32)
        miss = na.groupby('patient_id')[VITALS].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        for v in VITALS: out[f'{v}_miss_{w}'] = miss[v].astype(np.float32)
    X = pd.DataFrame(out, index=df.index)
    X['Age'] = df['Age'].astype(np.float32); X['Gender'] = df['Gender'].astype(np.float32)
    return X

def sirs_score(df):
    """Vitals-only SIRS count (Bone et al., 1992) on the latest available values."""
    f = df.groupby('patient_id')[['HR','Resp','Temp']].ffill()
    return ((f.HR > 90).astype(int) + (f.Resp > 20).astype(int)
            + ((f.Temp > 38) | (f.Temp < 36)).astype(int)).to_numpy()

def save_preds(path, model, H, seed, A, rows, p):
    pd.DataFrame({'model': model, 'H': H, 'seed': seed,
                  'split': A['split'][rows], 'hospital': A['hospital'][rows],
                  'patient_id': A['pid_row'][rows], 'hour': A['hours'][rows],
                  'onset': A['onset'][rows], 'y': A['y'][H][rows],
                  'p': np.asarray(p, np.float32)}).to_parquet(path)