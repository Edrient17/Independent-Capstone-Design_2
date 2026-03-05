import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_IN = os.path.join(ROOT, "..", "data", "heart.csv")
OUT_DIR = os.path.join(ROOT, "..", "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_IN)

label_col = "target" if "target" in df.columns else df.columns[-1]
df = df.fillna(df.median(numeric_only=True))

X = df.drop(columns=[label_col]).to_numpy(dtype=float)
y = df[label_col].to_numpy(dtype=int).reshape(-1, 1)

X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_va, X_te,  y_va, y_te  = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_va = scaler.transform(X_va)
X_te = scaler.transform(X_te)

def save(name, Xs, ys):
    np.savetxt(os.path.join(OUT_DIR, name), np.hstack([Xs, ys]),
               delimiter=",", fmt="%.10g")

save("train.csv", X_tr, y_tr)
save("val.csv",   X_va, y_va)
save("test.csv",  X_te, y_te)

print("done")