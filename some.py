import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p = "output_samples_promoter/promoter_lstm_D"
g, r, sig = np.load(p+"_generated.npy"), np.load(p+"_real.npy"), np.load(p+"_signal.npy")
s = np.load(p+"_sei_h3k4me3.npz"); sg, sr = s["generated"], s["real"]
gc = lambda t: ((t == 1) | (t == 2)).mean(-1)

# 1) Split the MSE: sampling noise for a fixed signal vs. systematic miss
within = sg.var(0, ddof=0).mean()              # spread across the 5 sets, same signal
miss2  = ((sg.mean(0) - sr) ** 2).mean()       # (mean of sets - real)^2
print("MSE", ((sg - sr) ** 2).mean().round(4), "= within", within.round(4), "+ miss^2", miss2.round(4))

# 2) Can the signal itself predict GC / Sei score? (linear read-out, 5-fold CV)
X = sig.reshape(len(sig), 64, 16).mean(-1)
m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12)))
cv = KFold(5, shuffle=True, random_state=0)
for name, y in [("GC", gc(r)), ("Sei score", sr)]:
    pred = cross_val_predict(m, X, y, cv=cv)
    print(name, "CV r from signal:", np.corrcoef(pred, y)[0, 1].round(3))