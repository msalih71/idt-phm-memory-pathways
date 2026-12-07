"""Recompute the 303 common-gain equilibria and compare both readouts to the deposit."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("deposit", type=Path)
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
K = 2 + 1e-12
weights = np.array([.15,.20,.25,.25,.15])

def solve(f, gain):
    s = f / .04
    o0 = f / (.1 + .03*s)
    def states(r):
        e = f / (.2*r + .05*o0)
        o = o0 / r
        m = (.05*e + .05*o + .04*s) / .01
        return np.array([e,o,s,m,f])
    def residual(r):
        m = states(r)[3]
        return r - 1 - gain*m/(K+m)
    r = brentq(residual,1,1+gain,xtol=5e-15) if gain else 1.
    x = states(r)
    de = -.2*x[0]**2/f
    do = -o0/r**2
    dm = (.05*de + .05*do)/.01
    dr = (x[3]/(K+x[3])) / (1-gain*K*dm/(K+x[3])**2)
    dx = dr*np.array([de,do,0.,dm,0.])
    return x,dx

rows = []
for f in (.008,.04,.08):
    for gain in np.linspace(0,1,101):
        x,dx = solve(f,gain)
        if 0<gain<1:
            step = 1e-5
            numerical = (solve(f,gain+step)[0]-solve(f,gain-step)[0])/(2*step)
            np.testing.assert_allclose(dx,numerical,rtol=1e-7,atol=2e-9)
        for readout in (0,1):
            w = weights.copy()
            w[3] *= readout
            score = w @ (x/(1+x+1e-12))
            derivative = w @ ((1+1e-12)*dx/(1+x+1e-12)**2)
            assert derivative < 0
            rows.append([f,gain,readout,*x,score,derivative])
ref = pd.read_csv(args.deposit / "evidence/equilibrium_sensitivity.csv")
result = pd.DataFrame(rows,columns=ref.columns)
np.testing.assert_allclose(result,ref,rtol=1e-10,atol=1e-11)
result.to_csv(args.out/"equilibrium_sensitivity.csv",index=False)
print("Verified 303 equilibrium settings and 606 readout rows.")
