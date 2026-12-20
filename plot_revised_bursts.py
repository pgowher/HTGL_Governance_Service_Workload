"""Regenerate the revised clock-aligned curve and simulation daily-max markers."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import bursts
import model

ROOT = Path(__file__).resolve().parent
f = bursts.cdr_unattended_shares()["energy"]
lam = float(sum(model.component_rates(bursts.headline_inputs("Australia (NECF regions)")).values())) / bursts.DAY
table = pd.read_csv(ROOT / "data/model/burst_simulation.csv")
fig, ax = plt.subplots(figsize=(5.2,3.2), layout="constrained")
for period,jitter,color in [(3600,1,"#0072B2"),(3600,60,"#D55E00"),(900,10,"#009E73")]:
    x = np.unique(np.r_[np.geomspace(1,1000,700), [jitter,period-1,period,period+1]])
    x = x[(x >= 1) & (x <= 1000)]
    ax.loglog(x,[bursts.par_aligned(f,period,jitter,w) for w in x],
              color=color, label=f"P={period//60} min, J={jitter} s")
    subset = table[(table.mechanism=="clock-aligned") &
                   table.params.str.contains(f"P={period}; J={jitter}$", regex=True)]
    ax.scatter(subset.window_s, subset.simulated_daily_max/lam,
               edgecolors=color, facecolors="none", s=22)
ax.set(xlabel="Counting window (s)",ylabel="Peak-to-average ratio",xlim=(1,1000))
ax.legend(fontsize=8,loc="upper right")
ax.grid(True,which="major",alpha=.22)
out=ROOT/"revision_figures"
out.mkdir(exist_ok=True)
fig.savefig(out/"fig4_clock_aligned_corrected.pdf")
plt.close(fig)
