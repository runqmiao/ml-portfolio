import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"]=["PingFang HK","Songti SC","SimHei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
MS="synthetic/physics"; FIG="/Users/miaorunqiao/mrq/mrqq/机器学习/两项目总结_2026-11/图11_临界度扫描.png"
r=json.load(open(os.path.join(MS,"gamma_sweep.json")))["cases"]
g=[c["gamma_max"] for c in r]; br=[c["bot_ratio"] for c in r]
fc=[100*c["frac_energy_in_critical_band"] for c in r]; m1=[100*c["mode1_share"] for c in r]
fig,ax=plt.subplots(1,2,figsize=(11.2,4.3))
ax[0].plot(g,br,"o-",color="#d62728",lw=1.8)
for xi,v in zip(g,br): ax[0].text(xi,v+0.03,f"{v:.2f}",ha="center",fontsize=8)
ax[0].axvline(1.0,color="#777",ls="--",lw=1.2); ax[0].text(1.02,0.74,"γ=1 临界",fontsize=8.5,color="#777")
ax[0].set_xlabel("最大底坡的临界性 γ = slope / s_crit")
ax[0].set_ylabel("近底/表层振幅比")
ax[0].set_title("线性骨架在近临界区变得更“底部增强”",fontsize=11.5)
ax[0].grid(alpha=0.25)
ax[1].plot(g,fc,"s-",color="#4a6fa5",lw=1.8,label="临界带（|γ−1|<0.3）内能量占比")
ax[1].plot(g,m1,"^--",color="#9e9e9e",lw=1.4,label="mode-1 能量份额")
ax[1].set_xlabel("γ"); ax[1].set_ylabel("百分比（%）")
ax[1].set_title("近临界只把 5–7% 的能量放进临界带，mode-1 几乎不变",fontsize=11.5)
ax[1].legend(fontsize=8.5); ax[1].grid(alpha=0.25)
fig.tight_layout(); fig.savefig(FIG,dpi=180); print("->",FIG)
