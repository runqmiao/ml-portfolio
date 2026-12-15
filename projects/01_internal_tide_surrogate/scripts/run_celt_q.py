import numpy as np, time, sys
sys.path.insert(0,"..")
from celtpy.solver import celt
d=np.load("../../R_results/R09_results.npz")
H=d["H_profile"]; Xs=d["x_out"]; z=d["z_out"]
N2=np.clip(d["N2_interpolated_values"].T,3e-8,None)
Nm=10; A0=np.zeros(Nm,complex); B0=np.zeros(Nm,complex)
X=0.5*(Xs[:-1]+Xs[1:])
Q=float(H[-1])*0.00841567
print("Q",Q,"H0",H[0],H[-1],"x",Xs[0],Xs[-1])
t0=time.time()
sol=celt(H,X,A0,B0,N2,2*np.pi/(12.4*3600),0.0,0.01,Xs,z,nmodes=Nm,verbose=False,method="march",Q=Q)
print("done %.0fs |u| %.4f"%(time.time()-t0,np.abs(sol.u).max()))
np.savez("celt_py_r09_Q.npz",u=sol.u,p=sol.p,A=sol.A,B=sol.B,H_profile=H,x_out=Xs,z_out=z,Q=Q)
