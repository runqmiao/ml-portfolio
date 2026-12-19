import importlib.util, os, sys, time
import numpy as np, torch, torch.nn as nn

HERE = "/Users/miaorunqiao/mrq/mrqq/haixing/Linear_Internal_Wave_model/new/pinn-freq-tide"
spec = importlib.util.spec_from_file_location("mix", os.path.join(HERE, "53_pinn_3d_mix.py"))
mix = importlib.util.module_from_spec(spec); spec.loader.exec_module(mix)
sys.path.insert(0, HERE)

class A: kx = 6; ky = 4; kz = 6; iludrop = 5e-4; ilufill = 50.0
args = A()
dev = torch.device("mps")
amps = [mix.load_amp(n, args, dev) for n in ["fd3d_S5_e10_ny8_a05", "fd3d_S5_e10_ny8_a30"]]

def make_net(seed=0):
    torch.manual_seed(seed)
    mods = [nn.Linear(35, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 2)]
    return nn.Sequential(*mods).to(dev)

def task_grad(net, amp, scale):
    out = net(amp["F"])
    a = amp["mask"] * out[:, 0]; b = amp["mask"] * out[:, 1]
    psi = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
    r = amp["A"] @ psi - amp["rhs"]
    q = amp["ilu"].solve(r)
    w = amp["AH"] @ amp["PH_ilu"].solve(q)
    wr = torch.tensor(w.real.astype(np.float32), device=dev)
    wi = torch.tensor(w.imag.astype(np.float32), device=dev)
    loss = 2.0 * scale * (wr * a + wi * b).sum() / amp["n"]
    g = torch.autograd.grad(loss, list(net.parameters()))
    return loss.item(), g

net = make_net()
g1 = task_grad(net, amps[0], 1.0 / 0.18)[1]
g2 = task_grad(net, amps[1], 1.0 / 0.22)[1]
n1 = torch.sqrt(sum((x ** 2).sum() for x in g1)).item()
n2 = torch.sqrt(sum((x ** 2).sum() for x in g2)).item()
dot = sum((a * b).sum() for a, b in zip(g1, g2)).item()
print(f"init: |g1|={n1:.3e} |g2|={n2:.3e} cos={dot/(n1*n2):.3f}")

# simulate 200 steps of sum-mode Adam lr=1e-3 and see loss evolution vs single
for lr in [1e-3, 2e-4]:
    net = make_net(0)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scales = [1.0 / 0.18, 1.0 / 0.22]
    for it in range(300):
        loss = 0.0
        for k, amp in enumerate(amps):
            lk, _ = task_grad(net, amp, scales[k]) if False else (None, None)
        out = []
        tot = 0.0
        for k, amp in enumerate(amps):
            o = net(amp["F"]); a = amp["mask"] * o[:, 0]; b = amp["mask"] * o[:, 1]
            psi = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
            r = amp["A"] @ psi - amp["rhs"]; q = amp["ilu"].solve(r); w = amp["AH"] @ amp["PH_ilu"].solve(q)
            wr = torch.tensor(w.real.astype(np.float32), device=dev); wi = torch.tensor(w.imag.astype(np.float32), device=dev)
            tot = tot + 2.0 * scales[k] * (wr * a + wi * b).sum() / amp["n"]
        opt.zero_grad(); tot.backward(); opt.step()
        if it in (0, 50, 100, 200, 299):
            with torch.no_grad():
                rels = []
                for amp in amps:
                    o = net(amp["F"]); a = amp["mask"] * o[:, 0]; b = amp["mask"] * o[:, 1]
                    psi = (a.detach().cpu().numpy() + 1j * b.detach().cpu().numpy()).astype(np.complex128)
                    rels.append(np.linalg.norm(psi - amp["truth"]) / np.linalg.norm(amp["truth"]))
            print(f"sum lr={lr} it={it}: rels={rels[0]:.3f},{rels[1]:.3f}")