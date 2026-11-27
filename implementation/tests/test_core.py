"""CPU unit tests:  python tests/test_core.py
1. QLinear custom backward == autograd through the explicit formula (mu, gamma, input grads)
2. native_metadata(): s'*(q - z') reproduces the trained weight (deployment stays in native GPTQ form)
3. GPTQ: codes in range, error below RTN on correlated inputs, pack/unpack round-trip"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from msuff import gptq  # noqa: E402
from msuff.qlinear import QLinear  # noqa: E402

torch.manual_seed(0)
out_f, in_f, gs, bits = 48, 256, 64, 4
W = torch.randn(out_f, in_f) * 0.02
X = torch.randn(512, in_f) @ (torch.eye(in_f) + 0.3 * torch.randn(in_f, in_f) / in_f ** 0.5)
H = 2 * X.t() @ X / X.shape[0]
q, s, z = gptq.gptq_layer(W, H, bits, gs)
assert q.max() <= 2 ** bits - 1
deq = s.repeat_interleave(gs, 1) * (q.float() - z.repeat_interleave(gs, 1))
s_r, z_r = zip(*[gptq.minmax_params(W[:, i:i + gs], 2 ** bits - 1) for i in range(0, in_f, gs)])
s_r, z_r = torch.stack(s_r, 1), torch.stack(z_r, 1)
rtn = s_r.repeat_interleave(gs, 1) * (torch.clamp(torch.round(W / s_r.repeat_interleave(gs, 1)) + z_r.repeat_interleave(gs, 1), 0, 15) - z_r.repeat_interleave(gs, 1))
e_g, e_r = ((X @ (deq - W).t()) ** 2).mean(), ((X @ (rtn - W).t()) ** 2).mean()
print(f"gptq out-err {e_g:.3e}  rtn out-err {e_r:.3e}")
assert e_g < e_r
assert torch.equal(gptq.unpack(gptq.pack(q, 4), 4), q)
assert torch.equal(gptq.unpack(gptq.pack(q.clamp(max=7), 3), 3), q.clamp(max=7))

for unit in ("ref4", "grid"):
    m = QLinear(out_f, in_f, gs, q=q, scale=s, zero=z, ref4=gptq.ref4_unit(W, gs), unit=unit,
                train_mu=True, train_scale=True)
    with torch.no_grad():
        m.mu.normal_(0, 0.3)
        m.gamma.normal_(0, 0.05)
    m.train()
    x = torch.randn(3, 5, in_f, dtype=torch.float32, requires_grad=True)
    # custom path (run in fp32 to compare exactly)
    y = m(x)
    gy = torch.randn_like(y)
    (y * gy).sum().backward()
    g_mu, g_ga, g_x = m.mu.grad.clone(), m.gamma.grad.clone(), x.grad.clone()
    # reference through explicit formula
    mu = m.mu.detach().clone().requires_grad_(True)
    ga = m.gamma.detach().clone().requires_grad_(True)
    x2 = x.detach().clone().requires_grad_(True)
    Wr = m.base_weight() * (1 + ga.repeat_interleave(gs, 1)) + (mu * m.unit).repeat_interleave(gs, 1)
    ((x2 @ Wr.t()) * gy).sum().backward()
    for a, b, n in ((g_mu, mu.grad, "mu"), (g_ga, ga.grad, "gamma"), (g_x, x2.grad, "x")):
        err = ((a - b).norm() / b.norm()).item()
        print(f"[{unit}] grad {n}: rel err {err:.2e}")
        assert err < 1e-4, n
    s2, z2 = m.native_metadata()
    Wn = s2.repeat_interleave(gs, 1) * (q.float() - z2.repeat_interleave(gs, 1))
    err = ((Wn - Wr.detach()).abs().max() / Wr.abs().max()).item()
    print(f"[{unit}] native metadata reconstruction rel err {err:.2e}")
    assert err < 1e-5
    m.eval()
    with torch.no_grad():
        assert torch.allclose(m(x.detach()), x.detach() @ Wr.detach().t(), atol=1e-4)
print("ALL OK")
