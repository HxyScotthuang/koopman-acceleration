"""Shared (symmetry-aware) Koopman operators with online Gram accumulation.

For every weight group (rows that play the same role) and every chunk of c input columns, the lifted state of row i is
x_i = [w, m, v] restricted to that chunk (dimension 3c under AdamW). One operator per (group, chunk) is shared by all
rows:  x_i(t+1) = A x_i(t) + B xbar(t),  fitted by ridge regression with the official scaling (lambda * mean diag).
Only the previous snapshot and the small Gram matrices are kept, so memory is O(#params) + O(#chunks * (6c)^2),
independent of the window length. Per-neuron operators would need about (3c)^2 / c = 9c floats per parameter.
"""
import torch

class SharedKoopman:
    def __init__(self, groups, optimizer, chunk=16, ridge=1e-3, use_mean=True):
        self.groups, self.opt, self.c, self.ridge, self.use_mean = groups, optimizer, chunk, ridge, use_mean
        for name, p, rows in groups:
            assert p.shape[1] % chunk == 0, f"{name}: in-dim {p.shape[1]} not divisible by chunk {chunk}"
        self.reset()

    def reset(self):
        self.prev, self.G, self.Cx, self.pairs = None, None, None, 0

    @torch.no_grad()
    def state(self, name, p, rows):
        st = self.opt.state[p]
        w = p.data[rows].float(); m = st["exp_avg"][rows].float(); v = st["exp_avg_sq"][rows].float()
        n, d = w.shape; K = d // self.c
        return torch.cat([t.view(n, K, self.c) for t in (w, m, v)], -1)  # (n, K, 3c)

    def feats(self, x):
        if not self.use_mean: return x
        return torch.cat([x, x.mean(0, keepdim=True).expand_as(x)], -1)  # (n, K, 6c)

    @torch.no_grad()
    def snapshot(self):
        cur = [self.state(*g) for g in self.groups]
        if self.prev is not None:
            if self.G is None:
                self.G = [torch.zeros(x.shape[1], self.feats(x).shape[-1], self.feats(x).shape[-1], dtype=torch.float64, device=x.device) for x in cur]
                self.Cx = [torch.zeros(x.shape[1], self.feats(x).shape[-1], x.shape[-1], dtype=torch.float64, device=x.device) for x in cur]
            for gi, (xp, xc) in enumerate(zip(self.prev, cur)):
                f = self.feats(xp)
                self.G[gi] += torch.einsum("nkd,nke->kde", f, f).double()
                self.Cx[gi] += torch.einsum("nkd,nke->kde", f, xc).double()
            self.pairs += 1
        self.prev = cur

    @torch.no_grad()
    def fit(self):
        self.A = []
        for G, C in zip(self.G, self.Cx):
            s = G.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
            eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
            self.A.append(torch.linalg.solve(G + self.ridge * s[:, None, None] * eye, C).float())

    @torch.no_grad()
    def rollout(self, horizons):
        """Returns {h: [x_h per group]} for the requested horizons (in snapshot units)."""
        out, x = {}, [p.clone() for p in self.prev]
        for h in range(1, max(horizons) + 1):
            x = [torch.einsum("nkd,kde->nke", self.feats(xi), A) for xi, A in zip(x, self.A)]
            if h in horizons: out[h] = [xi.clone() for xi in x]
        return out

    @torch.no_grad()
    def apply(self, xs, post_jump_opt="keep"):
        """Load predicted weights; optimiser state: keep (unchanged), predicted (from the rollout), or reset (zeroed)."""
        c = self.c
        for (name, p, rows), x in zip(self.groups, xs):
            n, K, _ = x.shape
            p.data[rows] = x[..., :c].reshape(n, K * c).to(p.dtype)
            st = self.opt.state[p]
            if post_jump_opt == "predicted":
                st["exp_avg"][rows] = x[..., c:2 * c].reshape(n, K * c).to(p.dtype)
                st["exp_avg_sq"][rows] = x[..., 2 * c:].reshape(n, K * c).clamp_min(0).to(p.dtype)
        if post_jump_opt == "reset":
            for g in self.opt.param_groups:
                for p in g["params"]:
                    st = self.opt.state.get(p)
                    if st:
                        st["exp_avg"].zero_(); st["exp_avg_sq"].zero_()
                        st["step"] = torch.zeros_like(st["step"]) if torch.is_tensor(st["step"]) else 0
