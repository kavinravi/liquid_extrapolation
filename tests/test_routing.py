import numpy as np
import torch

from harness import TASKS
from keyed import LOOKUP, commands, episodes, installed
from routing import Basis, model, sparsemax


def test_sparsemax_projection_and_gradient():
    z = torch.tensor(
        [[1.25, 0.75, -0.5, 0.0], [1.7, 0.3, 0.2, 0.1]], dtype=torch.double, requires_grad=True
    )
    answer = torch.tensor([[0.75, 0.25, 0, 0], [1.0, 0, 0, 0]], dtype=torch.double)
    torch.testing.assert_close(sparsemax(z), answer)
    torch.testing.assert_close(sparsemax(z + 1e8), answer)
    assert torch.autograd.gradcheck(sparsemax, (z,))
    flat = torch.zeros_like(z, requires_grad=True)
    (g,) = torch.autograd.grad(sparsemax(flat)[:, 0].sum(), flat)
    torch.testing.assert_close(g, torch.tensor([[0.75, -0.25, -0.25, -0.25]] * 2, dtype=z.dtype))


def test_reads_and_initialization():
    x = episodes(np.random.default_rng(156001), 32, mixed=True)
    with installed(), torch.no_grad():
        for k in ("basis", "single", "rational", "flex", "warp"):

            def make(project):
                torch.manual_seed(333)
                return model(TASKS["keyed_iso"], 32, kind=k, projected=project)

            net, soft = make(True), make(False)
            torch.testing.assert_close(net.state_dict(), soft.state_dict())
            t = torch.from_numpy(x)
            torch.testing.assert_close(net(t), soft(t), atol=1e-5, rtol=0)
            net.score.copy_(0.2 * torch.eye(4)[LOOKUP])
            np.testing.assert_array_equal(net.read(t).numpy()[..., 0], commands(x)[..., 0])
            torch.testing.assert_close(net.read(t[:, :3]), torch.zeros_like(t[:, :3, :1]))


def test_local_basis():
    mod = Basis().double()
    p = mod.knots[5].reshape(1, 1)
    assert mod(p).item() == 0
    with torch.no_grad():
        mod.weight[5] = 1
    assert mod(p).item() == 2
    torch.testing.assert_close(mod(p + 0.27), torch.full_like(p, 2 / np.e))
