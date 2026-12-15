"""Verify a finite state graph and replay all edges independently with NumPy."""

import numpy as np


def check_graph(graph, n):
    codes = graph["codes"]
    labels = graph["labels"]
    output = graph["output"]
    edges = graph["edges"]
    roots = graph["roots"]
    size = len(codes)
    assert labels.shape == (size,) and output.shape == edges.shape == (size, 3)
    assert roots.shape == (n,) and codes.ndim == 2
    assert all(
        np.issubdtype(arr.dtype, np.integer) for arr in (codes, labels, output, edges, roots)
    )
    assert min(edges.min(), roots.min()) >= 0 and max(edges.max(), roots.max()) < size
    assert np.array_equal(labels[roots], np.arange(n))
    assert np.array_equal(graph["initial_output"], np.arange(n))
    moved = (-labels) % 4 if n == 4 else np.where(labels < 2, 1 - labels, labels)
    reference = np.column_stack((labels, (labels + 1) % n, moved))
    assert np.array_equal(output, reference)
    assert np.array_equal(labels[edges], reference)
    seen = set(roots.tolist())
    frontier = list(seen)
    while frontier:
        for new in edges[frontier.pop()]:
            if new not in seen:
                seen.add(int(new))
                frontier.append(int(new))
    assert len(seen) == size
    # For these permutation actions a reachable code must identify a unique vertex.
    assert len({row.tobytes() for row in codes}) == size
    return size


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def numpy_cell(weights, arm, n):
    def linear(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    def norm(x, name):
        v = x - x.mean(-1, keepdims=True)
        std = np.sqrt((v * v).mean(-1, keepdims=True) + 1e-5)
        return v / std * weights[name + ".weight"] + weights[name + ".bias"]

    z = linear(np.eye(n + 3), "embed")
    hidden = norm(z, "first.0")
    for i in (1, 3, 5):
        pre = linear(hidden, f"first.{i}")
        hidden = pre * sigmoid(pre)
    z = z + linear(hidden, "first.7")
    inputs = norm(z, "norm")
    if arm == "point_gru":
        inputs = inputs + weights["time_vector"]

    def predict(h, symbols, m):
        x = inputs[symbols]
        if arm == "point_cfc":
            a = linear(np.concatenate((x, h), axis=1), "cell.backbone")
            p, q, r, b = np.split(linear(a * sigmoid(a), "cell.heads"), 4, axis=1)
            gate = sigmoid(0.24 * r + b)
            state = np.tanh(p) + gate * (np.tanh(q) - np.tanh(p))
        elif arm == "point_gru":
            x1 = x @ weights["cell.weight_ih_l0"].T + weights["cell.bias_ih_l0"]
            h1 = h @ weights["cell.weight_hh_l0"].T + weights["cell.bias_hh_l0"]
            xr, xz, xn = np.split(x1, 3, axis=1)
            hr, hz, hn = np.split(h1, 3, axis=1)
            new = np.tanh(xn + sigmoid(xr + hr) * hn)
            state = new + sigmoid(xz + hz) * (h - new)
        else:
            raise ValueError(arm)
        code = np.rint(m * state)
        logits = linear(norm(z[symbols] + code / m, "head.0"), "head.1")
        return code, logits

    return predict


def check_network(graph, weights, arm, n, m):
    size = check_graph(graph, n)
    step = numpy_cell(weights, arm, n)
    q = graph["codes"]
    assert np.abs(q.astype(np.int64)).max() <= m
    first, initial = step(np.zeros((n, q.shape[1])), np.arange(n), m)
    assert np.array_equal(first, q[graph["roots"]])
    assert np.array_equal(initial.argmax(-1), graph["initial_output"])
    for i in range(0, size, 1024):
        sl = slice(i, i + 1024)
        state = np.repeat(q[sl].astype(np.float64) / m, 3, axis=0)
        words = np.tile(np.arange(n, n + 3), len(q[sl]))
        code, logits = step(state, words, m)
        assert np.array_equal(code.reshape(-1, 3, q.shape[1]), q[graph["edges"][sl]])
        assert np.array_equal(logits.argmax(-1).reshape(-1, 3), graph["output"][sl])
    return size
