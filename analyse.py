"""Train one head to retrieve a value from a sequence of key/value tokens."""

import numpy as np
from report import run, save, softmax


def forward(X, Q, K, V):
    q, k, v = X @ Q, X @ K, X @ V
    a = softmax(q @ k.transpose(0, 2, 1) / np.sqrt(Q.shape[1]))
    return softmax((a @ v)[:, -1]), (q, k, v, a)


def gradients(X, Y, Q, K, V):
    p, (q, k, v, a) = forward(X, Q, K, V)
    # Only the final query is supervised. Distribute its error to keys and values.
    g = np.zeros_like(v)
    g[:, -1] = (p - np.eye(6)[Y]) / len(Y)
    dv = a.transpose(0, 2, 1) @ g
    da = g @ v.transpose(0, 2, 1)
    ds = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(Q.shape[1])

    def project(grad):
        return np.einsum("bsi,bsj->ij", X, grad)

    return [project(ds @ k), project(ds.transpose(0, 2, 1) @ q), project(dv)]


def main():
    rng = np.random.default_rng(15)
    keys = ["Ada", "Bo", "Cleo", "Dev"]
    colours = ["red", "blue", "green", "gold", "pink", "teal"]

    def build(n):
        X = np.zeros((n, 5, 14))
        Y = []
        info = []
        while len(Y) < n:
            j = len(Y)
            order = rng.permutation(4)
            values = rng.choice(6, 4, replace=False)
            ask = rng.integers(4)
            X[j, np.arange(4), order] = 1
            X[j, np.arange(4), values + 4] = 1
            X[j, 4, 10 + order[ask]] = 1
            Y.append(values[ask])
            info.append(
                (
                    [keys[k] for k in order],
                    [colours[v] for v in values],
                    keys[order[ask]],
                )
            )
        return X, np.array(Y), info

    X, y, _ = build(800)
    T, u, info = build(200)
    weights = [rng.normal(0, 0.25, (14, d)) for d in (8, 8, 6)]
    runs = []
    history = []
    for step in range(1, 241):
        for w, g in zip(weights, gradients(X, y, *weights)):
            w -= 2 * g
        p, (_, _, _, a) = forward(T, *weights)
        loss = -np.log(p[np.arange(len(T)), u]).mean()
        history.append(loss)
        if step not in [1, 60, 240]:
            continue
        examples = []
        for j, (names, values, ask) in enumerate(info[:6]):
            examples.append(
                [
                    ask + "’s colour?",
                    " · ".join(k + " = " + v for k, v in zip(names, values)),
                    f"Predicted {colours[p[j].argmax()]} · expected {colours[u[j]]}",
                ]
            )
        runs.append(
            run(
                str(step),
                [
                    int(sum(p.argmax(1) == u)),
                    round(100 * np.mean(p.argmax(1) == u), 2),
                    round(loss, 4),
                ],
                "Where does the query look?",
                a[:6, -1],
                ["Slot 1", "Slot 2", "Slot 3", "Slot 4", "Query"],
                [r[0] for r in examples],
                examples,
                "Each row corresponds to one example. The question token attends to four name–colour pairs and itself. Each row sums to one.",
                history,
            )
        )
    save(["Updates", "Correct", "Accuracy (%)", "Test loss"], runs)


if __name__ == "__main__":
    main()
