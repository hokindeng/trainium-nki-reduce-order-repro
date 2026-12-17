#!/usr/bin/env python3
"""tensor_reduce(add) on the vector engine: the device adds strictly left to right; nki.simulate
uses NumPy's pairwise sum. Results differ in the last bits (hundreds of ULP on sums that cancel),
and a row of -0.0 sums to -0.0 on the device but +0.0 in nki.simulate.

    python run.py            # needs a trn2 instance (one NeuronCore)
"""
import sys
import numpy as np
import trn
import nki
import nki.isa as nisa
import nki.language as nl

P, W = 128, 2048


@nki.jit
def row_sum(x):
    a = nl.ndarray(x.shape, nl.float32, buffer=nl.sbuf)
    s = nl.ndarray((x.shape[0], 1), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    nisa.tensor_reduce(dst=s, data=a, op=nl.add, axis=(1,), engine=nisa.vector_engine)
    out = nl.ndarray((x.shape[0], 1), nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=s)
    return out


def main():
    trn.header("tensor_reduce add: summation order and the sign of zero")
    rng = np.random.default_rng(3)
    x = rng.standard_normal((P, W)).astype(np.float32)
    x[:, W // 2:] = -x[:, :W // 2][:, ::-1] + rng.standard_normal((P, W // 2)).astype(np.float32) * 1e-3   # cancels
    x[0, :] = np.float32(-0.0)                                                                             # row of -0.0
    orders = {"left to right": np.cumsum(x, axis=1, dtype=np.float32)[:, -1],
              "NumPy pairwise (np.add.reduce)": np.add.reduce(x, axis=1, dtype=np.float32)}
    sim = np.asarray(trn.simulate(row_sum, x))[:, 0]
    neff, comp = trn.compile_trn2(row_sum, x, simulate_compiled=True)
    comp = np.asarray(comp)[:, 0]
    dev = trn.Device(0).run(neff, {"x": x})["output_0"][:, 0]
    rows = slice(1, None)
    for name, got in (("device", dev), ("nki.simulate", sim), ("compiled-program simulation", comp)):
        print(f"\n{name}:")
        for o, want in orders.items():
            print(f"   bit-equal to {o:32s}: {np.mean(got[rows].view(np.int32) == want[rows].view(np.int32)) * 100:6.2f} % of rows")
        print(f"   row of -0.0 sums to {got[0]!r} (sign bit {int(np.signbit(got[0]))})")
    u = trn.ulp_diff(dev[rows], sim[rows])
    print(f"\ndevice vs nki.simulate: {int((u > 0).sum())} of {P - 1} rows differ, up to {int(u.max())} ULP")
    ok = int((u > 0).sum()) > 0 or np.signbit(dev[0]) != np.signbit(sim[0])
    return trn.verdict(bool(ok), "device sums left to right; nki.simulate sums pairwise and loses the sign of -0.0")


if __name__ == "__main__":
    sys.exit(main())
