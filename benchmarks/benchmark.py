"""Benchmark tables for dpstate-lab (exact Fractions; floats only for
Gaussian profiles / AUC / entropy).  Run: python3 benchmarks/benchmark.py
"""

import math
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dpstate.core import (
    affected_fraction,
    auc,
    bucket_entropy,
    decay_differences,
    delayed_differences,
    epsilon_gaussian,
    epsilon_trigger,
    erase_threshold,
    loss_scale_differences,
    mu_for_auc,
    quantisation_mse,
    quantize,
    separation,
    shared_batch_difference,
    step_difference,
    vector_difference,
)

G, M, BENIGN, C = F(1, 4), 8, F(1, 4), F(1)


def table(title):
    print(f"\n== {title} ==")


table("1. Per-step difference vs record amax A (g=1/4, levels=8)")
for a in (1, 2, 3, 4, 5, 6, 8, 16, 32, 128):
    print(f"A={a:>4}  q(g)={quantize(G, F(a), M)!s:>5}  diff={step_difference(G, F(a), BENIGN, M)}")

table("2. Erase threshold by mantissa levels (g=1/4)")
for levels in (2, 4, 8, 16, 64, 256):
    print(f"levels={levels:>3}  erase iff A > {erase_threshold(G, levels)}")

table("3. Delayed buffer: separation R(H), g=C/4, A=32 (C=1)")
for h in (16, 32, 64, 65, 128, 256, 1024):
    diffs = delayed_differences(G, F(32), BENIGN, h, M, h)
    print(f"H={h:>5}  R/C={separation(diffs):.4f}  sqrt(H)/4={math.sqrt(h)/4:.4f}"
          f"  AUC(sigma=C)={auc(separation(diffs)):.6f}")

table("4. Defences at H=256: flush / amax cap / RowWise")
for flush in (1, 4, 16, 64, 256):
    diffs = delayed_differences(G, F(32), BENIGN, 256, M, 256,
                                flush_every=flush)
    print(f"flush every {flush:>3}: R/C={separation(diffs):.4f}")
g = F(3, 16)
for cap in (F(1, 2), F(1), F(3, 2), F(2), F(3), F(4)):
    diffs = delayed_differences(g, F(1024), g, 256, M, 256, amax_cap=cap)
    print(f"amax cap {cap!s:>4} (g=3/16): diff/step={diffs[0]!s:>6}  R={separation(diffs):.4f}")
print("RowWise stateless: R=0 exactly")

table("5. Decaying amax state A=32, g=1/4")
for rho in (F(1, 2), F(3, 4), F(9, 10), F(99, 100)):
    diffs = decay_differences(G, F(32), BENIGN, rho, M, 2000)
    nz = [i + 1 for i, d in enumerate(diffs) if d != 0]
    print(f"rho={rho!s:>6}  nonzero steps={len(nz):>4}  last={max(nz)}  R={separation(diffs):.4f}")

table("6. Shared per-tensor scale in one minibatch (g=1/4, A=32, C=1)")
for n in (2, 4, 8, 9, 16, 64, 256, 1024):
    d = shared_batch_difference(n, G, F(32), F(32), C, M)
    print(f"n={n:>5}  sum diff={d!s:>7}  mean diff={d/n}  nominal mean bound 2C/n={F(2,n)}")

table("7. Dynamic loss scale: overflow at step 0, growth interval K")
for k in (4, 16, 64, 256):
    diffs = loss_scale_differences(F(3, 16), F(1, 4), k, k)
    print(f"K={k:>4}  diff/step={diffs[0]}  R={separation(diffs):.4f}")

table("8. Subsampling: affected-step fraction 1-(1-q)^H vs q")
for q in (F(1, 100), F(1, 20), F(1, 10)):
    for h in (32, 128, 256):
        frac = affected_fraction(q, h)
        print(f"q={float(q):.2f} H={h:>4}  affected={float(frac):.4f}"
              f"  ratio to q={float(frac)/float(q):.1f}x")

table("9. Epsilon inflation, single trigger vs single subsampled step")
print("(q=0.01, sigma=4C, delta=1e-5, g=C/4; nominal mu_step=2C/sigma=0.5)")
eps_single = epsilon_trigger(1e-5, 0.01, 0.5)
for h in (32, 128, 256, 1024):
    r = separation(delayed_differences(G, F(32), BENIGN, h, M, h))
    eps_trig = epsilon_trigger(1e-5, 0.01, r / 4)
    print(f"H={h:>5}  R/C={r:.3f}  eps_trigger={eps_trig:.5f}"
          f"  eps_single={eps_single:.5f}  ratio={eps_trig/eps_single:.2f}x"
          f"  conditional eps={epsilon_gaussian(1e-5, r/4):.3f}")

table("10. Auditor AUC <-> separation mu; utility MSE; scale channel")
for target in (0.744, 0.820, 0.922):
    print(f"AUC={target}  <=>  mu={mu_for_auc(target):.3f}")
row = [F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16)]
print(f"row MSE own scale={quantisation_mse(row, F(1), M)}"
      f"  stale scale 1/4={quantisation_mse(row, F(1,4), M)}"
      f"  shared scale 32={quantisation_mse(row, F(32), M)}")
for d in (1, 4, 16, 64):
    diffs = vector_difference([G] * d, F(32), M)
    print(f"row dim {d:>3}: shared-scale diff norm={separation(diffs):.3f}"
          f" (= full benign row norm {math.sqrt(d)/4:.3f})")
amaxes = [F(2) ** k for k in range(11)]
print(f"scale-bucket entropy, A uniform over 2^0..2^10:"
      f" {bucket_entropy(amaxes, [F(1,11)]*11):.3f} bits (log2 11={math.log2(11):.3f})")
