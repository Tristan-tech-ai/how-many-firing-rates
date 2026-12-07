"""check_gaussian_counts.py: the numbers and the figure of the section "Computed counts of the Gaussian channel" of the Supplementary Material.

Gaussian channel with unit noise and input in [-a, a]. Data in this folder:
  count_changes.csv   138 half-lengths a at which the number of mass points of the capacity-achieving input changes from
                      K_before to K_after = K_before + 1 (K_before from 3 to 144; 54, 56, 58 and 60 missing)
  stored-optima/      2668 computed optima (fields A, K, residual of the Kuhn-Tucker equations at the mass points, verdict,
                      and for most files off_atom_max, the largest value of the Kuhn-Tucker function minus the capacity found
                      between the mass points; positions and masses in the fields u and w)
The curve is 0.4002 (a + beta/2)^(4/3) with beta/2 = 1.99080397355; 0.4002 = (3/2)(3/(16 pi^2))^(1/3) rounded to four digits.
Usage: python check_gaussian_counts.py   (writes fig_gauss_count.pdf next to itself if matplotlib is installed)
"""
import csv
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BETA_HALF = 1.99080397355
C = math.floor(1.5 * (3 / (16 * math.pi ** 2)) ** (1 / 3) * 1e4 + 0.5) / 1e4


def law(a):
    return C * (a + BETA_HALF) ** (4 / 3)


changes = [(int(r["K_before"]), float(r["a"])) for r in csv.DictReader(open(os.path.join(HERE, "count_changes.csv")))]
optima = []
for p in sorted(glob.glob(os.path.join(HERE, "stored-optima", "*.json"))):
    r = json.load(open(p, encoding="utf-8"))
    a = float(str(r["A"]).replace("np.float64(", "").rstrip(")"))
    optima.append((a, int(r["K"]), float(r["residual"]), r.get("verdict"), r.get("off_atom_max")))

res_changes = [kb + 0.5 - law(a) for kb, a in changes]
res_optima = [k - law(a) for a, k, _, _, _ in optima]
offs = [float(o[4]) for o in optima if o[4] is not None]
print("curve: %.4f (a + %.4f)^(4/3)" % (C, BETA_HALF))
print("count changes: %d, K_before %d to %d, a %.4f to %.4f" % (len(changes), changes[0][0], changes[-1][0],
                                                              min(a for _, a in changes), max(a for _, a in changes)))
print("  K_before + 1/2 minus the curve: %.3f to %.3f" % (min(res_changes), max(res_changes)))
print("stored optima: %d, a %.2f to %.2f, K %d to %d" % (len(optima), min(o[0] for o in optima), max(o[0] for o in optima),
                                                        min(o[1] for o in optima), max(o[1] for o in optima)))
print("  K minus the curve: %.3f to %.3f" % (min(res_optima), max(res_optima)))
print("  largest residual %.3e; verdicts %s; off_atom_max in %d files, largest %.3e"
      % (max(o[2] for o in optima), sorted(set(str(o[3]) for o in optima)), len(offs), max(offs)))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
if plt is not None:
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    a0, a1 = changes[0][1], changes[-1][1]
    xs = [a0 * (a1 / a0) ** (i / 200) for i in range(201)]
    ax.loglog(xs, [law(x) for x in xs], "-", lw=1.0, color="#1F2A36")
    ax.loglog([a for _, a in changes], [kb + 0.5 for kb, _ in changes], "o", ms=2.4, color="#0072B2", mec="none")
    ax.set_xlabel("half-length $a$ of the input range (units of the noise)")
    ax.set_ylabel("number of mass points $K$")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_gauss_count.pdf"))
    print("fig_gauss_count.pdf written")
