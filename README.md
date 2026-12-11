# How many firing rates should a neuron use? Code, outputs and registration log

Code, outputs and the dated registration log for the paper *How many firing rates should a neuron use? Infomax staircases for a
given stimulus distribution and a test in the auditory nerve* by I Made Tristan Hope Firdaus (2026). The paper and its supplementary
material are posted at https://doi.org/10.5281/zenodo.25083494.

The paper studies a sensory neuron whose spike count in a window is Poisson, with a mean between its spontaneous count and that count
plus a peak count. It proves that the most informative tuning curve for a given stimulus distribution is a staircase whose steps sit at
quantiles of the stimulus distribution (Proposition 1). It also proves that the number of steps grows at least like 1/40 times the
two-thirds power of the peak count (Theorem 2); two of its steps, sharpened with interval arithmetic, raise the constant to 0.056
(Appendix A). It states a conjectured law for the exact number of steps, with predictions written
before they were computed. It then reports registered tests of the shape of rate-level functions and of the number of distinct rates
in gerbil auditory-nerve fibres.

## Where to find what

| folder | what it holds |
|---|---|
| `theory-checks/` | interval-arithmetic and numerical checks of the constants of Theorem 2 (`q1906`, `q1907`, `q1908`, `q1921`), of the finiteness proof for Conway-Maxwell-Poisson counts in Appendix B (`q1945`), of the extension to a spontaneous count in Appendix A.8 (`q1958`), and of the direction of asymmetry of the fitted curves (`q1960`) |
| `count-law/` | the walk that locates count changes (`q1899`) and the states on both sides of them (`q1910`) |
| `gaussian-counts/` | the computed counts of the Gaussian channel used by the count law (section "Computed counts of the Gaussian channel" of the Supplementary Material): the 138 count changes (`count_changes.csv`), 2668 stored optima (`stored-optima/`), and `check_gaussian_counts.py`, which prints every number of that section and draws its figure |
| `proved-counts/` | the computer-assisted proof of a count (`q470_support_certificate.py`, `q481_tail_lemma.py`), the logs of every run, and the states they read |
| `an-tests/` | the registered tests on auditory-nerve fibres and their outputs: shape (`q1925`, `q1932`, `q1935`, `q1957`), distinct rates (`q1926`, `q1930`, `q1937`, `q1939`, `q1950`, `q1953`, `q1956`), drift (`q1929`), variability of counts (`q1936`, `q1949`), synthetic controls (`q1941`), tables (`q1942`), and the earlier analyses the paper cites |
| `registration-log/` | the public copy of the registration log, and `timestamps/` with the files that date it |
| `checks/` | the figure scripts with the data each figure plots (`figures/`), and the list of files with their hashes (`MANIFEST.json`, `FILES.md`) |

Each test script prints its decision as its last line, starting with `VERDICT`. Its output file (`*_out.txt`, and `*_rows.json` with
one row per fibre) is the one the paper and the log quote. A script run with `--registration-run` runs only the synthetic controls
that were run before the recorded fibres were analysed. In `an-tests/`, `proved-counts/` and `theory-checks/` these output files sit
in a subfolder `paper_neuron/`, the relative path at which the scripts read and write them.

## Checking the controls

Each registered test can be run with its synthetic controls only. The table gives the command and the
last line it printed on a copy of this repository. The controls need no recordings; a few read the stored outputs of an
earlier test, which are included.

| script | command (run in its folder) | last line printed |
|---|---|---|
| `an-tests/q1912_capacity_loss_a1.py` | `python q1912_capacity_loss_a1.py --registration-run` | VERDICT q1912 registration run: CONTROLS PASS |
| `an-tests/q1913_capacity_loss_a1_v2.py` | `python q1913_capacity_loss_a1_v2.py --registration-run` | VERDICT q1913 registration run: CONTROLS PASS |
| `an-tests/q1917_capacity_loss_anf.py` | `python q1917_capacity_loss_anf.py --registration-run` | VERDICT q1917 registration run: CONTROLS PASS |
| `an-tests/q1919_route_e_dt.py` | `python q1919_route_e_dt.py --registration-run` | VERDICT q1919 registration run: CONTROLS PASS |
| `an-tests/q1922_map_vs_weights_a1.py` | `python q1922_map_vs_weights_a1.py --registration-run` | VERDICT q1922 registration run: CONTROLS PASS |
| `an-tests/q1925_rlf_shape.py` | `python q1925_rlf_shape.py --registration-run` | VERDICT q1925 registration run: CONTROLS PASS |
| `an-tests/q1926_ph_steps.py` | `python q1926_ph_steps.py --registration-run` | VERDICT q1926 registration run: CONTROLS PASS |
| `an-tests/q1929_ph_drift.py` | `python q1929_ph_drift.py --registration-run` | VERDICT q1929 registration run: CONTROLS PASS |
| `an-tests/q1930_ph_steps_75ms.py` | `python q1930_ph_steps_75ms.py --registration-run` | VERDICT q1930 registration run: CONTROLS PASS |
| `an-tests/q1932_hl1_replication.py` | `python q1932_hl1_replication.py --registration-run` | VERDICT q1932 registration run: CONTROLS PASS |
| `an-tests/q1933_graded_cost.py` | `python q1933_graded_cost.py --registration-run` | VERDICT q1933 registration run: CONTROLS PASS |
| `an-tests/q1935_rlf_sqrt_shape.py` | `python q1935_rlf_sqrt_shape.py --registration-run` | its controls take longer than 30 minutes; the run of this table was stopped at 30 minutes, after its input files had been found |
| `an-tests/q1935_rlf_sqrt_shape_v1.py` | `python q1935_rlf_sqrt_shape_v1.py --registration-run` | VERDICT q1935 registration run: CONTROLS FAIL; archived first version, superseded by q1935_rlf_sqrt_shape.py; its controls failed |
| `an-tests/q1936_ph_fano.py` | `python q1936_ph_fano.py --registration-run` | VERDICT q1936 registration run: CONTROLS PASS |
| `an-tests/q1937_ph_steps_binomial.py` | `python q1937_ph_steps_binomial.py --registration-run` | VERDICT q1937 registration run: CONTROLS PASS |
| `an-tests/q1939_ph_steps_compoisson.py` | `python q1939_ph_steps_compoisson.py --registration-run` | VERDICT q1939 registration run: CONTROLS PASS |
| `an-tests/q1941_graded_ctrl_matched.py` | `python q1941_graded_ctrl_matched.py --registration-run` | VERDICT q1941 registration run: CONTROLS PASS |
| `an-tests/q1950_ph_steps_ratefano.py` | `python q1950_ph_steps_ratefano.py --registration-run` | needs the DANDI recordings: rebuild data_ext/dandi001262/census.json with q1895 first |
| `an-tests/q1952_ph_steps_hull.py` | `python q1952_ph_steps_hull.py --registration-run` | VERDICT q1952 registration run: CONTROLS FAIL; its controls failed, so this test was never registered or run on the fibres |
| `an-tests/q1953_ph_steps_lik.py` | `python q1953_ph_steps_lik.py --registration-run` | VERDICT q1953 registration run: CONTROLS PASS |
| `an-tests/q1956_ph_steps_lik_hull.py` | `python q1956_ph_steps_lik_hull.py --registration-run` | VERDICT q1956 registration run: CONTROLS PASS |
| `an-tests/q1957_rlf_shape_asym.py` | `python q1957_rlf_shape_asym.py --registration-run` | VERDICT q1957 registration run: CONTROLS PASS |
| `theory-checks/paper_neuron/q1958_thmlam_checks.py` | `python q1958_thmlam_checks.py` | VERDICT q1958 checks: FAIL; a numerical check of the proof, not a test; its own verdict is FAIL by its solver-residual check |

## Figures

`checks/figures/` holds the script of each figure of the paper (`fig_schematic.py` for Figure 1, `fig_rlf.py` for Figure 2, `fig_dk.py`
for Figure 3, and `make_figs2.py` for the figures of the Supplementary Material) and, as JSON, every value each figure plots. The scripts expect
the folder layout of the original project: the stored outputs they read are those of `an-tests/` and `count-law/`, and their paths
in the original project are listed in `checks/MANIFEST.json`.

## Data

The recordings are the public dataset 001262 of the DANDI archive (https://dandiarchive.org/dandiset/001262), described by Heeringa
(Sci. Data 11:411, 2024). Its published version 0.241205.0959 (doi:10.48324/dandi.001262/0.241205.0959) carries the license
CC0-1.0 and open access. The recordings are not copied here. To rebuild the files the tests read, run from `an-tests/`:

    python q1895_dandi001262_census.py     # spike counts per trial for every recording, written to data_ext/dandi001262/census.json
    python q1931_subject_ages.py           # ages of the animals, written to data_ext/dandi001262/subject_ages.json

The second script reads `data_ext/dandi001262/assets.json`, which the first one writes. Several scripts import helpers from
`an-tests/` (for example `support_exact.py`); run them from that folder or put it on `PYTHONPATH`.

## Proved count

At peak count A = 412.42711264916346 the optimal input has exactly 24 mass points. To check it, run from `proved-counts/`:

    RBOX=1e-26 python q470_support_certificate.py 192 8 state_412.427112649163.json > A25.log
    RBOX=1e-26 python q481_tail_lemma.py state_412.427112649163.json 192 A25.log

Both last lines must read `VERDICT: PASS`. The logs of the runs reported in the log are `lawcert_A25_lo.log` and
`lawcert_A25_lo_tail.log`. The other logs record the runs at the lower ends of the 47th and 67th steps. They did not prove those
counts for the channel with an unbounded count, as the registration log describes.

## Registration log and time stamps

`registration-log/registration_log.md` is the public copy of the log in which every test and prediction was written before its data
were analysed or its value was computed. Entries from 14 October 2026 on are dated by an independent authority. The manifests in
`registration-log/timestamps/` give the length and hash of the log at each stamp, and the README there explains how to check a stamp
with OpenSSL and with the OpenTimestamps client.

## Changes in this copy

`checks/FILES.md` lists every file that differs from the file written by the computation: comments removed from Python sources,
absolute local folder names removed, and a few notes replaced. Each entry gives both hashes. `checks/MANIFEST.json` gives, for
every file outside `registration-log/` and `gaussian-counts/`, its source, the hash of the copy here and the hash of the source file. The
files of `gaussian-counts/` are checked by `check_gaussian_counts.py` in that folder.

## License

MIT, as in `LICENSE` at the top of the repository.
