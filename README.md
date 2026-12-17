# A lower bound for the smallest eigenvalue of the Weil form on \[1/λ, λ]

Code, data and write-up for a lower bound on ε, the smallest eigenvalue of the Weil quadratic form restricted to the window \[1/λ, λ] studied by Connes, Consani and Moscovici. Notation: h = log λ, c = 2πλ², R = 2c.

* **Theorem F (unconditional, model zero set).** With the zeta zeros replaced by the half-Gram fence (the zeros of cos θ(t)), for every λ ≥ 3:
ln ε ≥ −2c − 4C₁ − 8π + ln(2h/7.7), with C₁ = 7 log c + 8 log h + 60.
* **Transfer to the zeta zeros (conditional).** Assuming RH and a separation condition up to height exp(λ^(1+o(1))): ln ε ≥ −2c − O(c^(1/2+o(1))).
* **Numerics.** The bound implied by the actual zeros is −2c − 6.5 at λ = 7 and −2c − 0.5 at λ = 33.

The full statement, proofs and numerical study are in [`paper/theorem\_F.pdf`](paper/theorem_F.pdf).

## Author and how this work was made

Juan Oviedo Briones, independent researcher, Lakewood Ranch, Florida (Juanoviedo123@yahoo.com).

This work was developed with extensive help from an AI system (Anthropic's Claude), which carried out the computations and drafted proofs under the author's direction. The proofs have been checked by several rounds of AI review, but not yet by a human expert. Corrections are very welcome.

## Setup

Requirements: Python 3.10 or later with `numpy`, `scipy`, `mpmath` and `python-flint` (see `requirements.txt`); a C compiler with OpenMP; the MPFR and GMP libraries (for `eigenvalue/gsum.c` only).

```
pip install -r requirements.txt
./setup.sh
```

`setup.sh` unpacks the zero list next to the scripts that read it and compiles the C helpers. Run each script from its own folder.

## What reproduces what

### `fence/`: Theorem F (Sections 1 to 7, Appendices A and B)

|Command|Reproduces|
|-|-|
|`python3 bounds6.py`|Appendix B constants: C₁ envelope 7 log c + 8 log h + 60, minimum margin 19.88, total/log c tending to about 6|
|`python3 supinf6.py 7 0.875 30`|the fence construction and its sup/inf of log w (other λ by changing the first argument)|
|`python3 decomp.py 7 30`|the split of log Φ into T1 (model), T2, T3/T4 against their written bounds|
|`python3 runs.py 7 30`|Appendix A: forced-run lengths and the running-sum bound (P1)|
|`python3 m3.py`|the shift of the model term off the real line (M3)|
|`python3 ingham.py`|the Ingham-type Gram constant used in the sampling lemma|
|`run7\_1300.txt`|saved output of the long λ = 7 build to 1300R (minimum gap 0.541)|

`ext.py` holds the shared construction and is loaded by the other scripts.

### `zeta/`: transfer to the actual zeros (Sections 8 to 11)

|Command|Reproduces|
|-|-|
|`./rszeros 12099.8 412000 out.bin 80`|the zero list above height 12,100 (Riemann–Siegel scan; positions agree with the verified list to 1.5·10⁻⁴)|
|`python3 zeros2.py 12100 z12100.json`|the verified list below 12,100 (mpmath polish and count check; slow)|
|`python3 zbuildC.py 7 z412k.json 19`|implied bound at λ = 7: −622.3 (−2c = −615.8). `zbuild.py` is the slower reference version|
|`python3 zbuildC.py 33 z412k.json 29.5`|implied bound at λ = 33: −13,685.3 (−2c = −13,684.8); cutoff 20 gives −13,685.4. Saved logs: `run33.log`, `run33b.log`|
|`python3 hstats2.py`|hypothesis H statistics (drift, running sum, forced runs, separation)|
|`python3 lookahead2.py 5 6 7`, `python3 zbeam.py 7 19`, `python3 sepscan.py`|Section 9: greedy versus look-ahead selection|
|`python3 beamrun.py 33 29.5 200 4`|greedy and look-ahead matching error at λ = 33|
|`python3 junction.py`|Section 11: location and size of the junction spike for λ = 5 to 70 (saved in `junction.json`)|
|`python3 junction2.py`, `junction3.py`, `junction4.py`|Section 11: alternative ramp, the staircase rule, and the staircase with dodging|

### `eigenvalue/`: the true eigenvalue, computed directly

|Command|Reproduces|
|-|-|
|`python3 budget\_fast2.py <λ> <N> <zeros> <Tmax> <digits> \[degree]`|high-precision darkest eigenvector and eigenvalue; outputs `run\_l\*.json`|
|`python3 eps\_fast.py <λ> <N> <digits> <degree>`|the normalised ln ε; outputs `epsF\_l\*.json`|

Saved results are in `eigenvalue/results/`. The direct values used in the paper are λ = 3 (about −86.2), 4 (about −171.3) and 7 (about −581.0, from the N = 720 run). The λ = 5 and 6 runs are under-resolved at the sizes saved here; λ = 8 and 9 are convergence runs still moving with N.

## Data

* `data/z12100.json`: the 12,640 zeta zeros up to height 12,100, each polished with mpmath and the total count checked.
* `data/z412k.json.gz`: all 661,680 zeros up to height 412,000 (the list above, plus the C scan). Checked against the Riemann–von Mangoldt count: |S| < 1 at every zero and the windowed mean of S near 0. This is a careful numerical check, not a rigorous verification.

## Licence

Code: MIT (see `LICENSE`). Paper and data: CC BY 4.0 (see `LICENSE-paper`).

## How to cite

See `CITATION.cff`.

