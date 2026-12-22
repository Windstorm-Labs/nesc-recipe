# Paper 15: 𝒩_esc Recipe — Reproduction Code

**The 𝒩_esc Recipe: A Cross-Regime Observation of Bekenstein-Bound Saturation from the Static Escrow Construction |*U*|/*T***

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20145105-blue)](https://doi.org/10.5281/zenodo.20145105)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green)](https://opensource.org/licenses/MIT)
[![License: CC BY 4.0](https://img.shields.io/badge/Data-CC_BY_4.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![Track: Entropic Bounds](https://img.shields.io/badge/Track-2_·_Entropic_Bounds-8b5cf6)](https://windstorminstitute.org/#track2)

> **Track 2 of the Windstorm Institute — Entropic Bounds in Analog Systems.** `paper15_tables.py` reproduces Paper 15's Tables 1, 2 and 4. The other two scripts are the Paper 13 modular-Hamiltonian (Δ*K*) lattice machinery (two-mass and single-mass-in-A protocols), provided for the cross-dimensional comparison context referenced in §4.3; they do **not** reproduce Paper 15's tables. The driver for Table 3 is not included here.

---

## Published paper

- **[Windstorm-Institute/nesc-recipe](https://github.com/Windstorm-Institute/nesc-recipe)** — paper PDF, LaTeX source
- **Website article:** [windstorminstitute.org/articles/nesc-recipe.html](https://windstorminstitute.org/articles/nesc-recipe.html)
- **Zenodo:** [10.5281/zenodo.20145105](https://doi.org/10.5281/zenodo.20145105)

## Contents

```
experiments/
├── paper15_tables.py        Reproduces Paper 15's Tables 1, 2 and 4 (§4.3) to
│                            within one unit in the last printed digit. Written
│                            after the paper from §4.3 and Appendix A. Table 3
│                            is not covered. CPU only, numpy + scipy.
├── lattice_1d_modular.py    Paper 13 1+1D modular-Hamiltonian (ΔK) library.
│                            Defines run_two_mass and run_single_mass_in_A
│                            (import them; the file has no CLI __main__).
│                            Computes ΔK vs 2π·m·d1 and relative-entropy
│                            positivity; it does NOT reproduce Paper 15's
│                            Tables 1–4.
└── lattice_3d_modular.py    Paper 13 3+1D GPU ΔK scan, provided for the
                             cross-dimensional comparison context of §4.3.
                             Not used to generate any Paper 15 table.
```

## Quick start

```bash
git clone https://github.com/Windstorm-Labs/nesc-recipe
cd nesc-recipe
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib torch   # torch is only for the 3+1D scan

# Paper 15, Tables 1, 2 and 4 (or name one: paper15_tables.py 1)
python experiments/paper15_tables.py

# 1+1D ΔK library (Paper 13 methodology) — no CLI driver; import the functions:
#   python -c "from experiments.lattice_1d_modular import run_single_mass_in_A; print(run_single_mass_in_A(200,40,1.0))"

# 3+1D companion ΔK scan (Paper 13; cross-dimensional context)
python experiments/lattice_3d_modular.py
```

The two `lattice_*_modular.py` scripts construct the free scalar Hamiltonian on a 1+1D or 3+1D lattice and compute the change in the Williamson modular-Hamiltonian expectation Δ⟨*K*<sub>A</sub>⟩ against the Bisognano–Wichmann asymptote 2π·*m*·*d*<sub>1</sub>, with relative-entropy-positivity (V1) and modal-vs-original (V2) validations. This is the Paper 13 Δ*K* machinery; the Δ*S*<sub>EE</sub>-vs-bound, boost-moment, and Compton-wavepacket computations behind Paper 15's Tables 1–4 are **not** in these two scripts; Tables 1, 2 and 4 are in `paper15_tables.py`.

## What these scripts actually compute

- **Δ*K* (lattice modular Hamiltonian) vs the BW asymptote 2π·*m*·*d*<sub>1</sub>.** In the small-*d*<sub>1</sub> window the ratio is only ≈ 0.02–0.05 (the partial-survival prefactor of order 1/30 documented in [Paper 13](https://github.com/Windstorm-Labs/lattice-qft-test)); the lattice modular Hamiltonian does **not** reproduce the boost generator. Paper 15's Table 3 is a separate *boost-generator moment-concentration* check (Step 3), not this comparison, and is not produced by these scripts.
- `paper15_tables.py` computes the Compton-wavepacket Δ*S*<sub>EE</sub>-vs-bound results (Table 1, max 5.4% saturation), the mass-perturbation results (Table 2) and the moment-positivity table (Table 4, 0.98–0.999). The driver for Table 3 is not shipped in this repo.

Theorem 1 (the Escrow form of the Casini–BW inequality on Δ*S*<sub>EE</sub>, §4.2 of the paper) is conditional on (a) the Bisognano–Wichmann theorem, (b) Casini's bound, and (c) the moment-positivity assumption. Of these, only the moment-positivity assumption and the boost-generator moment concentration are checked on the lattice; the BW identification of the modular Hamiltonian with the boost generator is **not** reproduced by the lattice at these sizes and is taken from the continuum theorem.

## Hardware

- **Hardware:** Current-generation Nvidia GPU (32 GB VRAM, CUDA), Intel Core Ultra 9 285K, 256 GB RAM
- **Note:** GPU is *optional* for these scripts; CPU is sufficient. GPU acceleration becomes useful for the larger lattice-survey sweeps documented in [Paper 13's Labs repo](https://github.com/Windstorm-Labs/lattice-qft-test).

## Why this code lives in three repos

The same canonical lattice scripts back three related papers:
- [Paper 13](https://github.com/Windstorm-Labs/lattice-qft-test) — the standalone lattice paper that first reported the modular-Hamiltonian content (and the retracted 1/30 prefactor)
- [Paper 14](https://github.com/Windstorm-Labs/escrow-spacetime) — the translation paper that placed the lattice content inside the FGHMV theoretical framework
- [Paper 15](https://github.com/Windstorm-Labs/nesc-recipe) — this paper, formalizing 𝒩<sub>esc</sub> as a cross-regime function

Each repo ships the canonical scripts directly so reproduction doesn't require navigating cross-repo dependencies.

## In the Series

### Track 2 — Entropic Bounds in Analog Systems · 7 papers (Papers 10–16)

| # | Paper | DOI | Labs mirror |
|---|---|---|---|
| 10 | [Phonon Extraction Bound (BEC Analog Gravity)](https://github.com/Windstorm-Institute/phonon-extraction-bound) | [10.5281/zenodo.20014390](https://doi.org/10.5281/zenodo.20014390) | [Labs](https://github.com/Windstorm-Labs/phonon-extraction-bound) |
| 11 | [Gravitational Entropy Escrow](https://github.com/Windstorm-Institute/gravitational-entropy-escrow) *(framework paper)* | [10.5281/zenodo.20031931](https://doi.org/10.5281/zenodo.20031931) | [Labs](https://github.com/Windstorm-Labs/gravitational-entropy-escrow) |
| 12 | [C8 Clarification Note](https://github.com/Windstorm-Institute/c8-clarification-note) | [10.5281/zenodo.20041991](https://doi.org/10.5281/zenodo.20041991) | [Labs](https://github.com/Windstorm-Labs/c8-clarification-note) |
| 13 | [Lattice QFT Test of the Static Escrow Postulate](https://github.com/Windstorm-Institute/lattice-qft-test) | [10.5281/zenodo.20057537](https://doi.org/10.5281/zenodo.20057537) | [Labs](https://github.com/Windstorm-Labs/lattice-qft-test) |
| 14 | [Spacetime as Escrow Bookkeeping](https://github.com/Windstorm-Institute/escrow-spacetime) | [10.5281/zenodo.20126090](https://doi.org/10.5281/zenodo.20126090) | [Labs](https://github.com/Windstorm-Labs/escrow-spacetime) |
| 15 | [The 𝒩<sub>esc</sub> Recipe](https://github.com/Windstorm-Institute/nesc-recipe) *(this paper)* | [10.5281/zenodo.20145105](https://doi.org/10.5281/zenodo.20145105) | [Labs](https://github.com/Windstorm-Labs/nesc-recipe) |
| 16 | [The Compton Corollary](https://github.com/Windstorm-Institute/compton-corollary) | [10.5281/zenodo.20163450](https://doi.org/10.5281/zenodo.20163450) | [Labs](https://github.com/Windstorm-Labs/compton-corollary) |

---

## License

Code: MIT · Data/figures: CC BY 4.0 · Paper text: CC BY 4.0 (see [Windstorm-Institute/nesc-recipe](https://github.com/Windstorm-Institute/nesc-recipe) for the paper)
