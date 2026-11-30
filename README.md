# Simulating adiabatic quantum computing — number partitioning

ACIT4321 Quantum Information Technology, project assignment (autumn 2026).

The system is evolved from the ground state of `H_i = -Σ X_k` to the ground state of
`H_f = (C·I - 2 Σ s_k Z_k)^2` using `H(t) = (1-s)H_i + s H_f` with
`s(t) = (1 - cos(πt/T))/2`. Measuring the final state gives the optimal
partition of the set `S`.

## Contents

```
src/
  aqc.py              library: operators, propagator, spectra, symmetric sector
  run_experiments.py  produces every figure, table and number in the report
tests/test_aqc.py     correctness checks (pytest)
requirements.txt      Python packages needed
```

## Reproduce

Run these commands from the folder that contains this README:

```bash
pip install -r requirements.txt
python -m pytest -q                 # tests (~2 s)
python src/run_experiments.py       # figures + numbers (~3 min)
```

The script creates a `results/` folder with the figures (`results/figures/*.pdf`),
all numbers in `results/results.json`, and the LaTeX tables and macros used in the report.
