# Simulation: preliminary results for the MIT THINK proposal

Tests the statistics of the measurement method before the device exists.
All particle values are assumptions (see `config.py`), so these results show
how the estimators behave, not how the real camera performs.

## Run it (about 1 minute)
```
cd ~/Projects/think-road-plastic
source .venv/bin/activate
cd sim
python run_all.py
```
Figures and `results.json` are written to `../results/`.

## Files
- `config.py`: every design decision and assumed value, in one place
- `particles.py`: makes simulated particles and samples with known answers
- `quantify.py`: plain counting, corrected counting, the whole-sample model, conformal error bars
- `run_all.py`: runs the three experiments and saves the figures

## Experiments
1. **Counting bias**: lab and field differ only in particle mix (3 difficulty levels, 2 classifiers)
2. **Weathering**: field paint glows weaker; tests lab-calibrated vs SEM-calibrated vs augmented methods
3. **SEM sample size**: error vs number of SEM-verified field particles
