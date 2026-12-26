# Simulation: preliminary results for the MIT THINK proposal

Testing the statistics of the measurement to see if the device can exist and the mathematical foundations work. 
All particle values are assumptions, so the results reflect how estimators behave and not how the real camera performs. 
The assumptions are available in 'config.py'. 

## Run it (about 1 minute)
```
cd ~/Projects/think-road-plastic
source .venv/bin/activate
cd sim
python run_all.py
```
Figures and `results.json` are written to `../results/`.

## Files
- `config.py`: design decisions and assumed values
- `particles.py`: makes simulated particles and samples with known answers
- `quantify.py`: plain counting, corrected counting, the whole-sample model, conformal error bars
- `run_all.py`: runs the three experiments and saves the figures

## Experiments
1. **Counting bias**: lab and field differ only in particle mix (3 difficulty levels, 2 classifiers)
2. **Weathering**: field paint glows weaker; tests lab-calibrated vs SEM-calibrated vs augmented methods
3. **SEM sample size**: error vs number of SEM-verified field particles
