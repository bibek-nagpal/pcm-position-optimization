# PCM Position Optimization

Python implementation for analyzing optimal phase change material (PCM) layer positioning in a building-envelope thermal system under Pilani climatic conditions.

The project models how PCM location and material parameters affect thermal response, then compares design configurations using generated figures and summary tables.

## Project objective

The main objective is to evaluate how the position and properties of a PCM layer influence thermal performance. The code runs numerical experiments over different design configurations and produces comparative outputs for interpretation.

## Main studies included

- Boundary-condition generation using multi-day Pilani weather data
- Baseline PCM-location study
- PCM layer-thickness study
- PCM melting-point sensitivity study
- Heat-of-fusion sensitivity study
- Indoor-temperature sensitivity study
- Summary tables and plots for comparing design alternatives

## Repository structure

```text
pcm-position-optimization/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   └── pcm_position_optimization.py
├── results/
│   ├── figures/       # representative plots
│   └── tables/        # summary CSV files
├── report/
│   └── PCM_Position_Optimization_Report.pdf
└── presentation/
    ├── PCM_Optimization_Presentation.pdf
    └── PCM_Optimization_Presentation.pptx
```

## Methods and tools

The project is implemented in Python and uses:

- `numpy` for numerical computation
- `pandas` for tabular data handling
- `matplotlib` for visualization
- Embedded weather and boundary-condition data for the thermal study

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the main script from the repository root:

```bash
python src/pcm_position_optimization.py
```

Generated files are written to `results/generated/pcm_full_study_outputs/`, which is ignored by Git. The curated outputs committed to the repository are stored under `results/figures/` and `results/tables/`.

## Example results

The repository includes representative figures from the simulation and parameter-sensitivity studies.

![Boundary Conditions](results/figures/01_boundary_conditions_4day.png)

![Baseline Resistance vs Location](results/figures/02_baseline_resistance_vs_location.png)

![Thickness Sensitivity](results/figures/04_thickness_sensitivity.png)

## Report and presentation

The final report is stored under `report/PCM_Position_Optimization_Report.pdf`. The project presentation is stored under `presentation/` in both PDF and PowerPoint formats.

## Future improvements

- Extend the model to multiple PCM layers and compare single-layer versus multi-layer configurations.
- Formulate a multi-objective optimization problem that balances thermal performance, material cost, and constructability.
- Validate the numerical results against experimental or high-fidelity simulation data.
- Couple the optimization workflow with CFD or ANSYS-based simulations for more detailed heat-transfer modelling.

## Author

Bibek Nagpal  
BITS Pilani
