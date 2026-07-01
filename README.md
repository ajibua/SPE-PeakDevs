# Physics-Informed Machine Learning for Hydrocarbon Exploration

## SPE DSEATS Africa Region - Datathon 2026 | Team PeakDevs

This repository contains the data science workflow, model training, and predictions developed by team **PeakDevs** for the **SPE Data Science and Engineering Analytics Technical Section (DSEATS) Africa Datathon 2026**.

The goal of this challenge is to build a machine learning model that accurately predicts the presence of oil in unexplored areas using geological and geophysical features, comparing a purely data-driven approach against a **Physics-Informed Machine Learning (PIML)** workflow.

---

## Project Overview

Hydrocarbon exploration is a high-risk, high-cost endeavor. Machine learning models offer significant predictive power, but purely data-driven models can output physically impossible predictions (e.g., predicting oil presence in a seal rock or in a reservoir without a trapping mechanism).

This project is divided into two distinct parts:

1. **Part 1 (Purely Data-Driven):** Standard machine learning workflow utilizing missing value imputation, one-hot encoding, and ensemble models (Random Forest, HistGradientBoosting) trained on raw training data.
2. **Part 2 (Physics-Informed):** A domain-guided workflow where oil and gas physics are used to detect and correct geological anomalies and inconsistencies in the training set before modeling.

---

## The Subsurface Physics & Anomalies Corrected (Part 2)

In Part 2, team **PeakDevs** applied reservoir engineering and petrophysical principles to correct **three critical anomalies** in the dataset:

### 1. Trap Type vs. Oil Presence (Hydrocarbon Trapping Mechanism)

- **Subsurface Physics:** Conventional hydrocarbon accumulation requires a structural or stratigraphic trap (e.g., Anticline, Dome, or Fault) to prevent oil from migrating upward. An area with oil present (`Oil_Presence` = 1) must have a trapping mechanism. If `Trap_Type` is missing (`NaN`) but oil is present, this is a geological contradiction.
- **Correction:** We trained a Random Forest classifier on valid trap records to impute the missing `Trap_Type` specifically for oil-bearing reservoirs, predicting their active structural traps. Non-oil records with missing traps were imputed as `'None'`.

### 2. Shale-Lithology seal properties

- **Subsurface Physics:** Shale is a fine-grained sedimentary rock with extremely low porosity and permeability. It acts as a source or seal rock, not a reservoir rock. Thus, conventional oil reservoirs cannot exist in Shale (i.e., `Rock_Type` == `'Shale'` and `Oil_Presence` == 1 is an anomaly).
- **Correction:**
  - Anomalous Shale rows with oil presence were corrected to **Sandstone** (a primary reservoir rock).
  - Seal properties were physically enforced on all Shale records by resetting their permeability to a very low range (0.01 to 0.1 mD) and porosity to a low range (0.5% to 4.0%).

### 3. Porosity-Permeability Range Contradiction

- **Subsurface Physics:** Porosity (storage space) and Permeability (fluid flow capacity) are coupled. According to petrophysical principles (e.g., the Kozeny-Carman equation), very low porosity (< 2%) cannot support high permeability (> 10 mD) due to the lack of interconnected pore space.
- **Correction:** Permeabilities for records with low porosity (< 2%) but high permeability (> 10 mD) were corrected to a realistic range of 0.1 to 1.0 mD.

---

## Dataset Description

The dataset contains 5,000 samples (3,000 train, 2,000 test) representing varying geological and seismic properties:

- `Rock_Type`: Sandstone, Limestone, or Shale.
- `Porosity (%)`: Void space in the rock (0% to 30%).
- `Permeability (mD)`: Ease of fluid flow (1 to 1000 mD).
- `Trap_Type`: Anticline, Dome, Fault, or None.
- `Seismic_Score`: Geophysical likelihood of reservoirs (0 to 1).
- `Proximity_to_Oil_Field (km)`: Distance to nearest known field (0 to 5 km).
- `Estimated_Reservoir_Depth (m)`: Depth of rock layer (500 to 5000m).
- `Oil_Presence` (Target): 1 = Oil Found, 0 = No Oil.

---

## Machine Learning Modeling & Results

We evaluated **HistGradientBoosting** and **RandomForest** classifiers using 5-Fold Stratified Cross-Validation on the physics-corrected dataset.

### Cross-Validation Metrics (Part 2)

| Model                    |    CV Accuracy     |    CV F1-Score     |    CV Precision    |     CV Recall      |
| :----------------------- | :----------------: | :----------------: | :----------------: | :----------------: |
| **Random Forest**        | **83.57% ± 0.70%** | **68.77% ± 1.85%** | **72.86% ± 2.34%** | **65.30% ± 3.83%** |
| **HistGradientBoosting** |   83.07% ± 1.01%   |   68.48% ± 1.74%   |   70.97% ± 2.78%   |   66.26% ± 2.38%   |

- **Final Model choice:** Random Forest was chosen for final test set predictions because of its higher accuracy, precision, and robustness.
- **Physical Validation:** We verified that 100% of Shale records in the test set were predicted with `0` oil presence, confirming the model honors subsurface physical constraints.

---

## Repository Structure

```bash
├── SPE.ipynb
├── requirements.txt
├── PeakDevs_Prediction_Part1.csv
├── PeakDevs_Prediction_Part2.csv
├── plot1.png
├── plot2.png
├── plot3.png
└── README.md
```

---

## How to Run the Project

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone https://github.com/yourusername/spe-datathon-2026.git
   cd spe-datathon-2026
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run the Jupyter notebook:
   ```bash
   jupyter notebook SPE.ipynb
   ```

---
