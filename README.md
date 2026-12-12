# CS311 Individual Final Project
## DFA Synchronization: Machine-Learning Prediction and Transition-Perturbation Experiment

**Student:** Youssef Malak Halim  
**Student ID:** 24030028

## Selected research paper

Igor Podolak, Adam Roman, Marek Szykuła, and Bartosz Zieliński,  
“A Machine Learning Approach to Synchronization of Automata,”  
*Expert Systems with Applications*, Volume 97, pages 357–371, 2018.  
DOI: https://doi.org/10.1016/j.eswa.2017.12.043

## Project objective

The main implementation follows the central idea of the selected paper: represent a deterministic finite automaton (DFA) using structural features and use regression models to estimate its reset threshold, which is the length of its shortest synchronizing word.

The project also retains the student's separate transition-perturbation experiment as an additional experiment. It changes exactly one transition and measures whether synchronization status and reset threshold change.

## Main methodology implemented

1. Generate complete random DFAs over the alphabet `{a, b}` with 4–7 states.
2. Extract a compact set of structural features: number of states, alphabet size, loop fraction, input-square statistic, letter-rank statistics, and two additional descriptive indegree features.
3. Apply exact subset-state Breadth-First Search (BFS) to find a shortest reset word. The length of this word is the reset-threshold target.
4. Exclude non-synchronizing DFAs from regression training because they do not have a reset-threshold value.
5. Train three regression models used in the paper: Lasso, Elastic Net, and Bayesian Ridge.
6. Evaluate predictions on a held-out test set using MAE, RMSE, and R-squared.
7. As a separate extension, redirect one transition in each generated DFA and compare synchronization status and reset thresholds before and after the change.

## Important simplifications and differences from the paper

This is an independent educational implementation of the paper's central feature-based regression idea, not a full reproduction.

- The paper reports 12,423,446 automata; this project generates 1,500.
- The paper uses a larger and more specialized collection of automata features; this implementation uses a compact subset.
- The implementation trains Lasso, Elastic Net, and Bayesian Ridge. It does not implement the paper's Highway neural networks.
- The implementation uses a single 80/20 train/test split. The Lasso and Elastic Net estimators use 5-fold cross-validation to select regularization settings.
- The additional one-transition perturbation experiment is the student's separate extension; it is not presented as the paper's proposed machine-learning method.

## Requirements

Python 3.10 or newer is recommended.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the program

```bash
python Youssef_Malak_CS311_Integrated.py
```

The program generates:

- `DFA_Integrated_Dataset.csv`
- `DFA_ML_Model_Results.csv`
- `DFA_ML_Predictions.png`
- `DFA_Perturbation_Impact.png`
- `DFA_Threshold_Change.png`
- `DFA_Mean_Reset_Threshold.png`

## Run test cases

```bash
python -m unittest test_dfa_project.py -v
```

Tests include:
- a DFA reset by one input symbol;
- a non-synchronizing DFA;
- a DFA whose shortest reset word has length two;
- verification that a perturbation changes exactly one transition;
- verification that structural features are extracted.

## Reproducibility

The random seed is fixed at `24030028`. Running the program again with the same Python and dependency versions reproduces the generated random sequence and experiment.

## References

Podolak, I., Roman, A., Szykuła, M., & Zieliński, B. (2018). A Machine Learning Approach to Synchronization of Automata. *Expert Systems with Applications*, 97, 357–371. https://doi.org/10.1016/j.eswa.2017.12.043
