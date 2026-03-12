# CityU-DS479-TeamProject

This repository contains work for City University of Seattle's Data Mining / Machine Learning (`DS479`) team project:
`Comparative Machine Learning Approaches for Handwritten Letter Classification`.

## Project Goal

Build a reproducible R workflow that compares several supervised classifiers on the UCI Letter Recognition dataset, where the target is the handwritten letter class (`A` through `Z`) and the predictors are the dataset's numeric image-derived features.

Models included:

- k-Nearest Neighbors (`k-NN`)
- Naive Bayes
- Decision Tree
- Support Vector Machine (`SVM`)
- Artificial Neural Network (`ANN`)

## Repository Structure

- `analysis/letter_recognition_workflow.R`:
  end-to-end analysis script for data download, preprocessing, tuning, evaluation, and result export
- `scripts/install_packages.R`:
  installs the R packages required by the analysis
- `data/raw/`:
  created automatically for the downloaded UCI dataset cache
- `results/`:
  created automatically for comparison tables, confusion matrices, and text summary output

## How To Run

1. Install R on your machine if it is not already installed.
2. From the repository root, install required packages:

```r
source("scripts/install_packages.R")
```

3. Run the analysis:

```r
source("analysis/letter_recognition_workflow.R")
```

If you prefer the command line and `Rscript` is on your `PATH`, you can also run:

```powershell
Rscript scripts/install_packages.R
Rscript analysis/letter_recognition_workflow.R
```

## Workflow Summary

The analysis script does the following:

1. Downloads the UCI Letter Recognition dataset if it is not already cached locally.
2. Applies a fixed random seed for reproducibility.
3. Splits the data into `70%` training and `30%` test sets.
4. Scales features for `k-NN`, `SVM`, and `ANN`, while leaving preprocessing minimal for Naive Bayes and Decision Tree.
5. Uses `5-fold` cross-validation on the training set to tune each model.
6. Evaluates each final model on the untouched test set with accuracy and confusion matrices.
7. Captures per-model training time and training warnings.
8. Writes a comparison table and a short text summary to `results/`.

## Expected Outputs

After a successful run, the script writes:

- `results/model_comparison.csv`
- `results/project_summary.txt`
- `results/training_warnings.txt`
- `results/confusion_matrices/*.csv`
