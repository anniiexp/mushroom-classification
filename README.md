# Predicting Mushroom Edibility with Logistic Regression and SVMs

**MAT 422 Final Project · Annie Payne**

This project uses machine learning to predict whether a mushroom is **edible or poisonous** from its physical traits, such as odor, gill size and spore-print color. It compares **logistic regression** and **support vector machines (SVMs)** against a simple baseline on the [UCI Mushroom dataset](https://archive.ics.uci.edu/dataset/73/mushroom), and tests what happens when the most important trait, odor, is removed.

> ⚠️ **Do not use this to decide whether to eat a real mushroom.** The dataset covers only 23 species from a single field guide.

## Research questions

1. **Accuracy:** How well can logistic regression and an SVM classify mushrooms using all features?
2. **Model comparison:** Which model performs better, and how do both compare to a baseline?
3. **Feature importance:** Which traits best predict whether a mushroom is poisonous?
4. **Odor ablation:** How much worse do the models get without odor, and which features take over?

## Key results

| Model | Test accuracy (all features) | Test accuracy (no odor) | Poisonous recall |
| --- | --- | --- | --- |
| Baseline (always "edible") | 51.8% | 51.8% | 0% |
| Logistic regression | 100% | 100% | 100% |
| Linear SVM | 100% | 100% | 100% |
| RBF SVM | 100% | 100% | 100% |

- **Odor is the most important trait.** Odor alone classifies 98.5% of mushrooms correctly.
- **Removing odor did not lower accuracy.** The models shifted to gill size, gill color, stalk root and spore-print color instead, and still scored 100%.
- **The models only differ with small training sets.** With 100 training mushrooms, the linear models average about 97% and the RBF SVM about 95%.
- **Logistic regression is the best overall choice:** it is just as accurate, trains about 10× faster than the RBF SVM, and its coefficients are easy to interpret.

![Odor vs. class](results/fig2_odor.png)

![Learning curves](results/fig7_learning_curves.png)

## Dataset

- **Source:** [UCI Machine Learning Repository: Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom) (DOI: [10.24432/C5959T](https://doi.org/10.24432/C5959T)), CC BY 4.0
- **Size:** 8,124 mushrooms, 22 categorical traits
- **Classes:** 4,208 edible (51.8%), 3,916 poisonous (48.2%)
- **Missing values:** 2,480 missing `stalk-root` values, kept as their own "missing" category

## Methods

1. **Clean:** convert letter codes to readable names, drop the constant `veil-type` column, and keep missing `stalk-root` values as a category.
2. **Split:** 70% training / 30% test, stratified, random seed 42.
3. **Encode:** one-hot encoding (116 binary columns).
4. **Tune:** 5-fold cross-validation grid search on the training set only, scored by F1 on the poisonous class.
5. **Evaluate:** accuracy, precision, recall and F1 on the held-out test set.
6. **Analyze:** logistic regression coefficients, permutation importance, mutual information, an L1 (sparse) model, PCA and learning curves.
7. **Repeat** with odor removed, then with odor and spore-print color removed.

## Repository structure

```
├── README.md
├── requirements.txt
├── data/
│   └── agaricus-lepiota.data      # download from UCI (see below)
├── run_analysis.py                # trains models, runs experiments, saves results
├── make_figures.py                # draws the figures from saved results
└── results/
    ├── results.json               # all numbers reported in the paper
    ├── fig1_pipeline.png ... fig7_learning_curves.png
    ├── lr_coef_with_odor.csv      # logistic regression coefficients (Figure 5)
    ├── lr_coef_without_odor.csv
    ├── pca.csv                    # 2-D PCA coordinates (Figure 4)
    └── mushroom_decoded.csv       # dataset with readable category names
```

## How to run

**1. Install the requirements** (Python 3.10 or newer):

```bash
pip install -r requirements.txt
```

**2. Download the data.** Get `agaricus-lepiota.data` from the [UCI page](https://archive.ics.uci.edu/dataset/73/mushroom) and put it in the `data/` folder.

**3. Run the analysis** (takes about 3 minutes):

```bash
mkdir -p results
python run_analysis.py data/agaricus-lepiota.data results/
```

**4. Make the figures:**

```bash
python make_figures.py results/
```

All random seeds are fixed, so you should get exactly the numbers reported above.

## References

- Lincoff, G. H. (1981). *The Audubon Society Field Guide to North American Mushrooms*. Knopf.
- Duch, W., Adamczak, R., & Grabczewski, K. (1997). Extraction of crisp logical rules using constrained backpropagation networks. *ICNN'97*, 2384–2389.
- Wagner, D., Heider, D., & Hattab, G. (2021). Mushroom data creation, curation, and simulation to support classification tasks. *Scientific Reports, 11*, 8134.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR, 12*, 2825–2830.

## Author

Annie Payne, MAT 422, Fall 2026
