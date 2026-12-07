# Comparison on the 80%

Every model family re-run with the protocol of `work_P3_aircraft` section 3, so the families can be compared fairly. Built by P3 on 7 Dec. **Not in the shared results log yet.** The teammates' own notebooks in `project/` are not changed: these are fixed copies of their model sections.

## The protocol (the same for every notebook)

1. **Data:** cleaning v1, frozen in `MLXX_NB1_MAIN.ipynb` section 1.
2. **Split:** `train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)`, as in NB1 3.10. Every choice is made on the 80% (13,583 rows), with the shared `CV` folds applied to the 80%.
3. **Threshold:** Team Plan 5.5 on the out-of-fold scores of the 80%.
4. **Test:** the chosen model is fitted on the whole 80%, and the 20% (3,396 rows, 578 fatal) is scored **once** at that threshold.

## Files

| File | What it does |
|---|---|
| `common.py` | The shared code: setup, cleaning v1 (NB1 cells pasted unchanged), `make_preprocessor()`, `evaluate()`, the split, `threshold_tuning()`, `test_scores()` and `final_scores()` |
| `compare_P1_logreg.ipynb` | P1: baselines and logistic regression (`work_P1_lead` sections 2 to 5) |
| `compare_P2_trees.ipynb` | P2: the decision tree of `decision_trees.ipynb`, fixed, plus Random Forest and Extra Trees |
| `compare_P3_hgb.ipynb` | P3: the HGB candidates of `work_P3_aircraft` section 3 (checks that it gives the same numbers) |
| `compare_P4_knn_svm_nb.ipynb` | P4: KNN, SVM and Naive Bayes (`work_P4_pilot` Part D) |
| `compare_all.ipynb` | Reads `scores/` and compares every family: table, paired bootstrap, chart, correlations for the ensembles |
| `compare_ensembles.ipynb` | Reads `scores/` and builds ensembles (averages, vote, weights, stacking), scored the same honest way and compared with the Random Forest |
| `submission_stacked.ipynb` | The stacked Random Forest + HGB + logistic regression rebuilt on 100% of `learn`, and the Kaggle file `MLXX_stack_rf_hgb_lr_v1_submission.csv` |
| `scores/` | For every chosen model, its out-of-fold scores on the 80% and its test scores, written by `final_scores()` |

## Running it

Run the four family notebooks first, in any order, then `compare_all.ipynb` and `compare_ensembles.ipynb`. They read `../project/learn.csv` and `../project/predict.csv`. Times on a 16-core laptop: P3 1 min, P1 1 min, P4 4.5 min, P2 24 min (the Random Forest and Extra Trees grids), `compare_all` a few seconds.

## Results in one line

The Random Forest is the best single model. Random Forest + HGB + logistic regression, stacked, beats it a little but consistently: honest F1 on the 80% 0.537 against 0.528, test F1 0.552 against 0.537. The details are in `compare_all.ipynb` and `compare_ensembles.ipynb`.

## Scores in `scores/`

For each model, `<model>.csv` has one row per accident: `part` (`train80` or `test20`), `fold` (which CV fold of the 80%), `fatal` and `score`. `<model>.json` has the settings and the summary numbers. Anything built on them must be chosen on the `train80` rows only, then score the `test20` rows once. The SVM scores are distances, not probabilities: use ranks (percentiles) to combine them with the others.
