# Predicting Student Dropout — DS 4021 Final Project (Group 11)

**Group members:** Anthony Zhang, Sohum Mehrotra, Hayden Willen

**Research question:** Can we accurately predict which university students are at higher risk of dropout using demographics, socioeconomic information, financial information, and early academic information? 

**Dataset:** [Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89) (UCI Machine Learning Repository): Our dataset has 4,424 undergraduate students at a Portuguese university with 36 features and no missing values.
The original three class target (Graduate / Enrolled / Dropout) was recoded to binary with **Dropout (1)** vs. **Non-Dropout (0, Graduate + Enrolled)**. The data was split into a training set, 80%, 3,539 students, and a reporting set that we held out, 20%, 885 students. The reporting set is only used in the final evaluation notebook, not used anywhere prior.


## Repository contents

### 1. Software and platform

| Item | Version |
|---|---|
| Python | 3.13 |
| Jupyter | JupyterLab and VS Code|
| pandas | 3.0 |
| numpy | 2.5 |
| scikit-learn | 1.9 |
| matplotlib | 3.11 |
| seaborn | 0.13 |
| PyTorch | 2.14 |
| Operating system | Linux and macOS |

Install the packages with:

```
pip install pandas numpy scikit-learn matplotlib seaborn torch jupyter
```

**To reproduce:** clone the repository, open any notebook in `NOTEBOOKS/`, and run all cells top to bottom. Notebooks read data from `../Data/` and write tables and figures to `../OUTPUT/`.

### 2. Map of documentation

```
group11finalproject/
├── final_report.pdf
├── README.md
├── Data/
│   ├── dropout_training.csv
│   └── dropout_reporting.csv
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb
│   ├── student1_ElasticNet_logistic_regression_and_SVM_anthonyzh.ipynb
│   ├── Student2_Ensembles_Sohum.ipynb
│   ├── student3_neural_network_willen.ipynb
│   └── final_reporting_set_evaluation.ipynb
└── OUTPUT/
    ├── eda_target_distribution.png
    ├── eda_numeric_distributions.png
    ├── eda_boxplots.png
    ├── eda_dropout_rate_binary.png
    ├── eda_dropout_rate_age_course.png
    ├── eda_semester_scatter.png
    ├── eda_correlation_matrix.png
    ├── eda_correlation_with_dropout.png
    ├── eda_macro_indicators.png
    ├── student1_cv_summary.csv
    ├── enet_cv_results.csv
    ├── svm_cv_results.csv
    ├── student2_cv_summary.csv
    ├── rf_cv_results.csv
    ├── gb_cv_results.csv
    ├── rf_hyperparameter_profiles.png
    ├── rf_heatmap_classweight_depth.png
    ├── gb_hyperparameter_profiles.png
    ├── gb_heatmap_lr_estimators.png
    ├── ensemble_cv_metric_comparison.png
    ├── ensemble_confusion_matrices.png
    ├── ensemble_roc_curves.png
    ├── ensemble_feature_importance.png
    ├── nn_summary.csv
    ├── nn_cv_results.csv
    ├── nn_top_configs.csv
    ├── nn_confusion_matrix.png
    ├── nn_roc_curve.png
    ├── nn_loss_curves.png
    ├── final_model_comparison.csv
    ├── final_reporting_results.csv
    ├── final_training_loss.png
    ├── final_confusion_matrix.png
    └── final_roc_curve.png
```

### 3. Group member responsibilities

| Group member | Modeling assignment | Individual notebook | Group component |
|---|---|---|---|
| Anthony Zhang | **Student 1:** Penalized linear model (ElasticNet logistic regression) and Support Vector Machine | `student1_ElasticNet_logistic_regression_and_SVM_anthonyzh.ipynb` | README, final report |
| Sohum Mehrotra | **Student 2:** Bagging (Random Forest) and Boosting (Gradient Boosting) | `Student2_Ensembles_Sohum.ipynb` | Descriptive analysis notebook |
| Hayden Willen | **Student 3:** Neural network implemented and trained in PyTorch | `student3_neural_network_willen.ipynb` | Final reporting set evaluation notebook |

## Evaluation protocol (shared across all models)

- All models were tuned on only the training set, using 5 fold stratified cross validation, with preprocessing, one hot encoding of categorical codes and standardization, fitted inside each training fold to avoid leakage.
- Hyperparameters were chosen by mean cross validated ROC-AUC. Also dropout recall, precision, F1, and confusion matrices are reported alongside accuracy.
- The best model across all members was refit on the full training set and evaluated once on the held out reporting set.
