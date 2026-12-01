# P2 — House Price Prediction

## Project Overview

This is the second phase of my MSBA 265 House Price Prediction project.

In P2, I focused on improving my machine learning models, evaluating their performance, and preparing the project for reproducibility.

## Completed Work

- Prepared the Kaggle Ames Housing dataset.
- Tested Linear Regression, Ridge Regression, Huber Regression, and Random Forest.
- Compared model performance using 5-fold cross-validation.
- Selected Random Forest with 12 features as the final model.
- Evaluated the model on 292 test houses.
- Saved the trained model using joblib.
- Built and tested a FastAPI prediction prototype.
- Prepared the final report and presentation.
- Documented the Data-to-Action Pipeline and model limitations.

## Final Model Results

| Metric | Result |
|---|---|
| RMSE | $29,971.00 |
| MAE | $18,112.09 |
| R² | 0.8829 |

## Project Files

The main project files are organized in the following folders:

- `docs/` — Business problem, success measures, pipeline, and validation documentation.
- `report/` — Final report and presentation.
- `src/` — Data preparation, model training, and evaluation scripts.
- `artifacts/` — Saved Random Forest model.
- `api/` — FastAPI prediction application.
- `tests/` — Automated API tests.
- `results/` — Model evaluation results and predictions.

## P2 Feedback

The professor gave my P2 submission 28 out of 30 points.

The technical progress, results, interpretation, and development from P1 received full marks.

Two points were provisionally deducted because the completed peer validation form and editable PowerPoint file were not located.

The peer validation form will be handled according to the professor's submission instructions.

## Next Phase

P3 is the final phase of this project. I will use the professor's P3 requirements and feedback to prepare the final submission.
