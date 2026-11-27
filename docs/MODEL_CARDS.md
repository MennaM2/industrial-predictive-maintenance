# Model cards

For every model: why, problem, input/output, evaluation, limitations.

## 1. Failure classifiers (AI4I 2020)
Logistic Regression (baseline), Random Forest, XGBoost, each with a `baseline` and an `engineered` feature set.
* **Why:** LR shows whether complexity is needed; RF is robust on small tabular data; XGBoost is usually strongest.
* **Problem:** is the machine in a failing state for this reading (`machine_failure`)? AI4I rows have no time axis, so a "next 30 cycles" target is NOT possible here; that horizon is applied to C-MAPSS.
* **Input:** product type (L/M/H), air/process temperature, rpm, torque, tool wear (+ 3 engineered physics features: temperature difference, mechanical power, torque x wear). **Output:** calibrated failure probability -> Failure/No failure and Low/Medium/High.
* **Evaluation:** stratified 60/20/20 split; repeated 5-fold CV on train+val for model/feature comparison (`cv_failure.py`); thresholds chosen on validation (F2 for the decision, recall >= 95% for "medium"); test set used once. Metrics: precision, recall, F1, PR-AUC, ROC-AUC, Brier score, confusion matrix.
* **Deployed model:** the tree model with the best validation PR-AUC, using tuned parameters from randomized search when available, wrapped in out-of-fold Platt scaling (fitted on train only). SHAP is computed on the underlying tree model.
* **Limitations:** AI4I is synthetic and its failures follow explicit rules, so high scores do not imply real-world performance; ~3% positives means the test set has few failures (wide uncertainty); failure-mode columns (TWF, HDF, PWF, OSF, RNF) are excluded because they are the label's causes (leakage); tool-wear failures appear to be near-random in the sensors and are the main source of missed failures.

## 2. SHAP explanations
TreeExplainer (exact Shapley values for trees). Global: mean |SHAP|. Local: top contributing features per prediction. Explains model behaviour, not physical causation.

## 3. Isolation Forest (anomaly)
* **Why:** unsupervised, CPU-light. **Input:** raw sensors + trailing rolling mean/std + first difference (window 10). **Output:** anomaly score (higher = more unusual), threshold = 98th percentile of scores on held-out normal data, severity relative to that threshold.
* **Evaluation:** precision/recall/F1/PR-AUC/ROC-AUC per reading, plus episode-level detection rate and mean detection delay, against anomalies injected by our simulator.
* **Limitations:** evaluation is circular (we wrote the anomaly generator) and settings were adjusted during development, so scores are optimistic; precision depends on the anomaly rate; scores saturate for extreme anomalies; the threshold is statistical; an anomaly is not a confirmed failure.

## 4. Autoencoder (anomaly, PyTorch)
Small MLP (n -> 16 -> 4 -> 16 -> n) trained on normal data only; reconstruction error is the score, per-feature error identifies suspicious sensors. Same evaluation protocol and limitations as above; needs retraining if normal behaviour drifts.

## 5. LSTM RUL (NASA C-MAPSS FD001)
* **Why:** RUL depends on degradation trends across cycles. **Input:** 30-cycle window of selected, min-max scaled sensors (scaler fitted on train engines only). **Training:** SmoothL1 (Huber) loss, gradient clipping, and ReduceLROnPlateau scheduler. **Output:** RUL in cycles (target clipped at 125).
* **Evaluation:** engines split train/validation (never rows); test engines evaluated at their last cycle vs `RUL_FD001.txt`; MAE, RMSE, NASA score; near-term (RUL <= 30) classification; compared with an early-stopped XGBoost baseline on window summary features.
* **Limitations:** simulated turbofan data, single operating condition and fault mode in FD001; 100 test engines only; RUL is NOT available for AI4I.

## 6. Recommendation engine
Transparent rules in `src/recommendations/rules.py` (see file docstring). Not learned; thresholds come from the validation-based calibration above.

## 7. Web dashboard screening (not a trained model)
`web/src/lib/maintenance-logic.ts` scores synthetic readings with hand-written rules (wear, temperature difference, torque, speed, and sensor deviations). Its risk and anomaly thresholds were copied from the Python training runs, but the scores are **not** the Random Forest or Isolation Forest outputs and its "drivers" are **not** SHAP values.
