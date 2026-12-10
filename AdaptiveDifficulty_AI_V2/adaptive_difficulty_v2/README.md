# Adaptive Difficulty AI V2 — continuous personalized configuration

AI-only prototype, no Unity game code or hardware code. V2 supersedes the fixed preset mapping of V1. Two independently trained ReLU MLPs share a raw float32 input in one ONNX graph. The classifier predicts five probabilities; the six-output regression model predicts numerical configuration bounds directly, not a preset lookup. The mandatory deterministic guard constrains the predictions. Final DifficultyLevel is derived from the guarded geometry to avoid disagreement between heads. ClassifierLevel and probabilities are auxiliary. The direction (Ease/Maintain/Harder) is a rule, not learned; the regression learns the magnitude for each dimension. At bounds an Ease/Harder request can result in no change.

## Run
Python 3.10+ recommended. From this directory:
```
python -m pip install -r requirements.txt
python onnx_inference_test.py
python predict_difficulty.py
python evaluate_model.py
python test_feature_extraction.py
```
Already trained; no retraining required. To reproduce: `python data_generator.py` then `python train_model.py`. Optional official tools: `pip install onnx onnxruntime`; inference uses ONNX Runtime if installed, else OpenCV DNN. OpenCV verified in the development environment; official ONNX checker/runtime and Unity remain unverified. Train both MLPs reached iteration limits; results are not proof of convergence. Do not load untrusted pickle files. ONNX does not need pickle.

## Dataset and reference
`GameplayDataset_reference.csv` is the supplied raw sample (77 records, 27 columns, one PlayerID). It provides `Success`, `TimeBetweenJumps` (not necessarily standing time), `MinVerticalGap`, `MaxVerticalGap`, `MaxHorizontalGap`, `PlatformWidth` (realized width rather than configured bounds). The missing configuration bounds and verified standing time must come from the game developer; do not invent them from realized dimensions. This reference is not used as real supervision. `AdaptiveDifficultyDataset.csv` contains 80,000 synthetic windows (800 virtual players x 100 windows x 10 attempts), six profiles beginner/intermediate/advanced/improving/inconsistent/declining. Each row records a causal current continuous configuration, outcomes, mean dwell, current level, next level, six `Next...` target bounds, and audit IDs. All target and audit columns are excluded from input. Geometry is sampled continuously between easy/hard anchors with perturbations, not from discrete presets. Simulated skill, geometry demand, success probability and dwell are related; 20% exploration resets configuration, otherwise each next window uses the teacher recommendation. The target teacher uses historical and recent trend only for step magnitude; no future records. See `data_generator.py` and `policy.py` for exact equations. Numeric values and weights are prototype assumptions and are not validated against Unity physics or tactile users.

## Exactly nine inputs (raw float32, shape [N,9])
1. PlatformWidthMin (Unity world units, 0.5–3.0)
2. PlatformWidthMax (world units, 0.7–3.5)
3. VerticalDistanceMin (world units, 0.1–2.3)
4. VerticalDistanceMax (world units, 0.3–2.8)
5. HorizontalDistanceMin (world units, 0–1.8)
6. HorizontalDistanceMax (world units, 0.3–3.5)
7. SuccessJumps (count, 0–10)
8. FailedJumps (count, 0–10)
9. AverageTimeOnPlatform (seconds, 0.1–15)
Min <= max for each pair; success + failure = 10. `feature_extraction.py` extracts last ten attempt slots within a player/session/configuration; resets at session or config change; waits for ten valid outcomes; ignores invalid dwell values and falls back to 2 seconds when all missing. The fallback is an assumption, not measured time. Configure the game to measure true standing duration rather than airtime. StandardScaler fitted only on training players is folded into the first layers; give ONNX raw values, not scaled inputs. Python sklearn models expect scaled data. Scaler pickle and portable JSON provided.

## Output and integration contract (no C# scripts)
Feed raw `[N,9]` to `features`; ONNX opset 13, IR 8. Outputs `probabilities` `[N,5]` and `next_configuration` `[N,6]`, float32. The probability order corresponds to 1 Very Easy, 2 Easy, 3 Medium, 4 Hard, 5 Very Hard. Regression order is the same as the first six input fields. Raw regression values are not safe to apply directly. Reproduce `policy.guard` in the integration layer or consume Python's `Predictor.predict` output:
- Score = successes/10 - 0.065*clip(averageTime-2,-1,4). Direction +1 if score >= 0.79, -1 if <= 0.48, else 0.
- For width min/max, sign = -1; for the other 4 dimensions, sign = +1. For each feature d = direction * sign; delta = d * clip(d*(rawPred-current),0,maxStep). Max steps in output order are 0.26,0.30,0.20,0.26,0.23,0.33. Clamp current + delta to the per-feature bounds above.
- If any minimum exceeds maximum, when d>0 reduce min to max, otherwise increase max to min. Neutral direction retains current configuration. See exact Python implementation for numerical tolerances. Reject invalid/nonfinite input/output. Guard ensures ordered bounds and monotonic bounded changes, not jump feasibility.
- Final level = clamp(floor(4*mean((guarded-easy)/(hard-easy))+1.5),1,5), where easy=[2.2,3,.3,.7,.1,.7], hard=[.65,1.05,1.7,2.5,1.4,3.1]. Division is elementwise. No discrete configuration lookup. Raw classifier argmax +1 may differ; final geometry level is authoritative.
- Unity developer must verify jump reachability, game physics and tactile comfort; apply to future platforms only, never change a platform currently occupied. Accumulate another complete window after configuration changes. Keep optional user-controlled difficulty and conservative pacing; don't interpret slower tactile exploration alone as poor ability. Model is not validated for real users.

## History
Recent history is encoded by the approved 9 features; long-term historical rate and recent trend affect synthetic teacher labels but are not separately visible to the network. The learned model approximates their conditional average; players with identical inputs get identical predictions. Keep cumulative performance and previous configurations outside the model for optional cooldown, manual override, or personalization policy. No extra ML inputs added.

## Evaluation
Split by player 70/15/15 (560/120/120 players; 56k/12k/12k rows). No overlap. Compared RF, XGB, MLP classifiers; selected MLP based on highest validation macro F1 (0.95813) and standard ONNX ops. Regression uses a separate MLP with six linear outputs, trained on the same training split; only this regression architecture was compared against a no-change baseline, not RF/XGB regression. Test classifier accuracy 98.25%, macro F1 95.72%; final geometry-derived level accuracy 99.11%. Raw regression MAE 0.00545 units, guarded MAE 0.00424 units, no-change baseline 0.08373 units. Raw R² 0.99958. See `evaluation_results.json` for precision, recall, confusion matrices, per-axis regression MAE and splits. These are agreement with a synthetic teacher, not evidence of real-world benefit. The teacher is deterministic except for hidden historical inputs, so a rule-based baseline is also a viable alternative; ML is not established as superior to it. The guard is tested over all 12,000 held-out rows; ONNX matches sklearn outputs on 100 fixtures within 2e-4. `onnx_test_results.json` records exact results.

## Example
Input [1.4,2,.9,1.5,.6,1.8,3,7,3.5] gives final level 2 and approximately [1.5573,2.1947,.7652,1.3298,.4669,1.6073]. See `sample_predictions.json` for actual ONNX outputs after guard for struggling, stable and strong players with identical geometry. `predict_difficulty.py` is the reference inference API.
