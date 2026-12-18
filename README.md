# Model Comparison - Decision Tree vs. Neural Network: Classifying Income

## FP1

**TOPIC:** In this project, I plan to compare the performance of a decision tree 
and a feedforward neural network (MLP) on the UCI Adult dataset (~49k instances, 14 mixed numeric and
categorical features), where the task is to predict whether annual income for each observation exceeds $50K. I will measure how the two models differ in accuracy, F1 score, data efficiency, and training cost on a real, noisy, moderately imbalanced tabular task.

**CODING MILESTONE:** For this week, I have successfully set up the data pipeline: I dropped two features (`fnlwgt`, a census sampling weight, and `education-num`, redundant with `education`), log-transformed the skewed `capital-gain` and `capital-loss` columns, encoded missing categorical values as their own category, and built a shared preprocessing pipeline (scaling, one-hot encoding) fit on a stratified 80/20 train-test split. An initial script was drafted with Claude, and I have reviewed and modified the preprocessing step so far. Next, I will add scikit-learn tree and MLP baselines with evaluation code, which is achievable within the next week.

**PROPOSED EXPERIMENTS:**
1. Capacity sweep: Vary tree depth and MLP hidden-layer width, comparing
   accuracy, F1 score, and training time.
2. Learning curves: Train on increasing subsets of the data to see which
   model is more data-efficient.
3. Overfitting: Compare train vs. test accuracy as capacity grows.
4. Imbalance: Only about 24% of instances are >50K, so compare accuracy with
   F1 and per-class errors to see how each model handles the minority class.

## FP2

**CODING MILESTONE:** Since FP1, I have completed the full pipeline from the FP1 plan. A new addition to the data pipeline is the validation subset carved from the training data. Specifically, after the data is split into 80/20 (stratified) for testing and training purposes, the training portion is split again into fit and validation sets. This is to preserve the the test set, preventing data leakage, when conducting the capacity sweep. I also implemented an `evaluate` function that reports training accuracy, validation accuracy, F1 score, and training time, and added a baseline to the experiment, before running the capacity sweep for both models:

1. A decision tree with varying depths {1, 2, 3, 5, 8, 12, 20, unlimited}
2. A single-hidden-layer MLP with varying widths {2, 4, 8, 16, 32, 64, 128}. A special note on the MLP model is that its results are averaged over 5 random seeds to combat the randomness of the weight initialization process.

**EXPERIMENT WITH PRELIMINARY RESULTS:** For FP2, I conducted a capacity sweep, scored on the validation set.
- **Baseline:** A majority-class classifier (`DummyClassifier`) reaches 0.761 accuracy with F1 = 0, 
  so models must beat 0.761 accuracy to be useful. The depth-1 tree matches this baseline, as well.
- **Decision tree:** Validation accuracy peaks at depth 12 (0.856, F1 0.657).
  Deeper trees overfit: unlimited depth reaches 0.977 train accuracy but only
  0.823 validation accuracy.
- **MLP:** Validation accuracy rises from 0.842 (2 units) to 0.852 (128 units,
  F1 0.665), with seed std below 0.005. There is no apparent sign of overfitting 
  (train-validation accuracy gap of 0.016 at width 128).
- **Cost:** The best tree trains in about 0.5s versus about 9s for the best MLP.
- **Comparison thus far:** The models are close. The tree leads slightly on
  accuracy (0.856 vs. 0.852) and the MLP slightly on F1 (0.665 vs. 0.657), but
  both gaps are within validation noise (~±0.004), and the tree is roughly 17x cheaper
  to train.

**ADDITIONAL EXPERIMENTS:**
1. Learning curves: Train the best tree and best MLP on increasing subsets of
   the training data to compare data efficiency.
2. Final evaluation: Refit both selected models on the full training set and
   report test accuracy, F1, and per-class errors once.
3. Extend the MLP width grid beyond 128, since the best width sits at the edge.

**TIMELINE:** I plan to finish the rest of the experiments, the written report, and the presentation slides before Friday, 12/18. 

## FP3
**FINAL SUBMISSION:** This repository contains the source code (compare_models.py)[./compare_models.py], the written report (Written Report.pdf)[./Written%20Report.pdf], and the presentation slides (`slides.pdf`).

**Changes since FP2.**
- **MLP:** I extended the width grid from 2 to 512 units. Validation F1 peaks at 256 units and plateaus at 512, so 256 was used 
  for the rest of the experiment.
- **Model selection:** I used validation F1 as my primary metric, as the positive class is about 24%. The selected models are  the
  depth-12 tree and 256-unit MLP.
- **Learning curves:** I completed the learning curves (training sizes 250 to ~31k) for the selected tree and MLP. The tree led in
  F1 at the smallest sizes, while the MLP moved ahead from 2,500 rows. At the full training size, the tree had slightly higher accuracy.
- **Final test:** I found that the MLP had higher F1 (0.676 vs. 0.661) and recall (0.629 vs. 0.583), while the tree had slightly
  higher accuracy (0.857 vs. 0.856) and precision (0.765 vs. 0.732).

**Reproducing the results.** Run `python compare_models.py` (requires `scikit-learn`, `pandas`, `numpy`, `matplotlib`). The script downloads the Adult dataset from OpenML, runs all experiments with `SEED = 0`, and saves `capacity_sweep.png` and `learning_curves.png`.

**AI use.** The code was drafted with Claude and revised using Claude and Codex; details are in the header comment of the script and in the "Contributions of Team Members" section of the report.
