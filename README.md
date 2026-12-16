# Model Comparison - Decision Tree vs. Neural Network: Classifying Income

## FP1

**Topic.** In this project, I plan to compare the performance of a decision tree 
and a feedforward neural network (MLP) on the UCI Adult dataset (~49k instances, 14 mixed numeric and
categorical features), where the task is to predict whether annual income for each observation exceeds $50K. I will measure how the two models differ in accuracy, F1 score, data efficiency, and training cost on a real, noisy, moderately imbalanced tabular task.

**Coding milestone.** For this week, I have successfully set up the data pipeline: I dropped two features (`fnlwgt`, a census sampling weight, and `education-num`, redundant with `education`), log-transformed the skewed `capital-gain` and `capital-loss` columns, encoded missing categorical values as their own category, and built a shared preprocessing pipeline (scaling, one-hot encoding) fit on a stratified 80/20 train-test split. An initial script was drafted with Claude, and I have reviewed and modified the preprocessing step so far. Next, I will add scikit-learn tree and MLP baselines with evaluation code, which is achievable within the next week.

**Proposed experiments.**
1. Capacity sweep: vary tree depth and MLP hidden-layer width, comparing
   accuracy, F1 score, and training time.
2. Learning curves: train on increasing subsets of the data to see which
   model is more data-efficient.
3. Overfitting: compare train vs. test accuracy as capacity grows.
4. Imbalance: only about 24% of instances are >50K, so compare accuracy with
   F1 and per-class errors to see how each model handles the minority class.

## FP2