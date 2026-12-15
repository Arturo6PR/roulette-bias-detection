# Detecting Bias in Roulette Wheels Using Machine Learning

Anis, John, Esteban and Arturo | EECE 5644

## Introduction

A number can come up several times in a short sequence even when the wheel is fair. We wanted to see how well we could tell whether a wheel was fair or biased as we increased the number of spins. We generated the sequences and prepared the same training, validation and test sets for every method.

## Problem Formulation

Each spin has 37 possible outcomes, numbered 0 through 36. We assigned a label of 0 to each sequence from a fair wheel and 1 to each sequence from a biased wheel. The goal was to classify the entire sequence.

We counted how many times each number came up and divided each count by the number of spins. We used the 37 relative frequencies as features so we could compare sequences with different numbers of spins. For example, 4 out of 50 spins and 8 out of 100 spins both gave us a relative frequency of 8%. We also kept the raw counts for the statistical methods.

## Data Generation

For a fair wheel, each number had a probability of 1/37, or about 2.70%. For a biased wheel, we favored either one or five numbers depending on the condition. We chose those numbers at random for each biased sequence. We assumed the spins were independent and kept the probabilities the same throughout each sequence.

We used `k` for the number of favored outcomes and `b` for the relative increase in the probability of each one. We calculated the probability for each favored number and divided the remaining probability evenly among the other numbers.

`p_high = (1 + b) / 37`

`p_low = (1 - k * p_high) / (37 - k)`

**Standard experiment**

We increased the probability of each favored number by 10%, 25%, 50% or 100%. With a 50% increase, the probability of each favored number went from 2.70% to 4.05%. When we favored five numbers, we had to take more probability away from the remaining numbers than when we favored only one.

**Comparing wheels with the same total variation distance**

We used total variation (TV) distance to measure how much probability we moved from the other numbers to the favored ones. Each favored number gained `b / 37`, so the total increase was `k * b / 37`. To keep that amount the same, we divided the increase by five when we favored five numbers.

![Total variation distance for the four pairs of biased wheels](output/figures/matched_tv_conditions.png)

**Observations**

We calculated the distance for each wheel by taking half the sum of the absolute differences between its probabilities and the fair probabilities. The two bars were the same length in each of the four pairs. For example, we got a distance of 0.01351 when we increased the probability of one number by 50%. We got the same distance when we increased the probability of each of five numbers by 10%.

## Experimental Setup

We used 50, 100, 500, 1,000 and 5,000 spins per sequence. For each length in each experiment, we generated 10,000 training sequences, 2,000 validation sequences and 2,000 test sequences. This gave us 140,000 sequences in total. We set the random seed to 42 once at the beginning.

Half of each split came from fair wheels. We divided the other half evenly across the eight bias conditions. We saved the sequence ID, length, experiment, split and bias settings separately from the features. This let us group the results without giving the models the favored numbers or the true TV distance.

We started with 100 training sequences and increased the sample to 500, 1,000, 5,000 and 10,000. Each larger sample included the previous one. We kept the same number of fair and biased sequences at each size. In the smallest sample, the 50 biased sequences gave us six or seven examples per condition.

We kept the validation and test sets fixed as the training size increased. We will use the validation set to choose thresholds and model settings and save the test set for the final comparison.

![Observed frequencies for one fair training sequence at each of the five lengths](output/figures/fair_sequence_lengths.png)

**Observations**

We noticed more variation in the shorter sequences. In the example with 50 spins, the numbers 4 and 11 each came up four times. Each accounted for 8% of the spins even though the wheel was fair. With 5,000 spins, the frequencies were closer to the dashed line at 2.70%.

We also looked at all 5,000 fair training sequences for each length in the standard experiment. We counted how many numbers did not come up in each sequence. The average went from 9.44 numbers at 50 spins to 2.39 at 100 spins. At 500, 1,000 and 5,000 spins, all 37 numbers appeared in every fair training sequence in this sample.

## Related Work and Statistical and Bayesian Methodology

*Section ready for the statistical and Bayesian methods.*

## Naive Bayes and Logistic Regression Methodology

*Section ready for the classical machine learning methods.*

## Random Forest Methodology

A random forest is a group of decision trees. Each tree is trained on a bootstrap sample of the training sequences, and at each split it only looks at a random subset of the features. The forest averages the class probabilities of its trees. Averaging many deep trees lowers the variance of a single tree while keeping its ability to model nonlinear interactions (Breiman, 2001). We used the averaged probability of the biased class as the continuous score for the ROC analysis.

**Features**

The first version, `rf_raw`, uses the 37 relative frequencies in wheel order. We chose new favored numbers for every biased sequence, so a high frequency for a specific number, such as 17, carries no information from one sequence to the next. The forest has to learn that any number coming up too often is a sign of bias. We also tested a second version, `rf_sorted`, which uses the same 37 frequencies sorted from largest to smallest. Sorting removes which number came up most often and keeps how often it came up, so the features no longer depend on which numbers were favored. Neither version uses the metadata or the true probabilities.

**Tuning and thresholds**

For each experiment, sequence length and training size, we trained 24 settings on the training subset: 100 or 300 trees, a maximum depth of 8, 16 or no limit, a square root or half of the features at each split, and a minimum of 1 or 5 sequences per leaf. We kept the setting with the highest validation ROC AUC and broke ties toward the simpler forest. We then chose the decision threshold that gave the highest accuracy on the same validation set. Because the classes are balanced, this is the same as maximizing balanced accuracy. We scored the test set once, after every choice was fixed, and used seed 42 for every forest. A depth of 8 was chosen most often (31 of 60 runs), and `rf_sorted` chose at least 5 sequences per leaf in 24 of its 30 runs, which suggests the deeper forests were fitting noise.

**Common evaluation**

Every method is scored by the same code. It computes accuracy, precision, recall, F1, false positive rate, the confusion matrix and ROC AUC, with biased as the positive class. Before it computes anything, it checks that each method has one prediction for every test sequence and that the labels match the dataset. For each bias condition, we combined all 1,000 fair test sequences with the 125 biased test sequences from that condition. This makes recall and ROC AUC comparable across conditions, while the false positive rate stays the same as for the full test set. We also report 95% bootstrap intervals for ROC AUC, using 1,000 resamples of the test sequences.

## Experimental Results

*The comparison across all methods will be added when every method's test predictions are in `results/predictions/`. The random forest results are below.*

### Random forest

All results use the largest training set (10,000 sequences) unless stated otherwise.

| ROC AUC (95% interval) | 50 spins | 500 spins | 5,000 spins |
| --- | --- | --- | --- |
| `rf_raw` | 0.483 (0.458 to 0.508) | 0.702 (0.678 to 0.723) | 0.870 (0.853 to 0.886) |
| `rf_sorted` | 0.554 (0.529 to 0.578) | 0.723 (0.698 to 0.746) | 0.878 (0.862 to 0.893) |

![Accuracy, ROC AUC and false positive rate against sequence length](results/figures/perf_vs_length.png)

**Sequence length mattered most.** ROC AUC for `rf_sorted` went from 0.55 at 50 spins to 0.72 at 500 and 0.88 at 5,000. At 50 spins, `rf_raw` was no better than guessing. With 50 spins each number is expected to come up only 1.35 times, and on average 9.4 numbers do not come up at all, so a 10% to 50% increase on one number is much smaller than the random variation.

![Detection rate against bias strength for one and five favored numbers](results/figures/recall_vs_strength.png)

**Stronger biases were easier to detect.** At 5,000 spins, where the false positive rate was about 6%, both forests detected a 50% increase on a single number in every test case and a 25% increase on five numbers in 96% to 99% of cases. A 10% increase stayed hard to detect even at 5,000 spins, with detection rates of 10% to 18%.

![ROC AUC against training size](results/figures/auc_vs_train_size.png)

**Sorting the features saved training data.** At 1,000 spins, `rf_raw` improved from a ROC AUC of 0.58 with 100 training sequences to 0.75 with 10,000. `rf_sorted` already reached 0.71 with 100 sequences and 0.76 with 10,000. The feature importance figure shows why: `rf_raw` spreads its importance almost evenly over the 37 numbers, while `rf_sorted` puts more than half on the single largest frequency. With enough data, the raw forest learns a similar rule through many splits, so the gap closes.

![Random forest feature importance for raw and sorted frequencies](results/figures/rf_feature_importance.png)

**Matched total variation.** When both wheels moved the same total amount of probability, one favored number was much easier to detect than five. At 5,000 spins and a TV distance of 0.0135, the forests found the single favored number in 99% of cases but the five favored numbers in only 34% to 42%. Spreading the same increase over five numbers makes each deviation five times smaller, so the sum of squared deviations is five times smaller. TV distance alone does not describe how detectable a bias is.

![Detection rate in the matched TV experiment](results/figures/matched_tv.png)

**Limitations.** With 50 to 1,000 spins, the threshold chosen on validation data was unstable. False positive rates for `rf_sorted` ranged from 7% to 78% across lengths and experiments, so recall at short lengths must be read together with the false positive rate. Each bias condition has 125 biased test sequences, so recall for a single condition has a 95% margin of up to about 9 percentage points. Impurity based feature importance can be biased, and permutation importance would be a stronger check.

## Conclusion

*Section ready for the final conclusions.*

## Task Allocation

*Section ready for the final task summary.*

## References

L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5 to 32, 2001.
