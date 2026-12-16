# Detecting Bias in Roulette Wheels Using Machine Learning

Anis, John, Esteban, and Arturo | EECE 5644

The submitted version of this report is [Roulette_Bias_Detection_Final_Report.pdf](Roulette_Bias_Detection_Final_Report.pdf).

## Introduction

A number can come up several times in a short run even when a roulette wheel is completely fair. We wanted to see how reliably we could tell a fair wheel from a biased one as we observed more spins. Roulette is a clean test case for this problem because we already know the exact theoretical probability distribution of a fair wheel. We simulated spin sequences across different bias conditions and compared statistical baselines against supervised machine learning models on the same validation and test sets. Overall, observing more spins drove the largest gains in detection, and transforming the features, through feature lifting or sorting, substantially improved the learned classifiers. Even though the sorted random forest reached the highest observed ROC AUC, simpler statistical methods stayed competitive, especially on longer sequences.

## Related Work

Pearson's chi square test (Pearson, 1900) and Bayesian models built on the Dirichlet distribution (Bishop, 2006) are standard statistical tools for testing categorical data. On the machine learning side, Gaussian Naive Bayes and logistic regression (Bishop, 2006), along with random forests (Breiman, 2001), offer supervised alternatives. In this project, we test all of these methods under the same simulated roulette conditions to see how sequence length, training set size, and bias structure affect detection performance.

## Problem Formulation

Each roulette spin has 37 possible outcomes, numbered 0 through 36. We labeled sequences from a fair wheel as 0 and sequences from a biased wheel as 1. The goal is to classify the entire sequence, not to predict the next spin.

For each sequence, we counted how many times each number appeared and divided by the total number of spins. Using these 37 relative frequencies lets us compare sequences of different lengths directly. For example, 4 hits in 50 spins and 8 hits in 100 spins both give a relative frequency of 8%. We also kept the raw counts for the statistical baselines.

Let $n_i$ be the count for outcome $i$ and $N$ be the sequence length. The input vector and classification target are:

$$x = \left(\frac{n_1}{N}, \dots, \frac{n_{37}}{N}\right), \qquad y \in \{0, 1\}, \qquad \hat{y} = h(x)$$

where $h$ is the classifier and $\hat{y}$ is the predicted label.

## Approach and Methodology

### Statistical and Bayesian Methodology

We used Pearson's chi square test and a Dirichlet Bayes factor as baselines that do not require labeled training data. Both take the 37 raw counts instead of relative frequencies. They test whether a full sequence looks consistent with a uniform wheel; they do not predict individual spins or identify the physical cause of a bias.

#### Pearson Chi Square Baseline

Let $n_i$ be the observed count for outcome $i$, $N = \sum_{i=1}^{37} n_i$ be the sequence length, and $p_i$ be the true probability of that outcome. We tested the null hypothesis

$$H_0: p_i = \frac{1}{37} \text{ for every } i$$

against the alternative that at least one outcome differs from 1/37. Under $H_0$, every outcome has expected count $E_i = N/37$. Pearson's statistic is:

$$\chi^2 = \sum_{i=1}^{37} \frac{(n_i - E_i)^2}{E_i}$$

Because the counts must sum to $N$, only 36 counts vary independently, giving an analytical reference distribution with 36 degrees of freedom. We computed the upper tail p value as $P(\chi^2_{36} \ge \chi^2_{\text{observed}})$. A small p value means the observed spread would be rare for a fair wheel. Failing to reject $H_0$ does not prove the wheel is fair; short sequences or weak biases simply may not produce enough evidence.

The standard chi square approximation can break down when expected counts are small. Here, the expected count per number was only 1.35 at 50 spins and 2.70 at 100 spins. To check this, we simulated 10,000 independent fair wheel sequences at each length to build an empirical null distribution, then ran another 10,000 independent fair sequences to verify the false positive rates of both the analytical and empirical 5% thresholds. We also computed the upper tail Monte Carlo p value:

$$p_{MC} = \frac{1 + \sum_{b=1}^{B} I(\chi^2_b \ge \chi^2_{\text{observed}})}{B + 1}$$

where $B$ is the number of null simulations and $I(\cdot)$ equals 1 when the condition holds and 0 otherwise. The plus one adjustment keeps simulated p values from hitting zero. For the final classifier, we set the cutoff at the 95th percentile of fair validation scores for each sequence length so both statistical baselines targeted a common 5% false positive rate.

![Figure 1. Empirical and analytical chi square null distributions.](output/figures/chi_square_null_distributions.png)

*Figure 1. Empirical and analytical chi square null distributions.*

#### Dirichlet Bayesian Baseline

A roulette sequence is categorical at the spin level and multinomial once summarized as counts. Under the fair model $H_0$, the probability vector is fixed at $p_0 = (1/37, \dots, 1/37)$. Under the alternative $H_1$, we placed a symmetric Dirichlet prior on the unknown probability vector:

$$p \mid H_1 \sim \text{Dirichlet}(\alpha, \dots, \alpha)$$

This treats every roulette number symmetrically. Here, $\alpha$ is the prior weight per outcome and $37\alpha$ is the total prior concentration. Since the Dirichlet distribution is conjugate to the multinomial likelihood, the posterior parameters and posterior mean are:

$$\alpha_i^{\text{posterior}} = \alpha + n_i, \qquad E[p_i \mid n] = \frac{\alpha + n_i}{37\alpha + N}$$

We classified sequences using the Bayes factor $BF_{10}$, which compares the marginal likelihood of the Dirichlet alternative against the fixed uniform model. The multinomial coefficient cancels out of the ratio, leaving:

$$\log BF_{10} = \log\Gamma(37\alpha) - \log\Gamma(N + 37\alpha) + \sum_{i=1}^{37}\left[\log\Gamma(n_i + \alpha) - \log\Gamma(\alpha)\right] + N\log 37$$

We computed this with `scipy.special.gammaln` to avoid numerical overflow on long sequences. Larger log Bayes factors point to stronger evidence of bias.

Because Bayes factors depend on the prior, we tested $\alpha \in \{0.1, 0.5, 1, 2, 10\}$ on the validation set only. For each $\alpha$ and sequence length, we set the threshold to the 95th percentile of fair validation scores and checked recall on biased validation sequences. We picked $\alpha = 10$ because it gave the highest mean validation recall across the standard and matched TV experiments, then froze $\alpha$ and all length specific thresholds before touching the test set. Calibrating to a common false positive rate was more informative than using a fixed zero threshold when comparing across methods.

![Figure 2. Dirichlet prior sensitivity on validation data.](output/figures/dirichlet_prior_sensitivity.png)

*Figure 2. Dirichlet prior sensitivity on validation data.*

#### Evaluation and Training Set Size

For both baselines, higher continuous scores mean stronger evidence of bias. We tracked accuracy, precision, recall, F1, false positive rate, and ROC AUC. Accuracy and F1 depend on the chosen cutoff, while ROC AUC measures ranking quality across all thresholds. Recall at the calibrated 5% false positive rate served as the main operating point metric for the statistical baselines.

Neither baseline learns parameters from labeled training sequences. Chi square relies on the null distribution, and the Dirichlet model uses a fixed prior plus a validation calibrated cutoff. We recorded `train_size = 0` for both, so they act as flat reference lines as we scale up training data for the supervised models.

#### Limitations of the Statistical Baselines

Both baselines assume independent spins from a distribution that stays constant across the sequence. They detect deviation from uniformity, not whether the cause is a physical defect, recording error, or something else. Power drops sharply on short sequences or weak biases. The Bayes factor is also tied to the chosen prior family and concentration; $\alpha = 10$ worked best within our grid, not necessarily for every possible roulette setup. Finally, our simulations only cover the specific bias patterns we designed, not every nonuniform distribution possible.

### Naive Bayes and Logistic Regression Methodology

We tested Gaussian Naive Bayes and logistic regression to see how classical supervised models handle bias detection. Both started with the 37 relative frequencies as inputs. Beyond comparing the two models directly, we wanted to test how much changing the feature representation improves performance.

#### Gaussian Naive Bayes

Gaussian Naive Bayes applies Bayes' theorem under the assumption that features are conditionally independent given the class. For feature vector $x$ of dimension $d = 37$ and class label $c$, the class conditional density is:

$$p(x \mid y = c, \theta) = \prod_{j=1}^{d} p(x_j \mid y = c, \theta_{jc})$$

Each feature is modeled as a Gaussian within each class, so the model fits a separate mean and variance for each of the 37 frequencies under both fair and biased wheels, then outputs the posterior probability of the biased class.

Gaussian Naive Bayes can still work here because it models variance separately for each feature and class. Because we randomly pick new favored numbers for every biased sequence, the average frequency of any single number across all biased sequences stays close to 1/37. Individual biased sequences, however, swing much further from uniform than fair ones. Fitting a separate variance for each feature and class lets Naive Bayes pick up that extra spread.

The main caveat is the independence assumption: since the 37 frequencies must sum to 1, they are not actually independent. We still evaluated the model to see how it performed in practice.

#### Logistic Regression

Next, we trained logistic regression on the same 37 relative frequencies. Unlike Naive Bayes, logistic regression models the probability of a biased wheel directly.

We standardized each feature using the training set mean and standard deviation, then applied that same scaling to the validation and test sets to avoid data leakage.

Linear discriminant functions take the form:

$$g_i(x) = w_i^T x + c_i$$

Logistic regression models the positive class probability as:

$$P(y = 1 \mid x) = f(\beta^T x_i), \qquad f(s) = \frac{e^s}{1 + e^s} = \frac{1}{1 + e^{-s}}$$

Here, class 1 is a biased wheel and class 0 is a fair wheel, with the intercept folded into the linear score.

Standard logistic regression is limited here by its linear decision boundary. Because the favored numbers change from one biased sequence to the next, there is no consistent direction of shift on any single feature. A high frequency on number 17 might signal bias in one sequence and mean nothing in the next, so fixed linear weights struggle to separate the classes. That limitation led us to test a nonlinear feature transformation.

#### Feature Lifting

We addressed this by lifting each feature by computing its squared deviation from the fair probability:

$$\phi_j(x) = \left(x_j - \frac{1}{37}\right)^2$$

Squaring captures the size of the deviation whether a number appears too often or too rarely. This still gives 37 features, which we standardized before fitting a second logistic regression model. The boundary stays linear in the lifted space, which translates to a nonlinear boundary in the original frequency space.

This transformation is closely related to Pearson's chi square statistic. Substituting $n_i = N x_i$ into the chi square formula gives:

$$\chi^2 = 37N \sum_{i=1}^{37}\left(x_i - \frac{1}{37}\right)^2$$

At a fixed sequence length, both methods rely on squared deviations from 1/37. The difference is that chi square weights every outcome equally, while lifted logistic regression learns the weights from training data. We used this comparison to test whether a simple linear classifier could match the statistical baselines after the transformation.

#### Hyperparameter Tuning and Model Selection

For Gaussian Naive Bayes, we tuned the variance smoothing parameter across ten powers of ten, from $10^{-9}$ to 1.

For both logistic regression models, we tuned the inverse regularization strength $C$ across:

$$C \in \{0.001, 0.01, 0.1, 1, 10, 100, 1000\}$$

Smaller $C$ values apply stronger regularization. For every setup, we fit on the training split, picked the hyperparameter with the highest validation ROC AUC, and then chose the probability threshold that maximized validation accuracy.

Running this across five sequence lengths, five training sizes, and two experimental settings gave 50 configurations, 1,200 candidate fits, and 150 selected models. After an initial check with default cutoffs, we aligned threshold selection with the random forest pipeline, choosing all final cutoffs strictly on validation data before scoring the test set once through the common evaluation code.

### Random Forest Methodology

A random forest averages predictions across many decision trees. Each tree trains on a bootstrap sample of the training sequences and only checks a random subset of features at each split. Averaging deep trees cuts down the variance of a single tree while keeping the flexibility to model nonlinear interactions (Breiman, 2001). We used the forest's average probability for the biased class as the continuous score for ROC analysis.

#### Features

The first version, `rf_raw`, takes the 37 relative frequencies in wheel order. Since we pick new favored numbers for every biased sequence, a high frequency on a specific number like 17 carries no consistent signal across sequences. The forest has to learn that any number appearing too frequently may indicate bias. The second version, `rf_sorted`, sorts the same 37 frequencies from largest to smallest. Sorting drops which number came up most often and keeps how often it came up, removing dependence on outcome identity. Neither version sees any metadata or true probabilities.

#### Tuning and Thresholds

We ran all five training sizes in the standard experiment and 10,000 training sequences per length in the matched TV experiment. For each setup, we tested 24 hyperparameter combinations on the training split: 100 or 300 trees, max depth of 8, 16, or unlimited, square root or half of the features per split, and a minimum of 1 or 5 sequences per leaf. We kept the setting with the highest validation ROC AUC, breaking ties toward the simpler forest, and picked the threshold with the highest validation accuracy (which equals balanced accuracy here since classes are balanced). We scored the test set once after locking all choices, using seed 42 throughout. A max depth of 8 won most often (31 of 60 runs), and `rf_sorted` picked at least 5 sequences per leaf in 24 of 30 runs, showing that capping tree complexity helped.

## Experiments

### Experimental Setup

#### Data Generation

On a fair wheel, every number has probability 1/37 (about 2.70%). On a biased wheel, we boosted either one or five numbers, chosen at random for each biased sequence. Spins were independent, with fixed probabilities throughout each sequence.

Let $k$ be the number of favored outcomes and $b$ be the relative boost applied to each one. We set each favored number's probability and split the leftover probability evenly across the remaining numbers:

$$p_{\text{high}} = \frac{1 + b}{37}, \qquad p_{\text{low}} = \frac{1 - k \cdot p_{\text{high}}}{37 - k}$$

#### Standard Experiment

We boosted each favored number by 10%, 25%, 50%, or 100%. For example, a 50% boost moves a favored number from 2.70% to 4.05%. Boosting five numbers pulls more probability away from the non favored numbers than boosting just one.

#### Comparing Wheels with the Same Total Variation Distance

We used total variation (TV) distance to measure how much total probability mass shifted from the other numbers onto the favored ones. Each favored number gained $b/37$, so the total shift was $k \cdot b/37$. To hold TV distance constant across one number and five number biases, we divided the per number boost by five whenever five numbers were favored.

![Figure 3. Total variation distance for the four pairs of biased wheels.](output/figures/matched_tv_conditions.png)

*Figure 3. Total variation distance for the four pairs of biased wheels.*

**Observations.** We computed TV distance as half the sum of absolute differences between the biased and fair probability vectors. Each of the four pairs matched exactly, for example, a 50% boost on one number and a 10% boost on five numbers both produced a TV distance of 0.01351.

#### Dataset Structure and Experimental Design

We tested sequence lengths of 50, 100, 500, 1,000, and 5,000 spins. For each length in each experiment, we generated 10,000 training, 2,000 validation, and 2,000 test sequences, 140,000 sequences in total, using random seed 42 once at the start.

Every split was 50% fair and 50% biased, with the biased half split evenly across the eight bias conditions. We stored metadata (sequence ID, length, experiment, split, and bias settings) separately from the features so we could break down results by condition without leaking favored numbers or true TV distances to the models.

To test sample efficiency, we scaled training sizes across 100, 500, 1,000, 5,000, and 10,000 sequences. Each larger set nested the smaller ones and kept a 50/50 class balance. At the smallest size (100 sequences), the 50 biased examples gave six or seven sequences per bias condition. Validation and test sets stayed fixed across all training sizes; validation handled tuning and thresholds, and the test set was reserved strictly for final scoring.

![Figure 4. Observed frequencies for one fair training sequence at each sequence length.](output/figures/fair_sequence_lengths.png)

*Figure 4. Observed frequencies for one fair training sequence at each sequence length.*

**Observations.** Shorter sequences were noticeably noisier. In the 50 spin fair example, numbers 4 and 11 each hit four times, 8% of the spins, even though the wheel was fair. By 5,000 spins, observed frequencies hugged the 2.70% line tightly.

Across all 5,000 fair training sequences in the standard experiment, the average number of outcomes that never appeared dropped from 9.44 at 50 spins to 2.39 at 100 spins. At 500, 1,000, and 5,000 spins, all 37 numbers appeared at least once in every fair training sequence.

#### Common Evaluation

Every method ran through the exact same evaluation script. It calculates accuracy, precision, recall, F1, false positive rate, confusion matrix, and ROC AUC (treating biased as the positive class). Before computing metrics, it verifies that every model outputs one prediction per test sequence and that labels align with the dataset. For per condition breakdowns, we paired all 1,000 fair test sequences with the 125 biased test sequences from that condition, keeping recall and ROC AUC comparable across conditions while holding the false positive rate fixed to the full test set. We also computed 95% bootstrap confidence intervals for ROC AUC using 1,000 resamples.

Because the statistical baselines targeted a 5% validation false positive rate while supervised models maximized validation accuracy, we used ROC AUC as our primary metric for comparisons that do not depend on the selected threshold.

### Results

#### Statistical Baseline Calibration

The Monte Carlo check backed up the analytical chi square approximation in our setup. The analytical 5% critical value was 50.998 across all lengths, while empirical cutoffs ranged from 50.64 to 51.00. False positive rates on independent fair simulations stayed right around 5% even at 50 and 100 spins. That does not eliminate small expected count issues in general, but it confirms the approximation held up well for our uniform multinomial null.

| Spins | Expected count | Analytical FPR | Empirical FPR |
| ---: | ---: | ---: | ---: |
| 50 | 1.35 | 4.63% | 5.12% |
| 100 | 2.70 | 4.63% | 5.18% |
| 500 | 13.51 | 5.01% | 4.88% |
| 1,000 | 27.03 | 5.28% | 5.31% |
| 5,000 | 135.14 | 4.66% | 4.89% |

In the Dirichlet prior check, validation performance barely moved across the five $\alpha$ values. Mean validation recall went from 23.23% at $\alpha = 0.1$ to 23.94% at $\alpha = 10$, with the calibrated false positive rate staying near 5%. Sequence length and bias strength mattered far more than the prior choice within this grid.

#### Statistical Baseline Test Performance

With all settings locked, we scored the test set once. Both baselines improved sharply with longer sequences. In the standard experiment, chi square ROC AUC climbed from 0.555 at 50 spins to 0.863 at 5,000 spins, while calibrated recall jumped from 8.3% to 67.9%. The Dirichlet model tracked right alongside it, reaching 0.861 ROC AUC and 67.0% recall at 5,000 spins.

| Experiment | Spins | Chi square recall | Chi square AUC | Dirichlet recall | Dirichlet AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 50 | 8.3% | 0.555 | 9.0% | 0.555 |
| Standard | 100 | 10.5% | 0.564 | 10.5% | 0.562 |
| Standard | 500 | 33.1% | 0.718 | 31.4% | 0.714 |
| Standard | 1,000 | 41.0% | 0.739 | 39.6% | 0.733 |
| Standard | 5,000 | 67.9% | 0.863 | 67.0% | 0.861 |
| Matched TV | 50 | 7.8% | 0.526 | 8.0% | 0.528 |
| Matched TV | 100 | 6.4% | 0.535 | 6.4% | 0.534 |
| Matched TV | 500 | 11.6% | 0.564 | 10.8% | 0.561 |
| Matched TV | 1,000 | 16.7% | 0.616 | 15.9% | 0.612 |
| Matched TV | 5,000 | 43.0% | 0.748 | 42.2% | 0.744 |

The matched TV experiment was noticeably harder because splitting the same probability shift across five numbers shrunk each individual deviation. At 5,000 spins, chi square recall dropped to 43.0% in matched TV versus 67.9% in the standard setup. On the weakest matched five number bias, recall was just 2.4% at 5,000 spins, whereas both baselines caught the strongest standard biases nearly 100% of the time.

Chi square edged out the Dirichlet baseline slightly at most longer lengths, though the gap was small. Both capture global departure from uniformity and rank sequences almost identically, which provides a useful consistency check: the frequentist and Bayesian approaches converged on essentially the same answer. Observed test false positive rates landed between 3.3% and 6.9% across methods, experiments, and lengths, normal finite sample noise around a 5% validation target. Nothing was retuned after seeing test scores.

#### Gaussian Naive Bayes and Logistic Regression

**Hyperparameter Sensitivity.** We first checked tuning sensitivity in the standard experiment at 1,000 spins and 10,000 training sequences. For Gaussian Naive Bayes, changing variance smoothing barely moved validation ROC AUC, peaking around 0.7382 at $10^{-9}$.

![Figure 5. Gaussian Naive Bayes variance smoothing sensitivity.](results/figures/classical_gnb_tuning.png)

*Figure 5. Gaussian Naive Bayes variance smoothing sensitivity.*

For logistic regression, the feature representation made all the difference. Across all seven values of $C$, standardized logistic regression stayed flat at roughly 0.498 validation ROC AUC, while lifted logistic regression stayed steady around 0.739.

![Figure 6. Validation ROC AUC for standardized and lifted logistic regression across regularization values.](results/figures/classical_lr_tuning.png)

*Figure 6. Validation ROC AUC for standardized and lifted logistic regression across regularization values.*

Regularization strength barely mattered for either model. Swapping the feature representation produced the improvement, showing that the main limitation was the original feature space rather than the hyperparameter tuning.

**Classification Performance.** To see the effect of feature lifting on test data, we compared test ROC curves under the same configuration with 1,000 spins and 10,000 training sequences.

![Figure 7. Test ROC curves for the three classical classifiers.](results/figures/classical_test_roc.png)

*Figure 7. Test ROC curves for the three classical classifiers.*

Standardized logistic regression scored a 0.5041 test ROC AUC, essentially random guessing, matching our expectation for a linear model when favored numbers change every sequence. Lifting the features bumped test ROC AUC to 0.7380, right next to Gaussian Naive Bayes at 0.7384.

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian Naive Bayes | 0.687 | 0.766 | 0.539 | 0.633 | 0.165 | 0.7384 |
| Standardized Logistic Regression | 0.519 | 0.711 | 0.064 | 0.117 | 0.026 | 0.5041 |
| Lifted Logistic Regression | 0.684 | 0.750 | 0.551 | 0.635 | 0.184 | 0.7380 |

*Test performance in the standard experiment with 1,000 spins and 10,000 training sequences.*

Standardized logistic regression showed 0.711 precision, but that value is misleading because the model caught only 64 of the 1,000 biased test sequences (6.4% recall). The spread in false positive rates across models also shows why ROC AUC is needed for fair comparisons that do not depend on the selected threshold. Notably, Gaussian Naive Bayes and lifted logistic regression landed at almost the exact same AUC despite working differently: Naive Bayes captures differences in variance between the classes, while lifted logistic regression feeds squared deviations straight into a linear model.

**Impact of Sequence Length.** Holding training size at 10,000 sequences and scaling spin count from 50 to 5,000 drove large gains for both Gaussian Naive Bayes and lifted logistic regression. Naive Bayes climbed from about 0.534 ROC AUC at 50 spins to 0.863 at 5,000 spins, with lifted logistic regression tracking it almost identically.

![Figure 8. Test ROC AUC against sequence length using 10,000 training sequences.](results/figures/classical_sequence_length.png)

*Figure 8. Test ROC AUC against sequence length using 10,000 training sequences.*

Short sequences have high sampling noise. For a fixed probability $p_i$, the sampling variance of the observed relative frequency is:

$$\text{Var}(x_i \mid p_i) = \frac{p_i(1 - p_i)}{N}$$

More spins shrink that variance, making true bias stand out from random streaks. Standardized logistic regression stayed stuck near 0.50 across every length. More spins could not fix a broken feature representation.

**Impact of Training Dataset Size.** Holding sequence length at 1,000 spins and scaling training size from 100 to 10,000 showed diminishing returns quickly. Gaussian Naive Bayes and lifted logistic regression already hit about 0.71 ROC AUC with just 100 training sequences, moved up to about 0.73 at 500, and leveled off after that.

![Figure 9. Test ROC AUC against training size using 1,000 spins per sequence.](results/figures/classical_training_size.png)

*Figure 9. Test ROC AUC against training size using 1,000 spins per sequence.*

Comparing this with sequence length makes the tradeoff clear: observing more spins per wheel mattered much more than collecting more training sequences. More training data sharpens parameter estimates, but it cannot remove sampling noise inside a short sequence.

**Matched Total Variation Experiment.** At 5,000 spins and 10,000 training sequences in the matched TV setup, Gaussian Naive Bayes and lifted logistic regression scored 0.746 and 0.745 ROC AUC, down from about 0.863 in the standard experiment. Smaller per number deviations in the five number conditions made detection harder, yet both models stayed tightly aligned with each other and with chi square, while standardized logistic regression stayed near chance (0.506).

**Limitations.** Gaussian Naive Bayes assumes conditional independence and Gaussian features, which only approximates discrete frequencies that sum to one, especially on short runs. Lifted logistic regression still fits separate weights for all 37 outcomes even though favored numbers are chosen at random. Both models were also tested strictly on simulated bias patterns; real casino wheel data would be needed to check generalization to real wheels.

#### Random Forest Results

All results below use the training set of 10,000 sequences unless noted otherwise.

| ROC AUC (95% interval) | 50 spins | 500 spins | 5,000 spins |
| --- | --- | --- | --- |
| `rf_raw` | 0.483 (0.458 to 0.508) | 0.702 (0.678 to 0.723) | 0.870 (0.853 to 0.886) |
| `rf_sorted` | 0.554 (0.529 to 0.578) | 0.723 (0.698 to 0.746) | 0.878 (0.862 to 0.893) |

![Figure 10. Accuracy, ROC AUC, and false positive rate against sequence length.](results/figures/perf_vs_length.png)

*Figure 10. Accuracy, ROC AUC, and false positive rate against sequence length.*

**Impact of Sequence Parameters and Feature Sorting.** Sequence length mattered most. ROC AUC for `rf_sorted` rose from 0.55 at 50 spins to 0.72 at 500 and 0.88 at 5,000. At 50 spins, `rf_raw` was no better than guessing. Each number is only expected to appear 1.35 times in 50 spins, and 9.4 numbers never show up at all on average, so a 10% to 50% boost on one number gets buried in noise.

![Figure 11. Detection rate against bias strength for one and five favored numbers.](results/figures/recall_vs_strength.png)

*Figure 11. Detection rate against bias strength for one and five favored numbers.*

Stronger biases were easier to detect. At 5,000 spins (around 6% false positive rate), both forests caught a 50% boost on one number 100% of the time and a 25% boost on five numbers in 96% to 99% of cases. A 10% boost remained tough even at 5,000 spins, with detection rates of only 10% to 18%.

![Figure 12. ROC AUC against training size.](results/figures/auc_vs_train_size.png)

*Figure 12. ROC AUC against training size.*

Sorting the features saved training data. At 1,000 spins, `rf_raw` climbed from 0.58 ROC AUC with 100 training sequences to 0.75 with 10,000. Meanwhile, `rf_sorted` already hit 0.71 with 100 sequences and reached 0.76 at 10,000. The feature importance plot explains why: `rf_raw` spreads importance almost evenly across all 37 numbers, while `rf_sorted` puts more than half on the single largest frequency. Given enough data, the raw forest eventually approximates a similar rule through many splits, closing the gap.

![Figure 13. Random forest feature importance for raw and sorted frequencies.](results/figures/rf_feature_importance.png)

*Figure 13. Random forest feature importance for raw and sorted frequencies.*

**Matched total variation.** Holding TV distance equal, one favored number was far easier to catch than five. At 5,000 spins and TV = 0.0135, the forests caught the single favored number in 99% of cases, compared to just 34% to 42% for five favored numbers. Splitting the same boost across five numbers makes each deviation five times smaller and reduces the total sum of squared deviations. TV distance alone does not tell us how detectable a bias will be.

![Figure 14. Detection rate in the matched total variation experiment.](results/figures/matched_tv.png)

*Figure 14. Detection rate in the matched total variation experiment.*

**Limitations.** Between 50 and 1,000 spins, thresholds chosen on validation data were unstable: `rf_sorted` false positive rates swung from 7% to 78% across lengths and experiments, so recall at short lengths has to be read alongside FPR. With 125 biased test sequences per condition, recall for a single condition carries a 95% margin of up to about 9 percentage points. Also, impurity based feature importance can be biased; permutation importance would be a cleaner check.

#### Comparison of All Methods

All seven methods were scored with the same evaluation script after verifying identical test sequences and labels (2,000 sequences per length). Trained models used 10,000 training sequences, while chi square and the Dirichlet Bayes factor required no training. The table below shows results at 5,000 spins, where every method flagged between 4.5% and 7.5% of fair wheels in the standard experiment.

| Method | Standard ROC AUC (95% interval) | Recall | FPR | Matched TV ROC AUC (95% interval) |
| --- | --- | ---: | ---: | --- |
| Chi square | 0.863 (0.847 to 0.879) | 67.9% | 5.5% | 0.748 (0.727 to 0.771) |
| Dirichlet Bayes factor | 0.861 (0.844 to 0.877) | 67.0% | 5.8% | 0.744 (0.723 to 0.767) |
| Gaussian Naive Bayes | 0.863 (0.846 to 0.879) | 68.1% | 5.5% | 0.746 (0.725 to 0.769) |
| Logistic regression, lifted | 0.863 (0.847 to 0.880) | 67.0% | 4.5% | 0.745 (0.723 to 0.768) |
| Logistic regression, raw | 0.482 (0.457 to 0.509) | 18.8% | 7.5% | 0.506 (0.482 to 0.531) |
| Random forest, raw | 0.870 (0.853 to 0.886) | 71.3% | 6.1% | 0.754 (0.733 to 0.775) |
| Random forest, sorted | 0.878 (0.862 to 0.893) | 72.0% | 5.4% | 0.769 (0.749 to 0.790) |

#### Cross Model Analysis

Overall performance was similar across most methods. At 5,000 spins, six of the seven methods landed between 0.86 and 0.88 ROC AUC with overlapping 95% confidence intervals. The sorted forest led both experiments, beating chi square by 0.015 in standard and 0.021 in matched TV, though a paired AUC test would be needed to confirm statistical significance. In our simulation, the counts contain all available information, and chi square, Naive Bayes, and lifted logistic regression already extract most of it. Sequence length mattered far more than model choice: at 50 spins, every method sat near a coin flip (0.48 to 0.56 ROC AUC).

**Raw logistic regression did not work.** Logistic regression on raw frequencies hovered around 0.50 ROC AUC at every length. A linear model assigns one fixed weight per number, which fails when the favored numbers change every sequence. Both feature transformations address this issue differently: feature lifting captures the magnitude of deviations from 1/37 while keeping outcome identity, whereas sorting the frequencies for the forest removes dependence on outcome identity altogether. Gaussian Naive Bayes still reached 0.863 on raw frequencies because fitting separate variances for each class lets it detect the extra spread in biased sequences even as the favored numbers shift.

**The forests stood out most when one number was favored.** At 5,000 spins, false positive rates were close across working models (4.5% to 6.1%), making recall comparisons useful. Forests caught a 25% boost on one number in 46% to 47% of cases versus 22% to 25% for chi square, Dirichlet, Naive Bayes, and lifted logistic regression. On a 50% boost to one number, forests hit 100% recall versus 82% to 86% for the other four. Because those four pool evidence across all 37 numbers, random noise from the other 36 outcomes can dilute a spike on a single number, whereas a forest can split directly on the largest frequency. When five numbers were favored, the reverse happened slightly: the methods that sum over all numbers led 21% to 22% vs. 18% on a 10% boost, and 99% to 100% vs. 96% to 99% on a 25% boost. Summing across all numbers naturally fits a bias spread across multiple outcomes.

| Recall at 5,000 spins | Forests | Chi square, Dirichlet, Naive Bayes, and lifted logistic regression |
| --- | ---: | ---: |
| One number, 25% increase | 46% to 47% | 22% to 25% |
| One number, 50% increase | 100% | 82% to 86% |
| Five numbers, 10% increase | 18% | 21% to 22% |
| Five numbers, 25% increase | 96% to 99% | 99% to 100% |

**Training size.** At 1,000 spins, Naive Bayes (0.712) and lifted logistic regression (0.709) hit about 0.71 ROC AUC with only 100 training sequences, matching `rf_sorted` (0.714) and beating `rf_raw` (0.581) by a wide margin. Chi square reached 0.739 with zero training data. Naive Bayes and lifted logistic regression plateaued around 0.738, level with chi square. Only the forests passed chi square, requiring 5,000 or more training sequences (0.753 and 0.759 at 10,000). Good feature representations sharply cut down how much training data a model needs.

**Matched total variation.** Every working method caught one favored number much more easily than five at the same TV distance. At 5,000 spins and TV = 0.0135, recall ran 82% to 99% for one favored number versus 28% to 42% for five. Trained models flagged roughly 10% to 11% of fair wheels here compared to about 6% for chi square and Dirichlet, so these recall numbers illustrate the pattern within each method rather than ranking models against each other. ROC AUC, which does not depend on the threshold, ranged from 0.744 to 0.769 across all working methods.

**Thresholds and limitations of the comparison.** Statistical baselines targeted a 5% validation FPR, while supervised models maximized validation accuracy. Between 50 and 1,000 spins, those cutoffs produced FPRs anywhere from 3% to 78%, so comparisons on short sequences rely strictly on ROC AUC. All findings come from simulations assuming independent spins and static probabilities, and with 125 biased test sequences per condition, small gaps of a few percentage points should be read with caution.

## Conclusion

We tested how statistical baselines and supervised machine learning models separate fair roulette wheels from biased ones. Observing more spins had the biggest impact on detection across every experiment, while feature lifting and frequency sorting made supervised classifiers far more effective. At 5,000 spins, the sorted random forest posted the highest observed ROC AUC (0.878), though chi square, the Dirichlet Bayes factor, Gaussian Naive Bayes, and lifted logistic regression all remained competitive. Concentrated biases on a single number were consistently easier to detect than the same total probability shift spread across five numbers. Next steps would include testing these models on real casino spin logs and handling biases that drift over time.

## Task Allocation

* **Arturo:** Data generation, experimental design, and exploratory data analysis.
* **John:** Chi square and Dirichlet Bayesian baselines, calibration, and statistical analysis.
* **Anis:** Gaussian Naive Bayes, logistic regression, feature lifting, hyperparameter tuning, and experimental analysis.
* **Esteban:** Random forest, feature sorting, common evaluation framework, and comparison of all methods.

## References

Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5 to 32.

Pearson, K. (1900). On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling. *The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science*, 50(302), 157 to 175.

## Code and Data

All code, the generated dataset, the prediction files of every method and the results are in this repository: https://github.com/Arturo6PR/roulette-bias-detection
