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

We used Pearson's chi-square test and a Dirichlet Bayes factor as training-free baselines. Both methods operate on the 37 raw counts rather than the relative-frequency features. They test whether an entire sequence is consistent with a uniform wheel; they do not predict the next spin or identify a physical cause of bias.

### Pearson chi-square baseline

Let $n_i$ be the observed count for roulette outcome $i$, let $N=\sum_{i=1}^{37}n_i$ be the sequence length and let $p_i$ be the true probability of that outcome. We tested

$$
H_0:p_i=\frac{1}{37}\text{ for every }i
$$

against the general alternative that at least one probability differs from $1/37$. Under $H_0$, every outcome has expected count $E_i=N/37$. Pearson's statistic is

$$
\chi^2=\sum_{i=1}^{37}\frac{(n_i-E_i)^2}{E_i}.
$$

The counts must sum to $N$, so only 36 counts can vary independently and the analytical reference distribution has 36 degrees of freedom. We calculated the upper-tail p-value as $P(\chi^2_{36}\geq\chi^2_{\mathrm{observed}})$. A small p-value indicates that the observed deviations would be unusual for a fair wheel. Failing to reject $H_0$ does not prove that the wheel is fair; a short sequence or weak bias can produce insufficient evidence.

The usual chi-square approximation can be inaccurate when expected counts are small. In this experiment, the expected count per outcome was 1.35 at 50 spins and 2.70 at 100 spins. We therefore generated 10,000 independent fair-wheel sequences at each length and calculated an empirical null distribution. We used another independent set of 10,000 simulations to check the false-positive rates of both the analytical and empirical 5% thresholds. We also implemented the upper-tail Monte Carlo p-value

$$
p_{\mathrm{MC}}=
\frac{1+\sum_{b=1}^{B} I(\chi_b^2\geq\chi_{\mathrm{observed}}^2)}
{B+1},
$$

where $B$ is the number of null simulations and $I(\cdot)$ equals one when its condition is true and zero otherwise. The plus-one correction prevents a simulated p-value of zero. For the final classifier, we used the 95th percentile of the fair validation scores separately at each sequence length. This placed the two statistical baselines at a common target false-positive rate of 5%.

![Empirical and analytical chi-square null distributions](output/figures/chi_square_null_distributions.png)

### Dirichlet Bayesian baseline

A roulette sequence follows a categorical model at the spin level and a multinomial model after the spins are summarized as counts. Under the fair model $H_0$, the probability vector is fixed at $\mathbf p_0=(1/37,\ldots,1/37)$. Under the alternative $H_1$, we assigned the unknown probability vector a symmetric Dirichlet prior,

$$
\mathbf p\mid H_1\sim\mathrm{Dirichlet}(\alpha,\ldots,\alpha).
$$

The prior treats every roulette number symmetrically. The parameter $\alpha$ is the prior contribution per outcome and the total prior concentration is $37\alpha$. Because the Dirichlet distribution is conjugate to the multinomial likelihood, the posterior parameters and posterior mean are

$$
\alpha_i^{\mathrm{posterior}}=\alpha+n_i,
\qquad
E[p_i\mid\mathbf n]=\frac{\alpha+n_i}{37\alpha+N}.
$$

We classified sequences using the Bayes factor $BF_{10}$, which compares the marginal likelihood of the Dirichlet alternative with the likelihood of the fixed uniform model. The multinomial coefficient is identical under the two models and cancels from the ratio. We calculated

$$
\log BF_{10}
=\log\Gamma(37\alpha)-\log\Gamma(N+37\alpha)
+\sum_{i=1}^{37}\left[\log\Gamma(n_i+\alpha)-\log\Gamma(\alpha)\right]
+N\log 37.
$$

We evaluated this expression with `scipy.special.gammaln` because direct gamma-function calculations would overflow for long sequences. Higher log Bayes factors provide stronger evidence for a nonuniform wheel.

Bayes factors can be sensitive to the prior. We evaluated $\alpha\in\{0.1,0.5,1,2,10\}$ using validation data only. For every candidate and sequence length, we set the decision threshold to the 95th percentile of the fair validation scores and measured recall on the biased validation sequences. We selected $\alpha=10$ because it had the highest mean validation recall across the standard and matched-total-variation experiments. We then froze $\alpha$ and all length-specific thresholds before evaluating the test set. The calibrated threshold was not necessarily zero; calibration at a common false-positive rate was more appropriate for comparing the methods.

![Dirichlet prior sensitivity on validation data](output/figures/dirichlet_prior_sensitivity.png)

### Evaluation and training-set size

For each method, a larger continuous score indicated stronger evidence of bias. We calculated accuracy, precision, recall, F1, false-positive rate and ROC-AUC. Accuracy and F1 summarize thresholded classifications, while ROC-AUC evaluates the ranking over all possible thresholds. Recall at the calibrated 5% false-positive rate was the main operating-point comparison.

These baselines do not estimate parameters from labeled training sequences. The chi-square reference distribution follows from the null model, while the Dirichlet model uses a specified prior and validation-calibrated threshold. We therefore recorded `train_size=0` for both methods. Their results do not change across the team's training-set sizes, so they serve as horizontal references when the learned classifiers are evaluated with additional training data.

### Limitations of the statistical baselines

The analysis assumes independent spins from a probability distribution that remains constant throughout a sequence. It measures deviation from uniformity but cannot determine whether the cause is a physical wheel defect, data collection error or another mechanism. Power is low when sequences are short or biases are weak. The Bayes factor also depends on the prior family and concentration; $\alpha=10$ was the best candidate within the prespecified grid, not a universal value for every roulette application. Finally, the simulations cover the bias patterns used in this project and do not represent every possible nonuniform roulette distribution.

## Naive Bayes and Logistic Regression Methodology

We implemented Gaussian Naive Bayes and logistic regression to investigate how classical machine learning models could distinguish fair from biased roulette wheels. Both models initially used the 37 observed relative frequencies as input features. Beyond comparing the performance of these two classifiers, we wanted to explore how changing the feature representation could improve their ability to detect bias.

### Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classification model based on Bayes' theorem. The model assumes that the features are conditionally independent given the class. Let $\mathbf{x}$ be the feature vector, $d=37$ its dimension and $c$ the class label. Under this assumption, the class-conditional density is expressed as

$$
p(\mathbf{x}\mid y=c,\boldsymbol{\theta})=\prod_{j=1}^{d}p(x_j\mid y=c,\boldsymbol{\theta}_{jc})
$$

For Gaussian Naive Bayes, each feature is assumed to follow a Gaussian distribution within each class. The model estimates a mean and a variance for each of the 37 frequency features, separately for the fair and biased classes. Based on these estimated distributions, we obtained the posterior probability that a given sequence belongs to the biased class.

What makes Gaussian Naive Bayes particularly interesting for our problem is its ability to capture differences in variance. Since the favored numbers are randomly selected for each biased sequence, the average frequency of each outcome across biased sequences is expected to remain close to the uniform probability. However, individual biased sequences tend to exhibit larger deviations from uniformity. By estimating a separate variance for each feature within each class, Gaussian Naive Bayes can account for these differences.

One limitation of this approach is the conditional independence assumption. Since the 37 relative frequencies must sum to one, the features are not independent. Despite this limitation, we wanted to investigate how well Gaussian Naive Bayes could distinguish the two classes.

### Logistic Regression

We then implemented logistic regression using the same 37 relative frequencies. Unlike Gaussian Naive Bayes, logistic regression directly models the probability that a sequence belongs to the biased class.

Before training the model, we standardized each feature using the mean and standard deviation estimated from the training set. The same transformation was applied to the validation and test sets to prevent data leakage.

Linear discriminant functions take the following form:

$$
g_i(\mathbf{x})=\mathbf{w}_i^\top\mathbf{x}+c_i
$$

Logistic regression models the probability of the positive class as

$$
P(y_i=+1)=f(\beta^\top x_i)
$$

where

$$
f(s)=\frac{e^s}{1+e^s}=\frac{1}{1+e^{-s}}
$$

In our implementation, we used labels 0 and 1, with 1 representing a biased wheel. The fitted model includes an intercept, which can be incorporated into the linear score by adding a constant feature.

An important limitation of logistic regression in our problem is its linear decision boundary. Since the favored numbers vary from one biased sequence to another, there is no consistent direction of change across the original features. A high frequency for a particular number may indicate bias in one sequence, while a different number may be favored in another. Consequently, assigning a fixed weight to each frequency makes it difficult for the model to distinguish the two classes.

This motivated us to investigate a different feature representation.

### Feature Lifting

To overcome this limitation, we applied feature lifting. For each observed frequency, we calculated its squared deviation from the theoretical probability of a fair roulette wheel:

$$
\phi_j(\mathbf{x})=\left(x_j-\frac{1}{37}\right)^2
$$

By squaring these deviations, we capture their magnitude regardless of whether the observed frequency is above or below the expected probability. The transformed feature vector still consists of 37 features, which we standardized before fitting a second logistic regression model. Although the decision boundary remains linear in the transformed feature space, it becomes nonlinear in the original frequency space.

An interesting connection can be made between this transformation and Pearson's chi-square statistic. By substituting $n_i=Nx_i$ into the chi-square expression, we obtain

$$
\chi^2=37N\sum_{i=1}^{37}\left(x_i-\frac{1}{37}\right)^2
$$

For a fixed sequence length, both approaches rely on squared deviations from the uniform probability. However, while the chi-square statistic assigns equal weight to these deviations, lifted logistic regression learns the weights from the training data.

Through this approach, we wanted to investigate whether an appropriate feature representation could make a simple linear classifier competitive with the statistical methods.

### Hyperparameter Tuning and Model Selection

For Gaussian Naive Bayes, we tuned the variance smoothing parameter, which adds a small positive term to the estimated variances to improve numerical stability. We considered ten values ranging from $10^{-9}$ to $1$ in powers of ten.

For both logistic regression models, we tuned the regularization parameter $C$, which represents the inverse of the regularization strength. Smaller values of $C$ impose a stronger penalty on the model coefficients. We considered the following values:

$$
C\in\{0.001,0.01,0.1,1,10,100,1000\}
$$

For each experimental configuration, we trained the models using the corresponding training subset and selected the hyperparameter that maximized validation ROC AUC. Once the best model was identified, we selected the classification threshold that maximized validation accuracy.

We repeated this process across five sequence lengths, five training sizes and two experimental settings. This resulted in 50 experimental configurations, 1,200 candidate model fits and 150 selected models.

The threshold-selection procedure was aligned with the random forest methodology following an initial evaluation using default thresholds. The final thresholds were determined exclusively from validation data. We evaluated the selected models on the test sets and exported their predictions to the common evaluation framework.

## Random Forest Methodology

A random forest is a group of decision trees. Each tree is trained on a bootstrap sample of the training sequences, and at each split it only looks at a random subset of the features. The forest averages the class probabilities of its trees. Averaging many deep trees lowers the variance of a single tree while keeping its ability to model nonlinear interactions (Breiman, 2001). We used the averaged probability of the biased class as the continuous score for the ROC analysis.

**Features**

The first version, `rf_raw`, uses the 37 relative frequencies in wheel order. We chose new favored numbers for every biased sequence, so a high frequency for a specific number, such as 17, carries no information from one sequence to the next. The forest has to learn that any number coming up too often is a sign of bias. We also tested a second version, `rf_sorted`, which uses the same 37 frequencies sorted from largest to smallest. Sorting removes which number came up most often and keeps how often it came up, so the features no longer depend on which numbers were favored. Neither version uses the metadata or the true probabilities.

**Tuning and thresholds**

For each experiment, sequence length and training size, we trained 24 settings on the training subset: 100 or 300 trees, a maximum depth of 8, 16 or no limit, a square root or half of the features at each split, and a minimum of 1 or 5 sequences per leaf. We kept the setting with the highest validation ROC AUC and broke ties toward the simpler forest. We then chose the decision threshold that gave the highest accuracy on the same validation set. Because the classes are balanced, this is the same as maximizing balanced accuracy. We scored the test set once, after every choice was fixed, and used seed 42 for every forest. A depth of 8 was chosen most often (31 of 60 runs), and `rf_sorted` chose at least 5 sequences per leaf in 24 of its 30 runs, which suggests the deeper forests were fitting noise.

**Common evaluation**

Every method is scored by the same code. It computes accuracy, precision, recall, F1, false positive rate, the confusion matrix and ROC AUC, with biased as the positive class. Before it computes anything, it checks that each method has one prediction for every test sequence and that the labels match the dataset. For each bias condition, we combined all 1,000 fair test sequences with the 125 biased test sequences from that condition. This makes recall and ROC AUC comparable across conditions, while the false positive rate stays the same as for the full test set. We also report 95% bootstrap intervals for ROC AUC, using 1,000 resamples of the test sequences.

## Experimental Results

### Statistical baseline calibration

The Monte Carlo study supported the analytical chi-square approximation in this simulation. The analytical 5% critical value was 50.998 for all sequence lengths. The empirical thresholds ranged from 50.64 to 51.00, and the false-positive rates on independent fair simulations stayed close to 5% even at 50 and 100 spins. This result does not remove the small-expected-count concern in general; it shows that the approximation behaved adequately for the particular uniform multinomial null studied here.

| Spins | Expected count | Analytical FPR | Empirical FPR |
| ---: | ---: | ---: | ---: |
| 50 | 1.35 | 4.63% | 5.12% |
| 100 | 2.70 | 4.63% | 5.18% |
| 500 | 13.51 | 5.01% | 4.88% |
| 1,000 | 27.03 | 5.28% | 5.31% |
| 5,000 | 135.14 | 4.66% | 4.89% |

The Dirichlet sensitivity analysis produced similar validation performance across the five candidate priors. Mean validation recall increased from 23.23% at $\alpha=0.1$ to 23.94% at $\alpha=10$, while the calibrated mean false-positive rate remained approximately 5%. The modest difference indicates that sequence length and bias strength affected detection more strongly than the prior choices in this grid.

### Statistical baseline test performance

After all settings were frozen, we scored the independent test set once. Both methods improved substantially as the number of spins increased. In the standard experiment, chi-square ROC-AUC increased from 0.555 at 50 spins to 0.863 at 5,000 spins. Its recall at the calibrated operating point increased from 8.3% to 67.9%. The Dirichlet method followed almost the same pattern, reaching ROC-AUC 0.861 and recall 67.0% at 5,000 spins.

| Experiment | Spins | Chi-square recall | Chi-square AUC | Dirichlet recall | Dirichlet AUC |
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

The matched-TV experiment was harder because spreading the same total probability change across five outcomes made each individual deviation smaller. At 5,000 spins, chi-square recall was 43.0% in the matched-TV experiment, compared with 67.9% in the standard experiment. For the weakest matched five-number biases, recall remained 2.4% at 5,000 spins, while both methods detected the strongest standard biases almost perfectly.

Chi-square was slightly stronger than the Dirichlet method at most longer sequence lengths, but the differences were small. Both methods summarize global departure from uniformity, and the selected symmetric Dirichlet model produced a score ordering very similar to the Pearson statistic. The close results provide a useful consistency check: the frequentist and Bayesian formulations reached nearly the same empirical conclusion on these data.

The observed test false-positive rates ranged from 3.3% to 6.9% across methods, experiments and lengths. This variation is expected with a finite test sample even though the thresholds targeted 5% on validation data. We did not adjust any settings after observing the test results.

### Gaussian Naive Bayes and Logistic Regression

**Hyperparameter sensitivity**

We first investigated the impact of hyperparameter selection in the standard experiment using 1,000 spins per sequence and 10,000 training sequences.

For Gaussian Naive Bayes, varying the variance smoothing parameter resulted in relatively small differences in validation ROC AUC. The highest validation AUC was approximately 0.7382, obtained with a variance smoothing value of $10^{-9}$.

![Gaussian Naive Bayes variance smoothing sensitivity](results/figures/classical_gnb_tuning.png)

For logistic regression, we observed an interesting difference between the two feature representations. Across all seven values of $C$, standardized logistic regression achieved a validation ROC AUC of approximately 0.498, whereas lifted logistic regression consistently achieved an AUC of approximately 0.739.

![Validation ROC AUC for standardized and lifted logistic regression across regularization values](results/figures/classical_lr_tuning.png)

Varying the regularization strength had very little impact on the performance of either logistic regression model in this configuration. However, changing the feature representation led to a substantial improvement. This suggests that the main limitation of logistic regression in our problem was not the choice of regularization parameter, but rather the original feature representation.

**Classification performance**

To further investigate the impact of feature lifting, we compared the test ROC curves of the three classifiers using the same experimental configuration.

![Test ROC curves for the three classical classifiers](results/figures/classical_test_roc.png)

Logistic regression trained on standardized frequencies achieved a test ROC AUC of 0.5041, indicating that the model had almost no ability to distinguish fair from biased sequences. This result was consistent with our reasoning regarding the limitations of a linear decision boundary when the favored numbers vary across sequences.

After applying feature lifting, the test ROC AUC increased to 0.7380, closely matching the performance of Gaussian Naive Bayes, which achieved an AUC of 0.7384.

| Model | Accuracy | Precision | Recall | F1 | FPR | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian Naive Bayes | 0.687 | 0.766 | 0.539 | 0.633 | 0.165 | 0.7384 |
| Standardized Logistic Regression | 0.519 | 0.711 | 0.064 | 0.117 | 0.026 | 0.5041 |
| Lifted Logistic Regression | 0.684 | 0.750 | 0.551 | 0.635 | 0.184 | 0.7380 |

*Test performance in the standard experiment with 1,000 spins and 10,000 training sequences.*

Although standardized logistic regression achieved a precision of 0.711, it correctly identified only 64 of the 1,000 biased test sequences. Its relatively high precision should therefore not be interpreted as strong classification performance. The differences in false positive rates also illustrate the importance of using ROC AUC when comparing the classifiers independently of their selected thresholds.

What we found interesting was that Gaussian Naive Bayes and lifted logistic regression achieved almost identical AUC values despite relying on different classification approaches. Gaussian Naive Bayes captures differences in the estimated class variances, while lifted logistic regression explicitly incorporates squared deviations from uniformity into its input features.

**Impact of sequence length**

One of the main objectives of this project was to investigate how the number of observed spins influences our ability to detect bias. We kept the training size fixed at 10,000 sequences and varied the sequence length from 50 to 5,000 spins.

![Test ROC AUC against sequence length with 10,000 training sequences](results/figures/classical_sequence_length.png)

We observed an improvement in the performance of Gaussian Naive Bayes and lifted logistic regression as the sequence length increased. Gaussian Naive Bayes achieved a test ROC AUC of approximately 0.534 with 50 spins, which increased to 0.863 with 5,000 spins. Lifted logistic regression followed almost the same pattern.

With a small number of spins, large deviations from uniformity can occur purely due to random variation. For a fixed underlying probability $p_i$, the sampling variance of the observed relative frequency is

$$
\mathrm{Var}(x_i\mid p_i)=\frac{p_i(1-p_i)}{N}
$$

As the sequence length increases, the observed frequencies provide more reliable estimates of the underlying probabilities, making deviations caused by bias easier to distinguish from random fluctuations.

In contrast, standardized logistic regression remained close to an AUC of 0.50 across all sequence lengths. Increasing the number of observations was therefore not sufficient to overcome the limitations of the original feature representation.

**Impact of training dataset size**

In addition to sequence length, we investigated whether increasing the number of training sequences could improve classification performance. For this experiment, we kept the sequence length fixed at 1,000 spins and varied the training size from 100 to 10,000 sequences.

![Test ROC AUC against training size with 1,000 spins per sequence](results/figures/classical_training_size.png)

Gaussian Naive Bayes and lifted logistic regression already achieved a test ROC AUC of approximately 0.71 with only 100 training sequences. Increasing the training size to 500 sequences improved their performance to approximately 0.73, after which the AUC largely stabilized.

When comparing these results with the impact of sequence length, we found that increasing the number of observed spins per wheel was more beneficial than increasing the number of training examples in the configurations considered.

This distinction is important because increasing the training size helps the model estimate its parameters more accurately, whereas increasing the sequence length provides more information about the underlying probability distribution of each individual wheel. Additional training examples cannot remove the sampling noise present in a short sequence.

**Matched total variation experiment**

We also evaluated the three classifiers in the matched total variation experiment. At 5,000 spins and 10,000 training sequences, Gaussian Naive Bayes and lifted logistic regression achieved AUC values of 0.746 and 0.745, respectively, compared with approximately 0.863 for both models in the standard experiment.

The weaker individual deviations in the five-number bias conditions made classification more challenging. Despite this decrease in performance, both models continued to achieve very similar results, while standardized logistic regression remained close to chance with an AUC of 0.506.

The close performance of Gaussian Naive Bayes, lifted logistic regression and chi-square across both experiments is consistent with their shared ability to capture deviations from uniformity.

**Limitations**

Gaussian Naive Bayes assumes independent Gaussian features, which is an approximation of the discrete and dependent frequencies in our dataset, particularly for short sequences. Lifted logistic regression also retains separate weights for each of the 37 outcomes, even though the favored numbers are randomly selected. Finally, both models were evaluated on simulated sequences under specific bias conditions. Further experiments using real roulette data would be necessary to assess how well these models generalize.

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

### Comparison of all methods

We scored all seven methods with the same evaluation code. Before computing any metric, the code checked that every method predicted the same 2,000 test sequences for each length and that the labels matched the dataset. The trained methods use 10,000 training sequences. Chi square and the Dirichlet Bayes factor need no training. The table shows the results at 5,000 spins, where every method flagged between 4.5% and 7.5% of fair wheels in the standard experiment.

| Method | ROC AUC, standard (95% interval) | Recall | False positive rate | ROC AUC, matched TV (95% interval) |
| --- | --- | ---: | ---: | --- |
| Chi square | 0.863 (0.847 to 0.879) | 67.9% | 5.5% | 0.748 (0.727 to 0.771) |
| Dirichlet Bayes factor | 0.861 (0.844 to 0.877) | 67.0% | 5.8% | 0.744 (0.723 to 0.767) |
| Gaussian Naive Bayes | 0.863 (0.846 to 0.879) | 68.1% | 5.5% | 0.746 (0.725 to 0.769) |
| Logistic regression, lifted | 0.863 (0.847 to 0.880) | 67.0% | 4.5% | 0.745 (0.723 to 0.768) |
| Logistic regression, raw | 0.482 (0.457 to 0.509) | 18.8% | 7.5% | 0.506 (0.482 to 0.531) |
| Random forest, raw | 0.870 (0.853 to 0.886) | 71.3% | 6.1% | 0.754 (0.733 to 0.775) |
| Random forest, sorted | 0.878 (0.862 to 0.893) | 72.0% | 5.4% | 0.769 (0.749 to 0.790) |

**Overall, the methods tied.** At 5,000 spins, six of the seven methods reached a ROC AUC between 0.86 and 0.88, and their 95% intervals overlap. The sorted forest had the highest value in both experiments, but its lead over chi square (0.015 in the standard experiment and 0.021 in the matched one) is smaller than the uncertainty from our test set. In our simulation the counts hold all the information in a sequence, and chi square, Naive Bayes and lifted logistic regression already use it well. The number of spins mattered far more than the choice of method: at 50 spins every method was close to a coin flip, with ROC AUC between 0.48 and 0.56.

**Raw logistic regression did not work.** Logistic regression on the raw frequencies stayed near a ROC AUC of 0.50 at every length. A linear model gives each number one fixed weight. We chose new favored numbers for every biased sequence, so a high frequency for number 17 is a sign of bias in one sequence and means nothing in the next, and no single set of weights can capture that. Both feature transformations address the variability in the identity of the favored numbers. Feature lifting captures the magnitude of deviations from uniformity, while sorting the frequencies removes the dependence on the identity of each outcome. Gaussian Naive Bayes used the raw frequencies and still reached 0.863. It fits a separate variance for each feature in each class, and frequencies vary more in biased sequences, so it picks up the extra spread even when the favored number changes.

**The forest won when one number was favored.** At 5,000 spins the false positive rates were close enough (4.5% to 6.1%, without raw logistic regression) to compare recall directly. The forests caught a 25% increase on one number in 46% to 47% of cases, while chi square, the Dirichlet Bayes factor, Naive Bayes and lifted logistic regression caught it in 22% to 25%. A 50% increase on one number was caught every time by the forests and in 82% to 86% of cases by the other four. These methods add up evidence from all 37 numbers, so the 36 normal numbers dilute the one that matters. The forest can split directly on the largest frequency. When five numbers were favored, the other methods were slightly ahead: a 10% increase on five numbers was caught in 18% of cases by the forests and 21% to 22% by the others, and a 25% increase in 96% to 99% against 99% to 100%. A sum over all numbers suits a bias that is spread over many numbers.

| Recall at 5,000 spins | Forests | Chi square, Dirichlet, Naive Bayes, lifted logistic regression |
| --- | ---: | ---: |
| One number, 25% increase | 46% to 47% | 22% to 25% |
| One number, 50% increase | 100% | 82% to 86% |
| Five numbers, 10% increase | 18% | 21% to 22% |
| Five numbers, 25% increase | 96% to 99% | 99% to 100% |

**Training size.** At 1,000 spins, Naive Bayes (0.712) and lifted logistic regression (0.709) already reached a ROC AUC near 0.71 with 100 training sequences, the same as the sorted forest (0.714) and far above the raw forest (0.581). Chi square reached 0.739 with no training at all. Naive Bayes and lifted logistic regression leveled off at about 0.738, level with chi square. Only the forests passed it, with 5,000 or more training sequences (0.753 and 0.759 at 10,000). Features that reduce the dependence on which number is favored learn much faster.

**Matched total variation.** Every working method found one favored number more easily than five with the same TV distance. At 5,000 spins and a TV distance of 0.0135, recall for one favored number was 82% to 99% across methods, and recall for five favored numbers was 28% to 42%. In this experiment the trained methods flagged about 10% to 11% of fair wheels, against about 6% for chi square and the Dirichlet Bayes factor, so these recall values show the pattern within each method and should not be used to rank the methods. ROC AUC, which does not depend on the threshold, was 0.744 to 0.769 for all working methods.

**Thresholds and limitations of the comparison.** The statistical baselines set their threshold for a 5% false positive rate on validation data. The trained methods used the threshold with the highest validation accuracy. At 50 to 1,000 spins these thresholds gave very different false positive rates, from 3% to 78%, so we compare methods at short lengths with ROC AUC only. Every result comes from our simulation, which assumes independent spins and fixed probabilities, and each bias condition has 125 biased test sequences, so differences of a few percentage points between methods are within the noise.

## Conclusion

*Section ready for the final conclusions.*

## Task Allocation

*Section ready for the final task summary.*

## References

L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5 to 32, 2001.
