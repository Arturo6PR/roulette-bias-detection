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

*Section ready for the classical machine learning methods.*

## Random Forest Methodology

*Section ready for the random forest method.*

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

![Recall and ROC-AUC for the statistical baselines](results/figures/statistical_baselines.png)

The matched-TV experiment was harder because spreading the same total probability change across five outcomes made each individual deviation smaller. At 5,000 spins, chi-square recall was 43.0% in the matched-TV experiment, compared with 67.9% in the standard experiment. For the weakest matched five-number biases, recall remained 2.4% at 5,000 spins, while both methods detected the strongest standard biases almost perfectly.

Chi-square was slightly stronger than the Dirichlet method at most longer sequence lengths, but the differences were small. Both methods summarize global departure from uniformity, and the selected symmetric Dirichlet model produced a score ordering very similar to the Pearson statistic. The close results provide a useful consistency check: the frequentist and Bayesian formulations reached nearly the same empirical conclusion on these data.

The observed test false-positive rates ranged from 3.3% to 6.9% across methods, experiments and lengths. This variation is expected with a finite test sample even though the thresholds targeted 5% on validation data. We did not adjust any settings after observing the test results.

*The team-wide comparison with Naive Bayes, logistic regression and random forest will be added after all prediction files are combined with the common evaluation script.*

## Conclusion

*Section ready for the final conclusions.*

## Task Allocation

*Section ready for the final task summary.*
