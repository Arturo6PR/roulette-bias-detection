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

*Section ready for the random forest method.*

## Experimental Results

*Section ready for the shared results and model comparison.*

## Conclusion

*Section ready for the final conclusions.*

## Task Allocation

*Section ready for the final task summary.*
