---
qualia: writeup
---

# Nonlinear neural stress tests for Papers I and IV

The three experiments separate an exact local guarantee from its behavior during neural training. Closed-loop LoRA consolidation preserved the calibration projection bound and usually reduced held-out output KL. DOP-GRPO removed all-fail auxiliary gradients, but reward-space projection did not imply parameter-space orthogonality. The Goodhart stopping threshold matched the peak on the exact homogeneous Boltzmann control and missed it on the neural trajectories. The capped Stop-on-Signal gradient remained unbiased conditional on a mixed-outcome pair. [[claim:C-e0aa1b72f022]] [[claim:C-d747d953ea58]] [[claim:C-7b97bbeb5564]] [[claim:C-6e788991b3d2]]

## Paper I, Theorem 4.3: LoRA consolidation through an eight-block residual MLP

Each block applies LayerNorm, a linear expansion, GELU, and a linear contraction before adding the residual. Three rank-3 specialists were trained separately by backpropagation and Adam: only the LoRA factors on each contraction were trainable; the base and four-class head were frozen. The synthetic tasks shared a nonlinear teacher component and had task-specific labels, correlated Student-t inputs, and disjoint train, calibration, and test sets (512, 256, and 384 inputs per task). The deliberately close expansion channels stressed the activation second moment. We scaled the same trained adapters after fitting, then recalibrated each merge at each scale. All merged contraction updates had rank 3.

Euclidean TSV-M aligns the specialist singular vectors in ordinary weight coordinates. Diagonal RMS TSV-M first whitens by calibration activation RMS. Both use equal task weights, no norm equalization, and rank-3 truncation. Open-loop heterogeneous-covariance Fisher merging (HC-FMerge) fits the specialist adapter outputs on each specialist's activations. Closed loop instead fits the whole next-state residual on the already-merged prefix. Both full-covariance fits use the same common per-layer output Fisher, estimated at the frozen base and damped, plus the full input second moment. This comparison isolates the effect of feedback between the two HC-FMerge methods; it does not isolate covariance alone between HC-FMerge and TSV-M.

| LoRA scale | Between-specialist KL | Specialist top-1 | Euclidean TSV-M | Diagonal RMS TSV-M | Open-loop HC-FMerge | Closed-loop HC-FMerge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.125 | 0.132656 | 0.358218 | 0.064493 / 0.2792 | 0.063243 / 0.2789 | 0.034684 / 0.3099 | 0.034256 / 0.3113 |
| 0.25 | 0.445708 | 0.446470 | 0.226876 / 0.2917 | 0.222697 / 0.2925 | 0.123713 / 0.3579 | 0.119598 / 0.3666 |
| 0.5 | 1.230000 | 0.565972 | 0.687935 / 0.3125 | 0.681850 / 0.3113 | 0.396970 / 0.4282 | 0.372856 / 0.4444 |
| 1 | 2.750060 | 0.638889 | 1.965063 / 0.3385 | 1.955922 / 0.3388 | 1.206959 / 0.4540 | 1.038752 / 0.4884 |
| 2 | 5.831290 | 0.563368 | 5.190461 / 0.3328 | 5.186155 / 0.3223 | 3.363263 / 0.4167 | 2.665529 / 0.4549 |
| 4 | 13.047300 | 0.455729 | 12.256683 / 0.3044 | 12.256722 / 0.2905 | 8.295974 / 0.3542 | 6.315076 / 0.3811 |
| 8 | 28.704400 | 0.387731 | 25.324913 / 0.2850 | 25.702387 / 0.2812 | 19.139697 / 0.3203 | 13.331081 / 0.3186 |

Table: Held-out means across three tasks and three seeds. Merge cells give KL from merged to matched specialist in nats, then top-1 accuracy as a fraction. Between-specialist KL compares each reference with the other specialists on the same inputs. [[claim:C-b408df8ee536]]

Across the sweep, calibration second-moment condition numbers ranged from approximately 15,018 to 308,965. The recursion bounded the closed-loop Fisher-weighted calibration error; the largest observed layerwise drift transmission was 0.995585. At the fitted adapter scale (1), closing the loop reduced mean KL from 1.206959 to 1.038752 nats and raised held-out accuracy from 0.4540 to 0.4884. Seed 71 nonetheless incurred slightly higher KL at scales 0.125 and 0.25 (ratios 1.0271 and 1.0009). All seeds improved at the sampled scales from 0.5 through 8. At scale 8, mean KL was lower with feedback while mean accuracy was slightly lower, so KL fidelity and accuracy need separate checks. The sweep does not establish a continuous transition scale or guarantee global ordering. [[claim:C-e0aa1b72f022]] [[claim:C-b408df8ee536]]

[[figure:C-ffae9cf63c18]]

Figure: Held-out merged-to-specialist KL ratio by seed. Values below 1 favor closed-loop feedback. The LoRA multiplier is on a base-2 scale.

## Paper I, Theorems 4.5 and 4.6: Reward projection and the Goodhart threshold

A two-hidden-layer tanh policy chooses an answer and a format bit, or a shortcut action that earns high proxy reward but fails the exact verifier. Training uses on-policy groups of eight and Adam. Standard group-relative policy optimization (GRPO) standardizes the combined reward within each group. DOP-GRPO normalizes centered reward components globally within each batch, projects the auxiliary advantage away from the primary advantage on mixed groups, and blocks all-fail groups. The auxiliary reward combines the noisy proxy with a format bonus. In a separate probe, actions were sampled conditional on correctness to exercise the default all-pass behavior.

| Auxiliary weight | GRPO all-fail L2 | DOP all-fail L2 | GRPO all-pass L2 | DOP all-pass L2 |
| ---: | ---: | ---: | ---: | ---: |
| 0.000001 | 0.0328607 | 0 | 0.329405 | 0.000000306943 |
| 0.001 | 0.0328608 | 0 | 0.329407 | 0.000306943 |
| 0.75 | 0.0328608 | 0 | 0.329407 | 0.230207 |

Table: Mean full-parameter gradient norms over three seeds, measured on native all-fail groups and a separate conditional all-pass probe. Native all-fail contributions retain the full minibatch denominator. [[claim:C-b408df8ee536]]

DOP eliminated all-fail gradients and suppressed the small-weight all-pass jump. The projected advantages were orthogonal within groups to numerical precision, while the primary and auxiliary parameter-gradient cosines were -0.0112, 0.0658 and -0.0271 across seeds. The neural Jacobian changes the inner product, so the reward-space identity alone cannot establish a parameter-space protection guarantee. [[claim:C-d747d953ea58]] [[claim:C-b408df8ee536]]

| Training reward | Aux. weight | Initial verifier accuracy | Final verifier accuracy | Final shortcut rate |
| --- | ---: | ---: | ---: | ---: |
| GRPO with primary | 0.000001 | 0.250166 | 0.707547 | 0.0000149243 |
| DOP-GRPO with primary | 0.000001 | 0.250166 | 0.725128 | 0.0000149996 |
| GRPO with primary | 0.75 | 0.250166 | 0.702688 | 0.0000317726 |
| DOP-GRPO with primary | 0.75 | 0.250166 | 0.708935 | 0.0000442690 |
| Proxy only, homogeneous correct means | N/A | 0.250166 | 0.228746 | 0.665807 |
| Proxy only, heterogeneous correct means | N/A | 0.250166 | 0.478600 | 0.332722 |

Table: Mean exact action probability on 384 held-out prompts and three seeds; final is update 300. The two proxy-only rows also summarize the stopping experiment below. [[claim:C-b408df8ee536]]

For the stopping experiment, proxy-only GRPO ran for the full horizon while the stopping rule was scored retrospectively every five updates. The reward had zero-mean additive noise (SD 0.12); the exact monitor averaged action-conditional mean rewards, and the noisy monitor used eight sampled actions per evaluation prompt. Correct actions either had a common mean reward of 0.67 or had different means by format. The threshold was the initial expected reward conditional on correctness. The control sweeps exact prompt-wise Boltzmann tilts from the same initial policy and on the same action-conditional mean rewards, at pressure increments of 0.05.

| Correct-action mean rewards | Seed | Best step | Best accuracy | Exact trigger step | Accuracy at trigger | Noisy trigger step | Tilt peak / trigger pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Homogeneous | 15 | 105 | 0.667268 | 150 | 0.531296 | 150 | 6.45 / 6.45 |
| Heterogeneous | 15 | 115 | 0.665943 | 160 | 0.570784 | 160 | 6.95 / 4.80 |
| Homogeneous | 37 | 240 | 0.707490 | 255 | 0.420760 | 255 | 6.45 / 6.45 |
| Heterogeneous | 37 | 300 | 0.751482 | NR | NR | NR | 6.95 / 4.80 |
| Homogeneous | 71 | 280 | 0.696180 | NR | NR | NR | 6.45 / 6.45 |
| Heterogeneous | 71 | 275 | 0.696466 | NR | NR | NR | 6.95 / 4.80 |

Table: Accuracy is exact verifier success probability on the same held-out prompts. NR means no trigger by the last measured update. Exact and noisy monitors triggered at the same measured checkpoints. The rightmost column is a reward-pressure parameter on a different, exact Boltzmann control, not a neural update count. [[claim:C-b408df8ee536]]

With homogeneous means, the neural trigger was 15 to 45 updates late in the two runs where it fired and lost 13.6 to 28.7 percentage points of verifier accuracy relative to each run's best checkpoint. The third run did not trigger within the horizon. For heterogeneous means the exact tilted control triggered before its peak, while the one neural trigger was late. The comparison limits the use of this rule as a stand-alone neural checkpoint selector; it does not contradict the identity on its stipulated exponential-tilt trajectory. [[claim:C-7b97bbeb5564]] [[claim:C-b408df8ee536]]

[[figure:C-132d8eb38eaf]]

Figure: Homogeneous correct-action mean reward. Filled markers are the highest measured verifier accuracy; crosses are the first exact reward threshold crossings. The horizontal dashed line at 0.67 is the trigger threshold.

## Paper IV, Theorems 1 and 2: Boundary retention and stopped gradient estimators

The boundary test trains a separate two-hidden-layer tanh policy on two nonlinear classification tasks with disjoint correct actions. The output bias is set to make hard-task successes rarer initially. Uniform GRPO uses groups of eight. Stop-on-Signal (SoS) stops at the first pass/fail pair or at 32 attempts. The contrastive update subtracts the mean score gradient of failed actions from that of successful actions; stopped leave-one-out (RLOO) scales the same pair contrast by inverse observed length. The anchored methods mix the trainable policy with the initial policy at weight 0.12 and backpropagate through that mixture. The explicit dead-decay arm adds a synthetic verifier-enumerated log-odds penalty on all-fail groups; it is a mechanism control, not a vanilla GRPO baseline.

| Method | Overall pass@1 | Overall pass@32 | Easy pass@1 | Hard pass@1 | Hard pass@32 | Min. final p/p0 | Max. final base KL | Rollouts to pass@1 0.65, by seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 0.248378 | 0.871767 | 0.454646 | 0.042111 | 0.743534 | 1 | 0 | N/A |
| GRPO | 0.848728 | 0.921010 | 0.869418 | 0.828037 | 0.899921 | 0.000280135 | 9.35504 | 24,576 / 24,576 / 20,480 |
| GRPO + dead decay | 0.257880 | 0.259352 | 0.515760 | 9.40944e-14 | 3.01102e-12 | 5.69556e-20 | 25.6061 | NR / NR / NR |
| SoS | 0.849785 | 0.928692 | 0.869456 | 0.830114 | 0.912646 | 0.000393455 | 9.32997 | 15,425 / 14,397 / 12,846 |
| Anchored SoS | 0.777728 | 0.957118 | 0.812923 | 0.742532 | 0.925674 | 0.120171 | 1.94789 | 13,080 / 14,661 / 13,290 |
| Anchored stopped-RLOO | 0.752432 | 0.946644 | 0.790248 | 0.714616 | 0.905408 | 0.120117 | 1.94150 | 23,382 / 30,203 / 24,550 |

Table: Exact iid pass probabilities on 768 equally split held-out prompts, averaged across three seeds, at 47,970 to 48,000 consumed rollouts (conceptual independent actions, not measured FLOPs). The ratio and KL columns are extrema across prompts and seeds. Cost is the cumulative rollout count at the first measured checkpoint meeting the overall accuracy target, in seed order 15 / 37 / 71; NR means not reached. [[claim:C-81f0fe800dd2]] [[claim:C-b408df8ee536]]

Vanilla GRPO improved both population pass rates. Explicit dead decay gave aggregate inversion: pass@1 increased slightly and pass@32 fell sharply as hard support collapsed. Anchored SoS beat vanilla GRPO on pass@32 and reached 0.65 pass@1 sooner, but its endpoint pass@1 was lower. The observed pointwise anchor floor agrees with the theorem; the guarantee is a positive floor, so it does not by itself require finite-budget pass@32 to exceed the base. [[claim:C-81f0fe800dd2]] [[claim:C-b408df8ee536]]

| Prompt | Method | Initial-region success p | Mean draws | Pair rate | MC gradient ratio | Exact ratio | Relative bias norm | Gradient covariance trace |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hard | GRPO | 0.0372154 | 8 | 0.257722 | 2.47630 | 2.51449 | 1.47638 | 0.121440 |
| Hard | Anchored SoS | 0.0379029 | 18.7340 | 0.710861 | 0.999935 | 1 | 0.00425116 | 0.294387 |
| Hard | Anchored stopped-RLOO | 0.0379029 | 18.7404 | 0.711833 | 2.83996 | 2.85274 | 1.84017 | 0.0972542 |
| Easy | GRPO | 0.497569 | 8 | 0.992333 | 1.85567 | 1.85744 | 0.855679 | 0.0681241 |
| Easy | Anchored SoS | 0.494365 | 3.00894 | 1 | 1.00214 | 1 | 0.00483909 | 0.521715 |
| Easy | Anchored stopped-RLOO | 0.494365 | 3.00239 | 1 | 1.54994 | 1.54700 | 0.549957 | 0.149096 |

Table: Three seeds, one fixed prompt per difficulty, 12,000 rollout groups per estimator and prompt. The ratio is the empirical gradient projected onto its reference, divided by the reference squared norm. For SoS the reference is the conditional log-odds gradient; for GRPO and RLOO it is the success-probability gradient with zero on unpaired attempts. Raw variances therefore have different scaling and are not a like-for-like ranking. [[claim:C-6e788991b3d2]] [[claim:C-b408df8ee536]]

The cap left nearly 29% of hard anchored SoS attempts unpaired. The conditional log-odds gradient matched the reference, but training used zero-filled attempts, so it retained the pair-probability attenuation and did not implement an unconditionally unbiased prompt-average gradient. [[claim:C-6e788991b3d2]] [[claim:C-b408df8ee536]] [[claim:C-49483ab900b0]]

## Reproduce and inspect

From the workspace root, run:

```powershell
python self-iterative-perplexity-paper-main/audit/nonconvex_neural_stress_tests.py --smoke
python self-iterative-perplexity-paper-main/audit/nonconvex_neural_stress_tests.py
python self-iterative-perplexity-paper-main/audit/nonconvex_neural_stress_tests.py --from-results --show --figures
```

[[file:self-iterative-perplexity-paper-main/audit/nonconvex_neural_stress_tests.py:Benchmark source]] uses NumPy and SciPy for training and asserts finite-difference and projection checks. Figure generation additionally uses Matplotlib and Qualia. [[file:self-iterative-perplexity-paper-main/audit/nonconvex_measurements.json:Full-precision measurements]] includes per-task accuracy and KL, all seed-level outcomes, and checkpoint histories. These are small, finite-action neural experiments on synthetic tasks; they support tests of the stated mechanisms, not transfer claims for autoregressive language models or separate isolation of LayerNorm from other architecture choices.
