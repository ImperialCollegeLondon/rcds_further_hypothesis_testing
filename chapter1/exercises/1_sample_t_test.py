# RCDS Advanced probability and statistical inference.
# Jesús Urtasun Elizari. ICL 2025 / 2026.
# Chapter 1. Parameter estimation and hypothesis testing.

# Import libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_1samp, t

# Random seed
np.random.seed(42)

# 1. SIMULATE COIN TOSSES .....................................................

n = 100
mu = 0.5
alpha = 0.05

# H0: The coin is fair (p = 0.5)
# H1 (two-sided): The coin is biased (p != 0.5)
# H1 (right-sided): The probability of heads is greater than 0.5

# Simulate a fair coin
observations = np.random.choice([0, 1], size = n, p = [0.5, 0.5])

# Alternatively, simulate an uneven coin
# observations = np.random.choice([0, 1], size = n, p = [0.3, 0.7])

# 2. PLOT HISTOGRAM  ..........................................................

plt.hist(observations, bins = 2, edgecolor = "black", alpha = 0.75)
plt.xticks([0.25, 0.75], ["Tails (0)", "Heads (1)"])
plt.title("Histogram of 100 coin tosses")
plt.xlabel("Outcome")
plt.ylabel("Frequency")
plt.show()

# 3. COMPUTE T-STATISTIC AND P-VALUE ..........................................

# Sample statistics
xbar = np.mean(observations)
std_dev_observed = np.std(observations, ddof = 1)
df = n - 1 # Degrees of freedom
print("\nSUMMARY STATISTICS")
print(f"Observed mean:             {xbar:.4f}")
print(f"Observed standard dev.:    {std_dev_observed:.4f}")

# Manual t-statistic
t_stat_manual = ((xbar - mu) / (std_dev_observed / np.sqrt(n)))

# Two-tailed p-value
p_value_manual = 2 * (1 - t.cdf(abs(t_stat_manual), df = df))

# Right-tailed p-value: H1: mean > mu
p_value_one_sided_manual = (1 - t.cdf(t_stat_manual, df = df))

print("\nMANUAL CALCULATIONS")
print(f"T statistic:               {t_stat_manual:.4f}")
print(f"Two-tailed p-value:        {p_value_manual:.4f}")
print(f"Right-tailed p-value:      {p_value_one_sided_manual:.4f}")

# 4. COMPUTE SCIPY T-TEST .....................................................

# SciPy returns a two-sided p-value by default
t_stat_scipy, p_value_scipy = ttest_1samp(observations, popmean = mu)

# Convert two-sided p-value to right-tailed p-value
p_value_one_sided_scipy = p_value_scipy / 2 if t_stat_scipy > 0 else 1 - p_value_scipy / 2

print("\nSCIPY CALCULATIONS")
print(f"T statistic (SciPy):       {t_stat_scipy:.4f}")
print(f"Two-tailed p-value:        {p_value_scipy:.4f}")
print(f"Right-tailed p-value:      {p_value_one_sided_scipy:.4f}")

# 5. PLOT TWO-TAILED T-DISTRIBUTION ...........................................

# Prepare axes
x = np.linspace(-5, 5, 1000)
t_dist = t.pdf(x, df = df)

# Plot t-distribution
plt.figure(figsize = (9, 5))
plt.plot(x, t_dist, label = f"t-distribution (df = {df})")

# Observed t-statistic
plt.axvline(t_stat_manual, color = "red", linestyle = "--", label = f"Observed t = {t_stat_manual:.2f}")
plt.axvline(-t_stat_manual, color = "red", linestyle = "--")

# Highlight both tails
plt.fill_between(x, 0, t_dist, where = (x >= abs(t_stat_manual)), color = "red", alpha = 0.3, label = "Two-tailed p-value")
plt.fill_between(x, 0, t_dist, where = (x <= -abs(t_stat_manual)), color = "red", alpha = 0.3)

plt.title("Two-tailed hypothesis test")
plt.xlabel("t-value")
plt.ylabel("Probability density")
plt.legend()
plt.show()


# 6. PLOT RIGHT-TAILED T-DISTRIBUTION .........................................

plt.figure(figsize = (9, 5))

plt.plot(x, t_dist, label = f"t-distribution (df = {df})")

# Observed t-statistic
plt.axvline(t_stat_manual, color = "red", linestyle = "--", label = f"Observed t = {abs(t_stat_manual):.2f}")

# Highlight right tail only
plt.fill_between(x, 0, t_dist, where = (x >= abs(t_stat_manual)), color = "red", alpha = 0.3, label = "Right-tailed p-value")

plt.title("Right-tailed hypothesis test (H1: mean > 0.5)")
plt.xlabel("t-value")
plt.ylabel("Probability density")
plt.legend()
plt.show()


# 7. INTERPRETATION ...........................................................

print("\nHYPOTHESIS TESTING")

if p_value_manual < alpha:
    print("Two-tailed test: Reject H0.")
    print("Evidence that the coin is biased.")
else:
    print("Two-tailed test: Fail to reject H0.")
    print("No evidence that the coin is biased.")


# 8. OPTIONAL EXTENSION: DICE ROLLS ...........................................

# # 1. SIMULATE DICE ROLLS ......................................................

# # Simulate fair die
# rolls = np.random.randint(1, 7, size = 100)

# # # Alternatively, simulate an uneven die
# # probabilities = [0.1, 0.1, 0.2, 0.2, 0.1, 0.3]
# # rolls = np.random.choice([1, 2, 3, 4, 5, 6], size = 100, p = probabilities)

# # 2. PLOT HISTOGRAM  ..........................................................

# # Plot histogram
# plt.hist(rolls, bins = np.arange(1, 8) - 0.5, edgecolor = "black", rwidth = 0.8)
# plt.xticks(range(1, 7))
# plt.xlabel("Dice face")
# plt.ylabel("Frequency")
# plt.title("Histogram of 100 dice rolls")
# plt.show()

# # Repeat sections 3-7 using:
# mu = 3.5
# observations = rolls
# n = len(observations)
# df = n - 1