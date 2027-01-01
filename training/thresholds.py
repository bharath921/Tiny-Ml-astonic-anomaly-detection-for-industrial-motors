"""One threshold rule for every model: mean + 3 standard deviations of log healthy error.

Reconstruction errors are positive and skewed, so the rule works on their logarithm. For
errors that follow a log-normal shape it passes about 99.9% of healthy windows. It uses the
spread of all healthy windows, where a 95th percentile of 15 windows rests on one or two.
"""
import numpy as np


def healthy_limit(errors, sigma=3.0):
    """Return the threshold for an array of healthy validation errors."""
    logs = np.log(np.maximum(np.asarray(errors, float), 1e-12))
    return float(np.exp(logs.mean() + sigma * logs.std(ddof=1)))
