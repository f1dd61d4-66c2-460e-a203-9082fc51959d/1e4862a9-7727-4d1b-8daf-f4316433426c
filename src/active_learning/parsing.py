from .classification_acquisition import acq_BALD, acq_var_ratio, acq_max_entropy, acq_mean_std, acq_random
from .regression_acquisition import acq_predictive_variance_mean, acq_predictive_variance_prod

ACQUISITION_FUNCTIONS = {
    "acq_BALD": acq_BALD,
    "acq_var_ratio": acq_var_ratio,
    "acq_max_entropy": acq_max_entropy,
    "acq_mean_std": acq_mean_std,
    "acq_random": acq_random,
    "acq_predictive_variance_mean": acq_predictive_variance_mean,
    "acq_predictive_variance_prod": acq_predictive_variance_prod,
}

ACQUISITION_FUNCTION_NAMES = {
    "acq_BALD": "BALD",
    "acq_var_ratio": "Var Ratios",
    "acq_max_entropy": "Max Entropy",
    "acq_mean_std": "Mean STD",
    "acq_random": "Random",
    "acq_predictive_variance_mean": "Predictive variance",
}

ACQUISITION_FUNCTION_COLORS = {
    "acq_BALD": "red",
    "acq_var_ratio": "blue",
    "acq_max_entropy": "green",
    "acq_mean_std": "purple",
    "acq_random": "orange",
    "acq_predictive_variance_mean": "brown",
    "acq_predictive_variance_prod": "cyan",
}

def parse_acquisition_function(name):
    return ACQUISITION_FUNCTIONS[name]

def parse_acquisition_function_list(names):
    return [parse_acquisition_function(name) for name in names.split(",")]
