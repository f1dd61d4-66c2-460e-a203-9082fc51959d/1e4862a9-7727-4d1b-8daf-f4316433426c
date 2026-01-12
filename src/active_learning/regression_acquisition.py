import torch

from .classification_acquisition import acq_random

def acq_predictive_variance_mean(X, model):
  _, vars = model.predict(X)
  return torch.mean(vars, dim=-1)

def acq_predictive_variance_prod(X, model):
  _, vars = model.predict(X)
  return torch.prod(vars, dim=-1)

REGRESSION_ACQUISITION_FUNCTIONS = {
  "acq_predictive_variance_mean": acq_predictive_variance_mean,
  "acq_predictive_variance_prod": acq_predictive_variance_prod,
  "acq_random": acq_random,
}

REGRESSION_ACQUISITION_FUNCTION_NAMES = {
  "acq_predictive_variance_mean": "Pred Var Mean",
  "acq_predictive_variance_prod": "Pred Var Prod",
  "acq_random": "Random",
}

REGRESSION_ACQUISITION_FUNCTION_COLORS = {
  "acq_predictive_variance_mean": "brown",
  "acq_predictive_variance_prod": "cyan",
  "acq_random": "orange",
}

def parse_regression_acquisition_function(name):
    return REGRESSION_ACQUISITION_FUNCTIONS[name]

def parse_regression_acquisition_function_list(names):
    return [parse_regression_acquisition_function(name) for name in names.split(",")]
