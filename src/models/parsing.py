from .ClassificationCNN_Deterministic import ClassificationCNN_Deterministic
from .ClassificationCNN_MCDropout import ClassificationCNN_MCDropout
from .ClassificationCNN_MCDropoutFull import ClassificationCNN_MCDropoutFull
from .ClassificationCNN_TTA import ClassificationCNN_TTA
from .ClassificationCNN_MCDropoutAndTTA import ClassificationCNN_MCDropoutAndTTA
from .RegressionCNN_ExactLastLayer import RegressionCNN_ExactLastLayer
from .RegressionCNN_LRVILastLayer import RegressionCNN_LRVILastLayer
from .RegressionCNN_HRVILastLayer import RegressionCNN_HRVILastLayer
from .RegressionCNN_MFVILastLayerApprox import RegressionCNN_MFVILastLayerApprox
from .RegressionCNN_MFVILastLayerAnalytic import RegressionCNN_MFVILastLayerAnalytic
from .RegressionCNN_MFVI import RegressionCNN_MFVI

MODEL_NAMES = {
    "ClassificationCNN_Deterministic": ClassificationCNN_Deterministic,
    "ClassificationCNN_MCDropout": ClassificationCNN_MCDropout,
    "ClassificationCNN_MCDropoutFull": ClassificationCNN_MCDropoutFull,
    "ClassificationCNN_TTA": ClassificationCNN_TTA,
    "ClassificationCNN_MCDropoutAndTTA": ClassificationCNN_MCDropoutAndTTA,
    "RegressionCNN_ExactLastLayer": RegressionCNN_ExactLastLayer,
    "RegressionCNN_LRVILastLayer": RegressionCNN_LRVILastLayer,
    "RegressionCNN_HRVILastLayer": RegressionCNN_HRVILastLayer,
    "RegressionCNN_MFVILastLayerAnalytic": RegressionCNN_MFVILastLayerAnalytic,
    "RegressionCNN_MFVILastLayerApprox": RegressionCNN_MFVILastLayerApprox,
    "RegressionCNN_MFVI": RegressionCNN_MFVI,
}

MODEL_COLORS = {
    "ClassificationCNN_Deterministic": "blue",
    "ClassificationCNN_MCDropout": "red",
    "ClassificationCNN_MCDropoutFull": "purple",
    "ClassificationCNN_TTA": "green",
    "ClassificationCNN_MCDropoutAndTTA": "brown",
    "RegressionCNN_ExactLastLayer": "red",
    "RegressionCNN_MFVILastLayerAnalytic": "blue",
    "RegressionCNN_MFVILastLayerApprox": "cornflowerblue",
    "RegressionCNN_LRVILastLayer": "green",
    "RegressionCNN_HRVILastLayer": "darkolivegreen",
    "RegressionCNN_MFVI": "magenta",
}

MODEL_LINESTYLES = {
    "ClassificationCNN_Deterministic": "-",
    "ClassificationCNN_MCDropout": "-",
    "ClassificationCNN_MCDropoutFull": "-",
    "ClassificationCNN_TTA": "-",
    "ClassificationCNN_MCDropoutAndTTA": "-",
    "RegressionCNN_ExactLastLayer": "-",
    "RegressionCNN_MFVILastLayerAnalytic": "-",
    "RegressionCNN_MFVILastLayerApprox": "-",
    "RegressionCNN_LRVILastLayer": "-",
    "RegressionCNN_HRVILastLayer": "-",
    "RegressionCNN_MFVI": "-",
}

MODEL_FRIENDLY_NAMES = {
    "ClassificationCNN_Deterministic": "Deterministic",
    "ClassificationCNN_MCDropout": "MC Dropout",
    "ClassificationCNN_MCDropoutFull": "Full MC Dropout",
    "ClassificationCNN_TTA": "TTA",
    "ClassificationCNN_MCDropoutAndTTA": "MC Dropout and TTA",
    "RegressionCNN_ExactLastLayer": "Exact Last Layer",
    "RegressionCNN_MFVILastLayerAnalytic": "Analytic MFVI Last Layer",
    "RegressionCNN_MFVILastLayerApprox": "Approx MFVI Last Layer",
    "RegressionCNN_LRVILastLayer": "Rank-16 Last Layer",
    "RegressionCNN_HRVILastLayer": "Rank-64 Last Layer",
    "RegressionCNN_MFVI": "MFVI",
}

def parse_model(name):
    return MODEL_NAMES[name]

def parse_model_list(names):
    return [parse_model(name) for name in names.split(",")]