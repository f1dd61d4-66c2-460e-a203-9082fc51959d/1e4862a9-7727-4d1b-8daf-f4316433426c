# deep-bayesian-active-learning

### For replication results, with additional full MC dropout
```sh
python run_active_learn_classification.py \
    --models ClassificationCNN_Deterministic,ClassificationCNN_MCDropout,ClassificationCNN_MCDropoutFull \
    --num-epochs 100 \
    --num-samples 100 \
    --num-acquisition-steps 100 \
    --acquisition-size 10 \
    --acquisition-functions acq_max_entropy,acq_BALD,acq_mean_std,acq_var_ratio,acq_random \
    --repetitions 3
```

### For required extension results, with additional low-rank VI
```sh
python run_active_learn_regression.py \
    --models RegressionCNN_ExactLastLayer,RegressionCNN_MFVILastLayerAnalytic,RegressionCNN_LRVILastLayer,RegressionCNN_HRVILastLayer,RegressionCNN_MFVILastLayerApprox \
    --num-epochs 100 \
    --num-acquisition-steps 100 \
    --acquisition-size 10 \
    --acquisition-functions acq_predictive_variance_mean,acq_random \
    --repetitions 3
```

### Oops important partial sweep to update results
```sh
python run_active_learn_regression.py \
    --models RegressionCNN_MFVILastLayerAnalytic,RegressionCNN_MFVILastLayerApprox,RegressionCNN_LRVILastLayer,RegressionCNN_HRVILastLayer \
    --num-epochs 100 \
    --num-acquisition-steps 100 \
    --acquisition-size 10 \
    --acquisition-functions acq_random \
    --repetitions 3
```

### Quick comparison between MCDropout and TTA
```sh
python run_active_learn_classification.py \
    --models ClassificationCNN_MCDropout,ClassificationCNN_TTA,ClassificationCNN_MCDropoutAndTTA \
    --num-epochs 50 \
    --num-samples 100 \
    --num-acquisition-steps 10 \
    --acquisition-size 50 \
    --acquisition-functions acq_random,acq_BALD \
    --repetitions 1
```

#### Recompute replication results using corrected variance ratio function
```sh
python run_active_learn_classification.py \
    --models ClassificationCNN_Deterministic,ClassificationCNN_MCDropout,ClassificationCNN_MCDropoutFull \
    --num-epochs 100 \
    --num-samples 100 \
    --num-acquisition-steps 100 \
    --acquisition-size 10 \
    --acquisition-functions acq_var_ratio \
    --repetitions 3
```

### Plotting
```sh
python run_analysis_split_by_model.py --sweep-file sweeps/classification_replication_without_deterministic.json --save-prefix replication_fig_1 # Figure 1
python run_analysis_split_by_acquisition_function.py --sweep-file sweeps/classification_replication_with_deterministic.json --save-prefix replication_fig_2 # Figure 2
python run_analysis_all.py --sweep-file sweeps/regression_minimal_ext.json --save-prefix regression_min_ext # Regression minimal extension
python run_analysis_all.py --sweep-file sweeps/regression_novel_ext.json --save-prefix regression_nov_ext # Regression novel extension figure 1
python run_analysis_split_by_model.py --sweep-file sweeps/classification_novel_ext.json --save-prefix classification_novel_ext_fig_1 # Classification minimal extension figure 1
python run_analysis_split_by_acquisition_function.py --sweep-file sweeps/classification_novel_ext.json --save-prefix classification_novel_ext_fig_2 # Classification minimal extension figure 2
```