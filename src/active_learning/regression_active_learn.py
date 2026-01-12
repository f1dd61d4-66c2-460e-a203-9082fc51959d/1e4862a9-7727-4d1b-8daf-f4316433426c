import copy
import torch
import torch.nn.functional as F

import numpy as np

from torch.utils.data import DataLoader, Subset

from ..training.regression_train import train_regression, evaluate_rmse_during_testing

def active_train_regression(
        ref_model,
        full_train_set, full_test_set,
        initial_train_indices, pool_set_indices, test_set_indices,
        optimiser, num_epochs,
        acquisition_function, num_acquisition_steps, acquisition_size,
    ):

    train_set_indices = list(initial_train_indices)
    pool_set_indices = list(pool_set_indices)

    metrics = []

    for acquisition_step in range(num_acquisition_steps+1):
        print(f"\n-- Acquisition step: {acquisition_step}/{num_acquisition_steps} | Train set size: {len(train_set_indices)} --")

        model = copy.deepcopy(ref_model)

        train_loader = DataLoader(Subset(full_train_set, train_set_indices), batch_size=len(initial_train_indices), shuffle=True)
        test_loader = DataLoader(Subset(full_test_set, test_set_indices), batch_size=128, shuffle=False)

        train_metrics = train_regression(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            optimiser=optimiser(model.parameters()),
            num_epochs=num_epochs,
        )

        X_train = torch.stack([full_train_set[i][0] for i in train_set_indices]).to(model.device)
        y_train = F.one_hot(
            torch.tensor([full_train_set[i][1] for i in train_set_indices], device=model.device),
            num_classes=10,
        ).float()

        model.fit(X_train, y_train)

        inference_test_rmse = evaluate_rmse_during_testing(
            model,
            test_loader,
        )

        metric = {
            "inference_test_rmse": float(inference_test_rmse),
            "final_train_test_rmse": float(train_metrics["final_rmse"]),
            "final_test_rmse": float(inference_test_rmse),
            "train_set_size": len(train_set_indices),
            "acquisition_step": acquisition_step,
            "num_acquired_images": len(train_set_indices) - len(initial_train_indices),
            "noise_covariance": float(model.noise_covariance),
        }

        print(f" === Inference RMSE: {inference_test_rmse} ===")

        pool_set = Subset(full_train_set, pool_set_indices)
        pool_loader = DataLoader(pool_set, batch_size=1024, shuffle=False)

        pool_scores = []

        with torch.no_grad():
          for data, _ in pool_loader:
            data = data.to(model.device)
            score = acquisition_function(data, model)
            assert score.ndim == 1 and score.shape[0] == data.shape[0], (score.shape, data.shape)
            pool_scores.append(score)

        pool_scores = torch.cat(pool_scores)
        pool_scores_mean = pool_scores.mean()
        pool_scores_std = pool_scores.std()
        pool_scores_min = pool_scores.min()
        pool_scores_max = pool_scores.max()

        print(f"Scores | mean: {pool_scores_mean:.6f} | std: {pool_scores_std:.6f} | min: {pool_scores_min:.6f} | max: {pool_scores_max:.6f}")

        top_scores, top_pool_indices_indices = torch.topk(pool_scores, acquisition_size)

        top_pool_indices = [pool_set_indices[i] for i in top_pool_indices_indices.cpu().tolist()]

        train_set_indices.extend(top_pool_indices)
        pool_set_indices = [i for i in pool_set_indices if i not in top_pool_indices]

        train_labels = [full_train_set[i][1] for i in train_set_indices]
        counts = np.bincount(train_labels, minlength=10)

        metric.update({
            "mean": pool_scores_mean.detach().item(),
            "std": pool_scores_std.detach().item(),
            "min": pool_scores_min.detach().item(),
            "max": pool_scores_max.detach().item(),
            "top_scores": top_scores.cpu().tolist(),
            "counts": [int(x) for x in list(counts)],
        })

        print(f"Counts: {counts}")

        metrics.append(metric)

    return metrics
