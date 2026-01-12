import copy
import torch

from torch.utils.data import DataLoader, Subset

from ..training.classification_train import train_classification

def active_train_classification(
    ref_model,
    full_train_set, full_test_set,
    initial_train_indices, pool_set_indices, test_set_indices,
    loss, optimiser, num_epochs, num_samples,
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

    training_metrics = train_classification(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        loss=loss,
        optimiser=optimiser(model.parameters()),
        num_epochs=num_epochs,
        num_samples=num_samples,
    )

    metrics.append(
        {
            "final_test_accuracy": training_metrics["final_test_accuracy"],
            "train_set_size": len(train_set_indices),
            "acquisition_step": acquisition_step,
            "num_acquired_images": len(train_set_indices) - len(initial_train_indices),
        }
    )

    pool_set = Subset(full_train_set, pool_set_indices)
    pool_loader = DataLoader(pool_set, batch_size=1024, shuffle=False)

    pool_scores = []

    with torch.no_grad():
      for data, _ in pool_loader:
        data = data.to(model.device)
        score = acquisition_function(data, model, num_samples)
        assert score.ndim == 1 and score.shape[0] == data.shape[0], (score.shape, data.shape)
        pool_scores.append(score)

    pool_scores = torch.cat(pool_scores)

    top_scores, top_pool_indices_indices = torch.topk(pool_scores, acquisition_size)
    top_pool_indices = [pool_set_indices[i] for i in top_pool_indices_indices.cpu().tolist()]

    train_set_indices.extend(top_pool_indices)
    pool_set_indices = [i for i in pool_set_indices if i not in top_pool_indices]

  return metrics

