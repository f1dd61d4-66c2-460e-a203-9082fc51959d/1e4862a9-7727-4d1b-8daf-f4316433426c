import torch
import torch.nn.functional as F

def mse_batch_during_training(model, X, target_classes, num_train):
    if hasattr(model, "elbo_loss"):
        return model.elbo_loss(X, target_classes, num_train)

    targets = F.one_hot(target_classes, num_classes=10)
    preds = model.forward(X)

    mse = (preds - targets)**2
    return mse.mean()

def mse_batch_during_eval(model, X, target_classes):
    targets = F.one_hot(target_classes, num_classes=10)

    if hasattr(model, "posterior_mean") and model.posterior_mean is None:
        preds = model.forward(X)
    else:
        preds, _ = model.predict(X)

    return ((preds - targets) ** 2).mean()

def evaluate_rmse_during_training(model, test_loader):
    model.eval()
    total = 0

    with torch.no_grad():
        for X, target_classes in test_loader:
            X = X.to(model.device)
            target_classes = target_classes.to(model.device)
            total += mse_batch_during_eval(model, X, target_classes)

    return torch.sqrt(total / len(test_loader))

def mse_batch_during_testing(model, X, target_classes):
    targets = F.one_hot(target_classes, num_classes=10)
    preds, _ = model.predict(X)

    mse = (preds - targets)**2
    return mse.mean()

def evaluate_rmse_during_testing(model, test_loader):
    model.eval()
    total = 0

    with torch.no_grad():
        for X, target_classes in test_loader:
            X = X.to(model.device)
            target_classes = target_classes.to(model.device)
            total += mse_batch_during_testing(model, X, target_classes)

    return torch.sqrt(total / len(test_loader))

def train_regression(model, train_loader, test_loader, optimiser, num_epochs):
    metrics = {
        "loss": [],
        "final_rmse": None,
    }
    
    model.train()

    for epoch in range(num_epochs):
        for X, target_classes in train_loader:
            X = X.to(model.device)
            target_classes = target_classes.to(model.device)

            optimiser.zero_grad()
            l = mse_batch_during_training(model, X, target_classes, len(train_loader.dataset))
            l.backward()
            optimiser.step()
            metrics["loss"].append(l.item())

        print(f"Epoch {epoch+1}/{num_epochs}, Train loss: {l:.4f}")

    metrics["final_rmse"] = evaluate_rmse_during_training(model, test_loader)
    print(f"-- Final test RMSE: {metrics['final_rmse']} --")

    return metrics
