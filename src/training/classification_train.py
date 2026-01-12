import torch

def evaluate(model, test_loader, num_samples):
    model.eval()
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(model.device)
            target = target.to(model.device)

            outputs = model.forward_stochastic(data, num_samples)
            all_probs = torch.softmax(outputs, dim=-1)
            probs = torch.mean(all_probs, dim=0)

            pred = probs.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    accuracy = 100 * correct / len(test_loader.dataset)

    return accuracy

def train_classification(model, train_loader, test_loader, loss, optimiser, num_epochs, num_samples):
    metrics = {
        "loss": [],
        "final_test_accuracy": None,
    }

    for epoch in range(num_epochs):
        model.train()

        for data, target in train_loader:
            data = data.to(model.device)
            target = target.to(model.device)

            optimiser.zero_grad()
            output = model(data)
            l = loss(output, target)
            l.backward()
            optimiser.step()
            metrics["loss"].append(l.item())

        print(f"Epoch {epoch+1}/{num_epochs}, Train loss: {l.item()}")

    metrics["final_test_accuracy"] = evaluate(model, test_loader, num_samples)
    print(f"-- Final test accuracy: {metrics['final_test_accuracy']} --")

    return metrics