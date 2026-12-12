import torch
from torchvision.models.resnet import ResNet
from sklearn.metrics import cohen_kappa_score as cks


def evaluate(loader, model, loss_func, device):
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    total_correct = 0
    total_examples = 0
    model_preds = []
    actual_vals = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = loss_func(logits, y_batch)
            preds = logits.argmax(dim=1)

            # Recover the denominator used by CrossEntropyLoss for this batch.
            batch_weight = len(y_batch)
            if loss_func.weight is not None:
                batch_weight = loss_func.weight[y_batch].sum().item()

            total_loss += loss.item() * batch_weight
            total_weight += batch_weight
            total_correct += (preds == y_batch).sum().item()
            total_examples += len(y_batch)

            # Transfer them to cpu memory, rather than staying on gpu memory
            model_preds.append(preds.cpu())
            actual_vals.append(y_batch.cpu())

    # Transfer them to numpy so that we may use the sklearn metrics kappa function
    model_preds = torch.cat(model_preds).numpy()
    actual_vals = torch.cat(actual_vals).numpy()

    avg_loss = total_loss / total_weight
    accuracy = total_correct / total_examples
    
    # Convert the NumPy scalar to a Python float for checkpoint serialization.
    val_kappa = float(cks(actual_vals, model_preds, weights="quadratic"))

    return avg_loss, accuracy, val_kappa

def train(
    model,
    optimizer,
    scheduler,
    loss_func,
    train_loader,
    val_loader,
    evaluate_fn,
    device,
    ckpt_path,
    n_epochs=50,
    patience=10
):
    """Train the model and save the checkpoint with the highest validation QWK."""
    total_train = len(train_loader.dataset)
    best_val_kappa = -float("inf")  # kappa can be negative, so start below 0
    patience_counter = 0

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_kappa": [],
    }

    for epoch in range(n_epochs):
        # --- Training ---
        model.train()

        # Keep BatchNorm statistics fixed in the frozen ResNet50 stages.
        if isinstance(model, ResNet):
            model.bn1.eval()
            model.layer1.eval()
            model.layer2.eval()

        train_loss = 0.0
        total_weight = 0.0
        train_correct = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = loss_func(logits, y_batch)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            train_correct += (preds == y_batch).sum().item()

            # Recover the denominator used by CrossEntropyLoss for this batch.
            # Without class weights, the denominator is the number of images.
            batch_weight = len(y_batch)

            if loss_func.weight is not None:
                # Retrieve the weight of each target class and sum over the batch.
                batch_weight = loss_func.weight[y_batch].sum().item()

            # Recover the weighted loss sum before accumulating it across batches.
            train_loss += loss.item() * batch_weight
            total_weight += batch_weight

        avg_train_loss = train_loss / total_weight
        train_acc = train_correct / total_train

        # --- Validation ---
        avg_val_loss, val_acc, val_kappa = evaluate_fn(
            val_loader, model, loss_func, device
        )

        # --- Scheduler steps on val_loss (mode='min') ---
        scheduler.step(avg_val_loss)

        # --- Logging ---
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)
        history["val_kappa"].append(val_kappa)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:2d} | "
            f"train_loss={avg_train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={avg_val_loss:.4f} val_acc={val_acc:.4f} "
            f"val_kappa={val_kappa:.4f} | lr={current_lr:.1e}"
        )

        # --- Checkpoint on best val_kappa (maximize) ---
        if val_kappa > best_val_kappa:
            best_val_kappa = val_kappa
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_acc": val_acc,
                    "val_kappa": val_kappa,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(best val_kappa={best_val_kappa:.4f})"
                )
                break

    return history, best_val_kappa