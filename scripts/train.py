from torchmetrics import R2Score, Accuracy
import torch.nn.functional as F
import tqdm
import torch
import copy
import numpy as np

# region TRAINING
# TRAIN LOOP FOR NON-RECURRENT MODELS
def train(model, dl, dl_val, loss_fn, optimizer, epochs, device=None, use_tqdm=True, epoch_interval=1):
    """Train the model."""
    max_acc_val = float('-inf')
    best_acc, best_epoch_acc = [None]*2
    train_loss_curve, val_loss_curve, val_r2_curve = [], [], []
    train_r2, val_r2 = R2Score(), R2Score()

    for epoch in tqdm(range(epochs), 'Epochs') if use_tqdm else range(epochs):
        # training
        model.train()
        train_loss = 0
        n_train = 0
        for X, y in dl:
            X = X.to(device) if device else X
            y = y.to(device) if device else y
            optimizer.zero_grad()
            test = model(X)
            loss = loss_fn(*test, y)

            train_loss += loss.item() * X.size(0)
            train_r2.update(test, y)
            n_train += X.size(0)
            loss.backward()
            optimizer.step()
        train_loss /= n_train
        train_loss_curve.append(train_loss)

        # validation
        model.eval()
        val_loss = 0
        n_val = 0
        with torch.no_grad():
            for Xval, yval in dl_val:
                Xval = Xval.to(device) if device else Xval
                yval = yval.to(device) if device else yval
                testval = model(Xval)
                val_r2.update(testval, yval)
                val_loss += loss_fn(*testval, yval).item() * Xval.size(0)
                n_val += Xval.size(0)
        val_loss /= n_val
        val_loss_curve.append(val_loss)
        valr2 = val_r2.compute().item()
        val_r2_curve.append(valr2)

        if valr2 > max_acc_val:
            max_acc_val = valr2
            best_acc = copy.deepcopy(model.state_dict())
            best_epoch_acc = epoch

        # display progress every epoch
        if (epoch+1) % epoch_interval == 0:
            print (f" Epoch {epoch+1}/{epochs}, Loss: {train_loss:4f}, Val Loss: {val_loss:4f}, Val R2: {valr2:4f}")

    # save the best model and print results
    latest = copy.deepcopy(model.state_dict())
    print("Training complete.")
    print(f"Best epoch (by accuracy): {best_epoch_acc+1}, Val R2: {max_acc_val}")

    model.load_state_dict(best_acc)
    print("Weights from best acc. epoch loaded into model.")

    return best_acc, latest, train_loss_curve, val_loss_curve, val_r2_curve

# TRAIN LOOP FOR RNNDYNAMICS
def train_rnn(model, train_list, val_list, optimizer, epochs, chunk_size,
          stage_loss_weight=1.0, state_loss_weight=1.0, device=None):

    r2_metric = R2Score().to(device)
    acc_metric = Accuracy(task="multiclass", num_classes=5).to(device)

    best_val_r2, best_val_loss, best_val_acc = float("-inf"), float("inf"), float("-inf")
    best_val_epoch = 0
    best_state = None
    train_loss_curve, val_loss_curve, val_r2_curve, val_acc_curve = [], [], [], []

    # TRAINING
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        total_train_loss, total_val_loss = 0.0, 0.0
        for X, y in train_list:
            X, y = X.to(device), y.to(device)
            T = X.shape[0]
            h = None  # reset per patient
            for start in range(0, T - 1, chunk_size):
                end = min(start + chunk_size, T - 1)             # let L = actual chunk size
                x_chunk = X[start:end].unsqueeze(0)              # (1, L, 64)
                x_next  = X[start+1:end+1].unsqueeze(0)          # (1, L, 64)
                y_chunk = y[start:end].unsqueeze(0)              # (1, L) labels for current chunk, used for stage loss

                optimizer.zero_grad()
                x_pred, y_pred, h = model(x_chunk, h)
                loss_dyn = F.mse_loss(x_pred, x_next)
                loss_stage = F.cross_entropy(
                    y_pred.view(-1, y_pred.size(-1)),
                    y_chunk.view(-1)
                )
                loss = state_loss_weight * loss_dyn + stage_loss_weight * loss_stage

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_train_loss += loss.item()
                # detach hidden state (truncated BPTT)
                h = h.detach()

        train_loss_curve.append(total_train_loss)
        # VALIDATION
        model.eval()
        r2_metric.reset()
        acc_metric.reset()
        with torch.no_grad():
            for X, y in val_list:
                if device:
                    X = X.to(device)
                    y = y.to(device)
                T = X.shape[0]
                h = None
                for start in range(0, T - 1, chunk_size):
                    end = min(start + chunk_size, T - 1)
                    x_chunk = X[start:end].unsqueeze(0)              # (1, L, 64)
                    x_next  = X[start+1:end+1].unsqueeze(0)
                    y_chunk = y[start:end].unsqueeze(0)
                    x_pred, y_pred, h = model(x_chunk, h)

                    # VAL LOSS
                    loss_dyn = F.mse_loss(x_pred, x_next)
                    loss_stage = F.cross_entropy(
                        y_pred.view(-1, y_pred.size(-1)),
                        y_chunk.view(-1)
                    )
                    loss = state_loss_weight * loss_dyn + stage_loss_weight * loss_stage
                    total_val_loss += loss.item()

                    # R2 for next state
                    r2_metric.update(
                        x_pred.squeeze(),
                        x_next.squeeze()
                    )
                    # Accuracy on stage
                    acc_metric.update(
                        y_pred.squeeze(),
                        y_chunk.squeeze()
                    )
        val_r2 = r2_metric.compute().item()
        val_acc = acc_metric.compute().item()

        val_r2_curve.append(val_r2)
        val_acc_curve.append(val_acc)
        val_loss_curve.append(total_val_loss)

        if best_val_loss > total_val_loss:
            best_val_loss = total_val_loss
            best_val_epoch = epoch
            best_val_r2 = val_r2
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        if (epoch+1) % 5 == 0:
            print(f" Epoch {epoch+1}/{epochs}, Train Loss: {total_train_loss:.4f}, Val Loss: {total_val_loss:.4f}, Val R2: {val_r2:.4f}, Val Acc: {val_acc:.4f}")

    print("Training complete.")
    print(f"Best epoch: {best_val_epoch+1}, loss {best_val_loss}, r2 {best_val_r2}, acc {best_val_acc}")

    model.load_state_dict(best_state)
    print("Best model loaded.")

    return best_state, train_loss_curve, val_r2_curve, val_acc_curve
# end region

# region TESTING
def test(model, dl, loss_fn=None, device=None):
    """Test the model."""
    model.eval()
    n = 0
    test_loss = 0
    pred, y_all = [], []

    with torch.no_grad():
        for X, y in tqdm(dl):
            X = X.to(device) if device else X
            y = y.to(device) if device else y
            pred_batch = model(X)
            if loss_fn:
                test_loss += loss_fn(pred_batch, y).item() * X.size(0)
            n += X.size(0)
            pred.extend(pred_batch.cpu().numpy())
            y_all.extend(y.cpu().numpy())
    test_loss /= n

    return {'loss': test_loss, 'pred': np.array(pred), 'labels': np.array(y_all)} if loss_fn \
        else {'pred': np.array(pred), 'labels': np.array(y_all)}
