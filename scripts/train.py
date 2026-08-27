import copy

import numpy as np
import torch
from torchmetrics import Accuracy, R2Score
from tqdm import tqdm


# region TRAINING
# TRAIN LOOP FOR NON-RECURRENT CLASSIFIERS/REGRESSORS
def train(
        model, dl, dl_val, loss_fn, optimizer, epochs:int,
        device=None, epoch_interval:int=1, is_regression:bool=False, grad_clip:float|None = None
    ):
    """Train the model."""
    max_acc_val = float('-inf')
    best_acc, best_epoch_acc = [None]*2
    train_loss_curve, val_loss_curve, acc_curve = [], [], []
    if is_regression:
        val_r2 = R2Score().to(device) # regression only

    for epoch in tqdm(range(epochs), 'Epochs'):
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
            n_train += X.size(0)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        train_loss /= n_train
        train_loss_curve.append(train_loss)

        # validation
        model.eval()
        val_loss = 0
        n_val = 0
        if is_regression:
            val_r2.reset() # regression only
        else:
            val_acc = 0 # classification only
        with torch.no_grad():
            for Xval, yval in dl_val:
                Xval = Xval.to(device) if device else Xval
                yval = yval.to(device) if device else yval
                testval = model(Xval)
                val_loss += loss_fn(*testval, yval).item() * Xval.size(0)
                n_val += Xval.size(0)
                if is_regression:
                    val_r2.update(testval[0], yval)
                else:
                    val_acc += (testval[0].argmax(dim=-1) == yval).sum().item()
        val_loss /= n_val
        if is_regression:
            val_acc = val_r2.compute().item()
        else:
            val_acc /= n_val

        acc_curve.append(val_acc)
        val_loss_curve.append(val_loss)

        if val_acc > max_acc_val:
            max_acc_val = val_acc
            best_acc = copy.deepcopy(model.state_dict())
            best_epoch_acc = epoch

        # display progress every {epoch_interval} epochs
        if (epoch+1) % epoch_interval == 0:
            print (f" Epoch {epoch+1}/{epochs}, Loss: {train_loss:4f}, Val Loss: {val_loss:4f}, Val Acc/R2: {val_acc:4f}")

    # save the best model and print results
    latest = copy.deepcopy(model.state_dict())
    print("Training complete.")
    print(f"Best epoch (by accuracy): {best_epoch_acc+1}, Val Acc/R2: {max_acc_val}")

    model.load_state_dict(best_acc)
    print("Weights from best acc. epoch loaded into model.")

    return best_acc, latest, train_loss_curve, val_loss_curve, acc_curve

# TRAIN LOOP FOR RNN REGRESSORS (e.g., RNNDYNAMICS)
def train_rnn(model, train_list, val_list, loss_fn, optimizer, epochs, chunk_size, device=None):
    """
    `model.forward` should return hidden state last, so that it can be detached for truncated BPTT.
    """
    r2_metric = R2Score().to(device)
    acc_metric = Accuracy(task="multiclass", num_classes=5).to(device)

    best_val_r2, best_val_loss, best_val_acc = float("-inf"), float("inf"), float("-inf")
    best_val_epoch = 0
    best_state = None
    train_loss_curve, val_loss_curve, val_r2_curve, val_acc_curve = [], [], [], []

    # TRAINING
    for epoch in tqdm(range(epochs), desc="Epochs"):
        model.train()
        total_train_loss = 0.0
        for X, y in train_list:
            X, y = X.to(device), y.to(device)
            T = X.shape[0]
            h = None  # reset per patient
            for start in range(0, T - 1, chunk_size):
                end = min(start + chunk_size, T - 1)             # let L = actual chunk size
                x_chunk = X[start:end].unsqueeze(0)              # (1, L, 64)
                x_next  = X[start+1:end+1].unsqueeze(0)          # (1, L, 64)
                y_chunk = y[start+1:end+1].unsqueeze(0)          # (1, L) labels for current chunk, used for stage loss

                optimizer.zero_grad()
                out = model(x_chunk, h)
                h = out[-1] # update hidden state for next chunk
                loss = loss_fn(*out, x_next, y_chunk)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_train_loss += loss.item() * x_chunk.size(1)  # accumulate total loss for the entire sequence
                # detach hidden state (truncated BPTT)
                h = h.detach()

        mean_train_loss = total_train_loss / sum(len(X) for X, _ in train_list)
        train_loss_curve.append(mean_train_loss)
        # VALIDATION
        model.eval()
        r2_metric.reset()
        acc_metric.reset()
        total_val_loss = 0.0
        with torch.no_grad():
            for X, y in val_list:
                X, y = X.to(device), y.to(device)
                T = X.shape[0]
                x_pred, y_pred, _ = model(X[:-1].unsqueeze(0)) # forward pass entire sequence at once during validation

                # R2 for next state
                r2_metric.update(x_pred.squeeze(), X[1:])
                # Accuracy on stage
                acc_metric.update(y_pred.squeeze(), y[1:])

                val_loss = loss_fn(x_pred, y_pred, None, X[1:].unsqueeze(0), y[1:].unsqueeze(0))
                total_val_loss += val_loss.item() * X[1:].size(0)

        val_r2 = r2_metric.compute().item()
        val_acc = acc_metric.compute().item()
        mean_val_loss = total_val_loss / sum(len(X) for X, _ in val_list)

        val_r2_curve.append(val_r2)
        val_acc_curve.append(val_acc)
        val_loss_curve.append(mean_val_loss)

        if best_val_loss > mean_val_loss:
            best_val_loss = mean_val_loss
            best_val_epoch = epoch
            best_val_r2 = val_r2
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        if (epoch+1) % 5 == 0:
            print(f" Epoch {epoch+1}/{epochs}, Train Loss: {mean_train_loss:.4f}, Val Loss: {mean_val_loss:.4f}, Val R2: {val_r2:.4f}, Val Acc: {val_acc:.4f}")

    print("Training complete.")
    print(f"Best epoch: {best_val_epoch+1}, loss {best_val_loss}, r2 {best_val_r2}, acc {best_val_acc}")

    model.load_state_dict(best_state)
    print("Best model loaded.")

    return best_state, train_loss_curve, val_loss_curve, val_r2_curve, val_acc_curve
# end region

def train_unforced(model, dl, vdl, loss, opt, epochs, device, epoch_interval=1):
    def _batch(x_t, y_seq, r2score=None):
        x_t, y_seq = x_t.to(device), y_seq.to(device)
        sequence_length = y_seq.shape[1]
        predicted_sequence = torch.zeros_like(y_seq) # y_seq is (batch, seq_len, 2)
        for t in range(sequence_length):
            x_t = model(x_t)[0] # x_t is (batch, 2)
            predicted_sequence[:, t] = x_t

        if r2score is not None:
            r2score.update(predicted_sequence.flatten(0, 1), y_seq.flatten(0, 1))
        return loss(predicted_sequence, y_seq)

    valr2 = R2Score().to(device)
    for epoch in tqdm(range(epochs), "Epochs"):
        train_loss, val_loss = 0.0, 0.0
        # TRAIN
        model.train()
        for x_t, y_seq in dl:
            opt.zero_grad()
            batch_loss = _batch(x_t, y_seq)
            batch_loss.backward()
            opt.step()
            train_loss += batch_loss.item()
        train_loss /= len(dl)
        # VALIDATE
        model.eval()
        valr2.reset()
        with torch.no_grad():
            for x_t, y_seq in vdl:
                val_loss += _batch(x_t, y_seq, valr2).item()
        val_acc = valr2.compute().item()
        val_loss /= len(vdl)

        if (epoch + 1) % epoch_interval == 0:
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {train_loss:.4f}, "
                f"Val Loss: {val_loss:.4f}, "
                f"Val Acc/R2: {val_acc:.4f}"
            )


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
                test_loss += loss_fn(*pred_batch, y).item() * X.size(0)
            n += X.size(0)
            pred.extend(pred_batch[0].cpu().numpy())
            y_all.extend(y.cpu().numpy())
    test_loss /= n

    return {'loss': test_loss, 'pred': np.array(pred), 'labels': np.array(y_all)} if loss_fn \
        else {'pred': np.array(pred), 'labels': np.array(y_all)}
