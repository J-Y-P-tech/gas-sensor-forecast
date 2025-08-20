import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import random
import os
import matplotlib.pyplot as plt

# --- 1. Seed for Reproducibility ---
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# --- 2. Dataset Class for Sliding-Window Sequences ---
class TimeSeriesDataset(Dataset):
    def __init__(self, X: pd.DataFrame, y: pd.Series, seq_length: int):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)
        self.seq_length = seq_length

    def __len__(self):
        return len(self.X) - self.seq_length

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_length]
        y_lbl = self.y[idx + self.seq_length]
        return x_seq, y_lbl

# --- 3. LSTM Model Definition ---
class LSTMNet(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers>1 else 0.0)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)      # out: (batch, seq_len, hidden_size)
        return self.fc(out[:, -1])  # take last time step

# --- 4. Forecaster Class ---
class LSTM_Forecaster:
    
    def __init__(self,
                 input_size: int,
                 seq_length: int = 20,
                 hidden_size: int = 128,
                 num_layers: int = 1,
                 learning_rate: float = 0.001,
                 epochs: int = 50,
                 batch_size: int = 64,
                 dropout: float = 0.3,
                 seed: int = 42):
        self.input_size   = input_size
        self.seq_length   = seq_length
        self.hidden_size  = hidden_size
        self.num_layers   = num_layers
        self.lr           = learning_rate
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.dropout      = dropout
        self.seed         = seed

        set_seed(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = LSTMNet(input_size, hidden_size,
                             num_layers, dropout).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(),
                                          lr=self.lr)
        self.train_loader = None
        self.val_loader   = None
        self.test_loader  = None

    def prepare_dataloaders(self,
                            X_train, y_train,
                            X_val,   y_val,
                            X_test,  y_test):
        train_ds = TimeSeriesDataset(X_train, y_train, self.seq_length)
        val_ds   = TimeSeriesDataset(X_val,   y_val,   self.seq_length)
        test_ds  = TimeSeriesDataset(X_test,  y_test,  self.seq_length)

        g = torch.Generator().manual_seed(self.seed)
        self.train_loader = DataLoader(train_ds,
                                       batch_size=self.batch_size,
                                       shuffle=True,
                                       generator=g)
        self.val_loader = DataLoader(val_ds,
                                     batch_size=self.batch_size,
                                     shuffle=False)
        self.test_loader = DataLoader(test_ds,
                                      batch_size=self.batch_size,
                                      shuffle=False)

    def train_and_validate(self,
                           scaler_y: StandardScaler,
                           save_model: bool = False,
                           model_save_path: str = "best_lstm_model.pth") -> float:
        """
        Trains for self.epochs, prints Train/Val/Test RMSE each epoch,
        and optionally saves the best model by Val RMSE.
        Returns the best validation RMSE.
        """
        best_val_rmse = float('inf')
        best_epoch = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for x_batch, y_batch in self.train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                preds = self.model(x_batch)
                loss = self.criterion(preds, y_batch)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # evaluate on train, val, and test
            train_rmse = self.evaluate(self.train_loader, scaler_y)
            val_rmse   = self.evaluate(self.val_loader,   scaler_y)
            # test_rmse  = self.evaluate(self.test_loader,  scaler_y)

            # print exactly like module_ANN.py does for Train/Val, plus Test
            print(f"Epoch [{epoch}/{self.epochs}]  "
                  f"Train RMSE: {train_rmse:.4f}  "
                  f"Val RMSE: {val_rmse:.4f}  ")
                  # f"Test RMSE: {test_rmse:.4f}")

            # save best by validation
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_epoch = epoch
                if save_model:
                    torch.save(self.model.state_dict(), model_save_path)
                    print(f"  → Saved best model at epoch {epoch} (Val RMSE={val_rmse:.4f})")

        # reload best
        if save_model:
            self.model.load_state_dict(torch.load(model_save_path))
            print(f"Loaded best model from epoch {best_epoch} (Val RMSE={best_val_rmse:.4f})")

        return best_val_rmse

    def evaluate(self, loader, scaler_y):
        self.model.eval()
        all_p, all_y = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                out = self.model(xb).cpu().numpy()
                all_p.append(out)
                all_y.append(yb.numpy())
        p = np.vstack(all_p)
        y = np.vstack(all_y)
        p_un = scaler_y.inverse_transform(p)
        y_un = scaler_y.inverse_transform(y)
        return float(np.sqrt(np.mean((p_un - y_un)**2)))

# --- 5. Hyper‐search & Final Eval ---
def find_best_model_and_evaluate(
    X_train, y_train,
    X_val,   y_val,
    X_test,  y_test,
    input_size:   int,
    seq_length:   int,          # default/fallback
    param_grid:   dict,
    scaler_y:     StandardScaler,
    search_epochs: int = 5,
    final_epochs:  int = 20,
    seed:         int = 42
):
    best_val_rmse = float('inf')
    best_params   = None
    best_seq_len  = None
    print(">>> Hyperparameter search")

    seq_list = param_grid.get('seq_length', [seq_length])

    for sl in seq_list:
        for lr in param_grid.get('learning_rate', [0.001]):
            for hs in param_grid.get('hidden_size', [128]):
                for nl in param_grid.get('num_layers', [1]):
                    for dr in param_grid.get('dropout', [0.3]):
                        params = dict(learning_rate=lr,
                                      hidden_size=hs,
                                      num_layers=nl,
                                      dropout=dr)
                        model = LSTM_Forecaster(input_size,
                                                sl,
                                                **params,
                                                epochs=search_epochs,
                                                seed=seed)
                        model.prepare_dataloaders(X_train,y_train, X_val,y_val, X_test,y_test)
                        vr = model.train_and_validate(scaler_y)
                        print(f"  seq_length={sl}, {params} → val RMSE: {vr:.4f}")
                        if vr < best_val_rmse:
                            best_val_rmse = vr
                            best_params   = params
                            best_seq_len  = sl

    if best_params is None:
        raise RuntimeError("No hyper-parameter set improved validation RMSE.")

    print(f">>> Best params: seq_length={best_seq_len}, {best_params}  (val RMSE={best_val_rmse:.4f})")

    # final retrain & test with best seq_length
    final = LSTM_Forecaster(input_size, best_seq_len, **best_params, epochs=final_epochs, seed=seed)
    final.prepare_dataloaders(X_train,y_train, X_val,y_val, X_test,y_test)
    fn = os.path.join(os.getcwd(), "final_lstm_model.pth")
    final.train_and_validate(scaler_y, save_model=True, model_save_path=fn)
    test_rmse = final.evaluate(final.test_loader, scaler_y)

    # predictions
    preds_scaled = []
    final.model.eval()
    with torch.no_grad():
        for xb, _ in final.test_loader:
            preds_scaled.append(final.model(xb.to(final.device)).cpu().numpy())
    y_pred_unscaled = scaler_y.inverse_transform(np.vstack(preds_scaled))

    print(f">>> Test  RMSE: {test_rmse:.4f}")
    return dict(seq_length=best_seq_len, **best_params), test_rmse, y_pred_unscaled

# --- 6. Visualization ---
def visualize_predictions(y_test, y_pred_unscaled, sample_size: int = 100, model_name: str = "LSTM"):
    """
    Creates and displays a plot comparing a sample of actual vs. predicted values,
    using the same random‐sampling approach as in module_ANN.py.
    """
    print(f"\n--- Visualizing results for {model_name} ---")

    # 1) Flatten true and predicted arrays
    if isinstance(y_test, (pd.Series, pd.DataFrame)):
        y_test_flat = y_test.values.flatten()
    else:
        y_test_flat = np.asarray(y_test).flatten()

    y_pred_flat = np.asarray(y_pred_unscaled).flatten()

    # 2) Build DataFrame and take a random sample
    df_plot = pd.DataFrame({
        "Actual":    y_test_flat,
        "Predicted": y_pred_flat
    })
    if len(df_plot) > sample_size:
        df_sample = df_plot.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df_sample = df_plot.reset_index(drop=True)

    # 3) Plot with the same style as ANN visualization
    plt.figure(figsize=(15, 7))
    plt.plot(
        df_sample.index,
        df_sample["Actual"],
        "o-",
        label="Actual Values",
        color="blue",
        markersize=5
    )
    plt.plot(
        df_sample.index,
        df_sample["Predicted"],
        "o--",
        label="Predicted Values",
        color="red",
        markersize=5
    )
    plt.title(f"Comparison of Actual and Predicted Values for {model_name} (Sample of Test Data)")
    plt.xlabel("Sample Index (from Test Set Sample)")
    plt.ylabel("Values (Original Scale)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.show()

# --- 7. Main Guard with real data ---
if __name__ == "__main__":

    SEED = 42
    set_seed(SEED)

    # 1) Load raw CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(script_dir, "gas_sensor_data")
    csv_path = os.path.join(data_folder, "20160930_203718.csv")
    df = pd.read_csv(csv_path)

    # 2) Select features & target
    target_col     = "Humidity (%r.h.)"
    feature_cols = [
        "Temperature (C)",
        "Flow rate (mL/min)",
        "Heater voltage (V)",
    ] + [f"R{i} (MOhm)" for i in range(1,15)]

    X = df[feature_cols]
    y = df[target_col]

    # 3) Chronological split: 10% train, 1% val, 1% test
    n = len(df)
    train_end = int(n * 0.10)
    val_end   = int(n * 0.11)
    test_end  = int(n * 0.12)

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end],   y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:test_end],    y.iloc[val_end:test_end]

    # 4) Scale features & target
    scaler_X  = StandardScaler()
    scaler_y  = StandardScaler()

    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s   = scaler_X.transform(X_val)
    X_test_s  = scaler_X.transform(X_test)

    y_train_s = scaler_y.fit_transform(y_train.values.reshape(-1,1))
    y_val_s   = scaler_y.transform(y_val.values.reshape(-1,1))
    y_test_s  = scaler_y.transform(y_test.values.reshape(-1,1))

    # 5) Back to pandas
    X_train_df = pd.DataFrame(X_train_s,
                              index=X_train.index,
                              columns=feature_cols)
    X_val_df   = pd.DataFrame(X_val_s,
                              index=X_val.index,
                              columns=feature_cols)
    X_test_df  = pd.DataFrame(X_test_s,
                              index=X_test.index,
                              columns=feature_cols)

    y_train_ser = pd.Series(y_train_s.flatten(), index=y_train.index)
    y_val_ser   = pd.Series(y_val_s.flatten(),   index=y_val.index)
    y_test_ser  = pd.Series(y_test_s.flatten(),  index=y_test.index)

    # 6) Hyper‐parameter grid
    hyperparameter_grid = {
    "seq_length":    [64, 96],
    "learning_rate": [0.001],
    "hidden_size":   [64],
    "num_layers":    [3],
    "dropout":       [0],
    }

    # 7) Train / search / evaluate
    best_params, test_rmse, y_pred = find_best_model_and_evaluate(
        X_train_df, y_train_ser,
        X_val_df,   y_val_ser,
        X_test_df,  y_test_ser,
        input_size=len(feature_cols),
        seq_length=20,
        param_grid=hyperparameter_grid,
        scaler_y=scaler_y,
        search_epochs=5,
        final_epochs=20,
        seed=SEED
    )

    print("\n=== FINAL RESULTS ===")
    print(f"Best hyper-params: {best_params}")
    print(f"Test RMSE:          {test_rmse:.4f}")

    # 8) Visualize
    visualize_predictions(
        y_test.iloc[best_params['seq_length']:],
        y_pred,
        sample_size=100,
        model_name="LSTM")