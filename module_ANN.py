import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import os
import matplotlib.pyplot as plt
import random

# --- Function to set seed for reproducibility ---
def set_seed(seed):
    """Sets the seed for reproducibility across all relevant libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- 1. Model Architecture Definition (Unchanged) ---

class Net(nn.Module):

    def __init__(self, input_size, hidden_size1=128, 
    hidden_size2=64, output_size=1, dropout_rate=0.3):    
        super(Net, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(hidden_size2, output_size)

    def forward(self, x):

        out = self.fc1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        out = self.fc3(out)

        return out


# --- 2. Main Forecaster Class (Updated for seeding) ---
class ANN_Forecaster:

    def __init__(self, input_size, hidden_size1=128, 
    hidden_size2=64, learning_rate=0.001, 
    epochs=50, batch_size=64, dropout_rate=0, seed=42):
    
        self.input_size = input_size
        self.hidden_size1 = hidden_size1
        self.hidden_size2 = hidden_size2
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.seed = seed

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = Net(
            input_size=self.input_size, 
            hidden_size1=self.hidden_size1,
            hidden_size2=self.hidden_size2,
            dropout_rate=self.dropout_rate
        ).to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), 
        lr=self.learning_rate)
        self.train_loader, self.val_loader, self.test_loader = None, None, None

    
    def prepare_dataloaders(self, X_train, y_train, X_val, y_val, X_test, y_test):

        # Convert pandas DataFrames/Series to NumPy arrays before creating tensors
        X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
        X_val_tensor = torch.tensor(X_val.values, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).view(-1, 1)
        X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

        # Create TensorDatasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

        # Create a generator for reproducible shuffling
        g = torch.Generator()
        g.manual_seed(self.seed)

        # Create DataLoaders
        self.train_loader = DataLoader(dataset=train_dataset, batch_size=self.batch_size, shuffle=True, generator=g)
        self.val_loader = DataLoader(dataset=val_dataset, batch_size=self.batch_size, shuffle=False)
        self.test_loader = DataLoader(dataset=test_dataset, batch_size=self.batch_size, shuffle=False)



    def train_and_validate(self, scaler_y, save_model=False, model_save_path='best_model.pth'):

        """
        Executes training, prints train/val RMSE per epoch, and conditionally saves the best model.
        """
        print(f"\n--- Training Model (hidden_size1: {self.hidden_size1}, \
        hidden_size2: {self.hidden_size2}, Dropout: {self.dropout_rate}) ---")
        best_epoch_val_rmse = float('inf')
        
        for epoch in range(self.epochs):

            self.model.train()
            for features, labels in self.train_loader:

                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            # Evaluate on both train and validation sets
            train_rmse_epoch = self.evaluate(self.train_loader, scaler_y)
            val_rmse_epoch = self.evaluate(self.val_loader, scaler_y)
            
            """
            print(f'Epoch [{epoch+1}/{self.epochs}], \
            Train RMSE: {train_rmse_epoch:.4f}, \
            Validation RMSE: {val_rmse_epoch:.4f}')
            """
            
            # Save the model if it has the best validation RMSE so far AND saving is enabled
            if val_rmse_epoch < best_epoch_val_rmse:
                best_epoch_val_rmse = val_rmse_epoch
                if save_model:
                    torch.save(self.model.state_dict(), model_save_path)
                    print(f'  Epoch [{epoch+1}/{self.epochs}], best model saved to {model_save_path} \
                    (Validation RMSE: {best_epoch_val_rmse:.4f})')
        
        # If a model was saved, load the best version back into the model object
        if save_model:
            print(f"Loading best model state from {model_save_path}")
            self.model.load_state_dict(torch.load(model_save_path))

        return best_epoch_val_rmse

    def evaluate(self, loader, scaler_y):
        """
        Evaluates the model on the given data loader and returns RMSE in the original data scale.
        """
        self.model.eval()
        all_predictions = []
        all_labels = []
        with torch.no_grad():
            for features, labels in loader:
                features, labels = features.to(self.device), labels.to(self.device)
                outputs = self.model(features)
                all_predictions.append(outputs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        # Concatenate all batches
        all_predictions = np.vstack(all_predictions)
        all_labels = np.vstack(all_labels)

        # Inverse transform to get values in original scale
        unscaled_predictions = scaler_y.inverse_transform(all_predictions)
        unscaled_labels = scaler_y.inverse_transform(all_labels)

        # Calculate RMSE on unscaled values
        mse = np.mean((unscaled_predictions - unscaled_labels)**2)
        rmse = np.sqrt(mse)

        return rmse


def find_best_model_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, 
    num_features, param_grid, scaler_y, search_epochs=5, final_epochs=20, seed=42):
    """
    Performs a grid search, retrains the best model, evaluates it on the test set,
    and returns the best parameters, final test RMSE, and unscaled test predictions.

    Args:
    X_train, y_train: Training data and labels (y_train is scaled).
    X_val, y_val: Validation data and labels (y_val is scaled).
    X_test, y_test: Test data and labels (y_test is scaled).
    num_features (int): The number of input features for the model.
    param_grid (dict): Dictionary with hyperparameter names and lists of values to try.
    scaler_y (StandardScaler): The fitted scaler for the target variable.
    search_epochs (int): Number of epochs to train during grid search.
    final_epochs (int): Number of epochs for final model training.
    seed (int): Random seed for reproducibility.

    Returns:
    tuple: A tuple containing best hyperparameters (dict), final test RMSE (float),
    and unscaled predictions on the test set (np.ndarray).
    """
    # --- STAGE 1: MANUAL HYPERPARAMETER SEARCH ---
    print("--- STAGE 1: MANUAL HYPERPARAMETER SEARCH ---")
    
    best_val_rmse = float('inf')
    best_params = {}
    
    for lr in param_grid.get('learning_rate', [0.001]):
        for h1 in param_grid.get('hidden_size1', []):
            for h2 in param_grid.get('hidden_size2', []):
                for rate in param_grid.get('dropout_rate', []):
                    if h2 >= h1: continue

                    current_params = {
                        'learning_rate': lr, 
                        'hidden_size1': h1, 
                        'hidden_size2': h2, 
                        'dropout_rate': rate
                    }
                    
                    forecaster = ANN_Forecaster(
                        input_size=num_features, 
                        epochs=search_epochs,
                        seed=seed,
                        **current_params
                    )
                    
                    forecaster.prepare_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test)
                    # Pass the scaler to the training and validation function
                    val_rmse = forecaster.train_and_validate(scaler_y=scaler_y)
                    print(f"--> Result for {current_params}: Best Validation RMSE = {val_rmse:.4f}")
                    
                    if val_rmse < best_val_rmse:
                        best_val_rmse = val_rmse
                        best_params = current_params

    if not best_params:
        print("Hyperparameter search did not find any valid combinations. Please check param_grid and conditions.")
        return None, float('inf'), None

    print(f"\n--- Manual Search Complete ---")
    print(f"Best Parameters found: {best_params} (with Validation RMSE: {best_val_rmse:.4f})")

    # --- STAGE 2: FINAL EVALUATION ON TEST SET ---
    print("\n\n--- STAGE 2: FINAL EVALUATION ON TEST SET ---")
    print(f"Retraining the best model with params: {best_params}...")
    
    final_model = ANN_Forecaster(
        input_size=num_features,
        epochs=final_epochs,
        seed=seed,
        **best_params
    )
    
    final_model.prepare_dataloaders(X_train, y_train, X_val, y_val, X_test, y_test)

    script_dir = os.path.dirname(os.path.abspath(__file__))    
    final_model_path = os.path.join(script_dir, 'final_best_model.pth')
    
    # Train the final model, passing the scaler
    final_model.train_and_validate(scaler_y=scaler_y, save_model=True, model_save_path=final_model_path)
    
    # Evaluate final model on the test set (RMSE on original scale)
    test_rmse = final_model.evaluate(final_model.test_loader, scaler_y=scaler_y)
    
    # Generate unscaled predictions for the test set
    final_model.model.eval()
    test_predictions_scaled = []
    with torch.no_grad():
        for features, _ in final_model.test_loader:
            features = features.to(final_model.device)
            outputs = final_model.model(features)
            test_predictions_scaled.append(outputs.cpu().numpy())
    
    test_predictions_scaled = np.vstack(test_predictions_scaled)
    y_pred_test_unscaled = scaler_y.inverse_transform(test_predictions_scaled)

    print("--- Final Unbiased Performance ---")
    print(f"Test RMSE: {test_rmse:.4f}")
    
    print("Search and evaluation process finished.")
    return best_params, test_rmse, y_pred_test_unscaled

def visualize_predictions(y_test, y_pred_unscaled, sample_size=100, model_name="Final Model"):
    """
    Creates and displays a plot comparing a sample of actual vs. predicted values.

    Args:
    y_test (pd.Series or np.ndarray): The true target values (original scale).
    y_pred_unscaled (np.ndarray): The predicted values from the model (original scale).
    sample_size (int): The number of random data points to plot.
    model_name (str): Name of the model for the plot title.
    """
    print(f"\n--- Visualizing results for {model_name} ---")

    # Ensure data is in a compatible format (1D numpy arrays)
    if isinstance(y_test, (pd.Series, pd.DataFrame)):
        y_test_flat = y_test.values.flatten()
    else:
        y_test_flat = y_test.flatten()
    
    y_pred_flat = y_pred_unscaled.flatten()

    # Create a DataFrame for easier sampling and plotting
    df_plot = pd.DataFrame({'Actual': y_test_flat, 'Predicted': y_pred_flat})

    # Take a random sample to avoid overly crowded plots
    if len(df_plot) > sample_size:
        df_sample = df_plot.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df_sample = df_plot.reset_index(drop=True)

    plt.figure(figsize=(15, 7))
    plt.plot(df_sample.index, df_sample['Actual'], 'o-', label='Actual Values', color='blue', markersize=5)
    plt.plot(df_sample.index, df_sample['Predicted'], 'o--', label='Predicted Values', color='red', markersize=5)

    plt.title(f'Comparison of Actual and Predicted Values for {model_name} (Sample of Test Data)')
    plt.xlabel('Sample Index (from Test Set Sample)')
    plt.ylabel('Values (Original Scale)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.show()

if __name__ == '__main__':

    # --- Set a global seed for reproducibility ---
    SEED = 42
    set_seed(SEED)

    # --- 1. Imports & Data Generation ---
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler
    import pandas as pd
    import numpy as np

    print("--- Generating and Preparing Synthetic Data ---")
    # Generate synthetic data
    X, y = make_regression(n_samples=2000, n_features=20, noise=0.2, random_state=SEED)
    y = y.reshape(-1, 1)  # Reshape y for the scaler

    # Split data into training (80%) and a temporary set (20%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Split the temporary set into validation (10%) and test (10%) of the original data
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=SEED)
    
    num_features = X_train.shape[1]
    feature_names = [f'Feature_{i+1}' for i in range(num_features)]

    # --- 2. Scaling ---
    # Initialize scalers
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Fit scalers on the training data and transform all sets
    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train)

    X_val_scaled = scaler_X.transform(X_val)
    y_val_scaled = scaler_y.transform(y_val)

    X_test_scaled = scaler_X.transform(X_test)
    # The function expects a scaled y_test, so we transform it here
    y_test_scaled = scaler_y.transform(y_test)

    # --- 3. Convert to Pandas (as required by the module) ---
    X_train_df = pd.DataFrame(X_train_scaled, columns=feature_names)
    y_train_series = pd.Series(y_train_scaled.flatten())

    X_val_df = pd.DataFrame(X_val_scaled, columns=feature_names)
    y_val_series = pd.Series(y_val_scaled.flatten())

    X_test_df = pd.DataFrame(X_test_scaled, columns=feature_names)
    y_test_series = pd.Series(y_test_scaled.flatten())

    # --- 4. Define Hyperparameter Grid ---
    hyperparameter_grid = {
        'learning_rate': [0.01, 0.001],
        'dropout_rate': [0.0, 0.3],
        'hidden_size1': [128, 256],
        'hidden_size2': [64, 128]
    }

    # --- 5. Run Search and Evaluation ---
    # The function returns three values; we capture all of them
    best_hyperparams, final_test_rmse, y_pred_unscaled = find_best_model_and_evaluate(
        X_train=X_train_df, y_train=y_train_series,
        X_val=X_val_df, y_val=y_val_series,
        X_test=X_test_df, y_test=y_test_series,
        num_features=num_features,
        param_grid=hyperparameter_grid,
        scaler_y=scaler_y,  # Pass the fitted scaler object
        search_epochs=5,
        final_epochs=20,
        seed=SEED
    )

    # --- 6. Display Results ---
    print("\n--- SCRIPT FINISHED ---")
    if best_hyperparams:
        print(f"Final Best Hyperparameters: {best_hyperparams}")
        print(f"Final Test RMSE: {final_test_rmse:.4f}")
        
        # Visualize the results using the original unscaled test data
        visualize_predictions(y_test, y_pred_unscaled, sample_size=100)
    else:
        print("Could not find the best model.")