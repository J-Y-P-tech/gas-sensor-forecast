# 🤖 Deep Learning for Time Series Forecasting: A Gas Sensor Analysis

This project showcases an end-to-end implementation of a deep learning solution to forecast environmental conditions using time-series data from a gas sensor array. The primary objective was to develop a "virtual sensor" capable of accurately predicting humidity levels based on raw sensor inputs, demonstrating the superiority of neural network architectures over classical machine learning models for this complex task.

### 🎯 Project Goals

- **Develop a high-fidelity forecasting model** for humidity using multivariate time-series data.
- **Benchmark deep learning performance** against a comprehensive suite of classical regression models.
- **Demonstrate an end-to-end MLOps workflow**, from data ingestion and preprocessing to model training, evaluation, and interpretation.

---

### 🔬 The Dataset: Gas Sensor Array Temperature Modulation

The foundation of this project is a rich dataset from a 14-element metal-oxide (MOX) gas sensor array. The sensors' electrical resistance changes in response to the chemical environment, but this response is heavily influenced by temperature, which is deliberately modulated via a heater. This dynamic process creates a complex, high-dimensional "fingerprint" ideal for time-series analysis.

- **Source:** [UCI Machine Learning Repository: Gas Sensor Array Temperature Modulation](https://archive.ics.uci.edu/dataset/487/gas+sensor+array+temperature+modulation)

#### Key Variables

- **Target Variable 🎯:** `Humidity (%r.h.)` - The ground-truth relative humidity. This was chosen over `CO (ppm)` because its continuous nature and variability provided a better testing ground for advanced models.
- **Primary Input Features 📈:** `R1` through `R14` (MOhm) - The core electrical resistance readings from the 14 MOX sensors.
- **Crucial Contextual Feature ⚡:** `Heater voltage (V)` - The modulated voltage controlling the sensor temperature. Its cyclical pattern is a key source of temporal information for sequence-aware models.
- **Environmental Features 🌡️:** `Temperature (C)` and `Flow rate (mL/min)` - Ambient conditions that provide additional context for the model.

---

### 🛠️ Data Preprocessing & Strategy

A robust data pipeline is the bedrock of any successful machine learning project. Given the temporal nature of the data, a chronological split was essential to prevent data leakage and simulate a real-world deployment scenario.

1.  **Chronological Data Split:** The dataset was split into training (70%), validation (15%), and testing (15%) sets. This ensures the model is trained on past data and evaluated on unseen future data.
2.  **Feature Scaling:** `StandardScaler` from scikit-learn was employed to normalize the features. The scaler was **fit exclusively on the training data** and then used to transform the validation and test sets. This is a critical step to prevent information from the future (validation/test sets) from "leaking" into the training process. A separate scaler was used for the target variable for the same reason.

---

### 📊 Phase 1: Establishing a Strong Baseline

Before deploying complex deep learning models, it's vital to establish a performance baseline with simpler, classical machine learning algorithms. This helps to justify the added complexity and computational cost of neural networks.

#### The Great Model Hunt 🏹

An automated script iterated through all regression models available in scikit-learn, training each on the scaled training data and evaluating its performance on the validation set.

The top 5 contenders emerged:

1.  **HistGradientBoostingRegressor:** RMSE: 4.3483
2.  **MLPRegressor:** RMSE: 4.6564
3.  **ExtraTreesRegressor:** RMSE: 4.7341
4.  **NuSVR:** RMSE: 4.8927
5.  **QuantileRegressor:** RMSE: 4.8943

The `HistGradientBoostingRegressor` was crowned the champion of classical models. After retraining on the combined training and validation sets, it achieved a **Final Test RMSE of 7.6233**.

#### Visualization: HistGradientBoostingRegressor Performance

![actual vs. predicted values for the HistGradientBoostingRegressor model](img/HistGradientBoostingRegressor.png)

---

### 🧠 Initial Neural Network Foray

With a solid baseline established, the next step was to explore the capabilities of a simple Artificial Neural Network (ANN). A manual hyperparameter search was conducted to find an optimal architecture.

- **Best ANN Architecture:**
  - **Hidden Layer 1:** 512 neurons
  - **Hidden Layer 2:** 128 neurons
  - **Dropout:** 0 (No dropout)
  - **Learning Rate:** 0.001

This simple, non-sequential neural network significantly outperformed the best classical model, achieving a **Final Test RMSE of 5.3142**.

#### Visualization: ANN Performance

![actual vs. predicted values for the ANN model](img/ANN.png)

---

### 🏆 Initial Findings & Justification for Deep Learning

The results from this initial phase were clear and compelling:

| Model                         | Final Test RMSE |
| :---------------------------- | :-------------- |
| HistGradientBoostingRegressor | 7.6233          |
| Simple ANN                    | **5.3142**      |

Even a basic feed-forward neural network outperformed a highly optimized gradient boosting model by a significant margin (~30% improvement in RMSE). This strongly suggests that the underlying relationships within the data are deeply non-linear and that neural architectures are better suited to capture this complexity.

This success provided a strong justification for proceeding with more sophisticated, sequence-aware deep learning models like LSTMs, which are specifically designed to learn from temporal dependencies.

### 🏛️ Expanding the Baseline: Statistical Time-Series Models

To ensure a truly comprehensive benchmark, the analysis was extended to include two titans of classical time-series forecasting: **Prophet** and **SARIMAX**. These models approach the problem from a statistical perspective, focusing on trends, seasonality, and auto-correlation, providing a different angle of attack compared to the feature-based regression approach of machine learning models.

#### Prophet: A Test of Seasonality-Driven Forecasting 📅

Prophet, developed by Facebook, is a powerful tool designed to handle time-series data with strong seasonal effects (e.g., daily, weekly, yearly) and holiday impacts.

- **Methodology:** The model was configured to use all 16 available regressors (the 14 sensor readings plus heater voltage and temperature) to aid its forecast.
- **Results:** Despite its capabilities, Prophet struggled with this specific dataset, yielding a **Final Test RMSE of 37.7467**.
- **Analysis:** This result highlights a fundamental mismatch between the model and the problem. Prophet is optimized for human-scale, time-based seasonalities, which are absent in this high-frequency sensor data. The model's poor performance confirms that the predictive power lies not in a simple time-based trend, but in the complex, non-linear interactions between the sensor inputs, which Prophet is not designed to capture.

#### Visualization: Prophet Performance

![actual vs. predicted values for the Prophet model](img/Prophet.png)

#### SARIMAX: A Deep Dive into Statistical Rigor ARIMA

SARIMAX (Seasonal AutoRegressive Integrated Moving Average with eXogenous regressors) is a highly sophisticated and rigorous statistical model. Unlike a brute-force approach, the model's parameters were intelligently derived from the Exploratory Data Analysis (EDA).

- **Methodology & Parameter Selection:**
  - **Order (p,d,q): (1,1,1)** - Selected based on the PACF plot (which showed a sharp cutoff at lag 1) and the need for differencing to stabilize the series.
  - **Seasonal Order (P,D,Q,m): (1,1,1,190)** - The seasonal period `m=190` was brilliantly identified as corresponding to the ~55-second heater modulation cycle, a key physical driver in the system.
  - **Practical Challenges:** Due to the high dimensionality of the 16 regressors and the sheer size of the dataset, a direct application of SARIMAX was computationally infeasible. To overcome this, **Principal Component Analysis (PCA)** was used to reduce the sensor features to 3 principal components, and the model was trained on a smaller subsample of the data. Forecasting was performed in batches to manage memory constraints.
- **Results:** The meticulously configured SARIMAX model achieved a **Final Test RMSE of 14.6500**.
- **Analysis:** While a significant improvement over Prophet, SARIMAX was still outperformed by the non-linear machine learning models. Its underlying linear assumptions, even with seasonal components, could not fully model the rich, non-linear interplay between the sensor inputs. Furthermore, the computational overhead and complex tuning process make it less practical for this specific high-dimensional regression task.

#### Visualization: SARIMAX Performance

![actual vs. predicted values for the SARIMAX model](img/SARIMAX.png)

---

### 🧠 Phase 2: Advanced Deep Learning Architecture - The LSTM

The initial success with a simple ANN confirmed the data's suitability for neural networks. However, a standard ANN treats each data point independently, ignoring the crucial element of _time_. To truly unlock the predictive power of the sensor data, a model that understands sequences was required. Enter the **Long Short-Term Memory (LSTM)** network, a specialized type of Recurrent Neural Network (RNN) perfectly suited for learning from time-series data, implemented here using **PyTorch**.

#### The Power of Sequences ⏳

Unlike a simple ANN, an LSTM maintains an internal state (memory) that allows it to retain information from previous time steps. This is critical for the gas sensor data, where the response at any given moment is dependent on the recent history of heater voltage cycles and gas concentrations.

The core challenge was to transform the flat, tabular data into sequences that the LSTM could process. This was achieved through a **sliding window** approach:

1.  **Windowing:** The data was segmented into sequences of a fixed `seq_length`.
2.  **Forecasting:** The model was tasked with predicting the humidity at the very next time step after each sequence.
3.  **Data Handling:** A custom `TimeSeriesDataset` class, inheriting from PyTorch's `Dataset`, was created. This class, combined with the `DataLoader`, provides a memory-efficient pipeline that generates batches of sequential data on-the-fly during training.

#### Building the LSTM Model with PyTorch 🏗️

A robust LSTM architecture was designed as a custom `nn.Module`. The model consists of several key components:

- **LSTM Layer (`nn.LSTM`):** The core of the model, which processes the input sequences and learns the temporal dependencies. The architecture was designed to be flexible, allowing for multiple layers and the inclusion of dropout for regularization.
- **Dense (Fully Connected) Layer (`nn.Linear`):** This layer takes the output from the final time step of the LSTM layer and maps it to a single output value—our predicted humidity.

The entire workflow, from data preparation to final evaluation, was encapsulated in a `LSTM_Forecaster` class. This class manages the model, the `MSELoss` criterion, the `Adam` optimizer, and the custom training and validation loops.

#### Training and Evaluation ⚙️

The training process was meticulously controlled within a custom `train_and_validate` function. Instead of relying on high-level callbacks, this function manually executes the training loop for a set number of epochs:

- It iterates through batches of data provided by the `DataLoader`.
- For each batch, it performs a forward pass, calculates the loss, executes a backward pass to compute gradients, and updates the model's weights using the optimizer.
- After each epoch, the model is evaluated on the validation set. The model state with the lowest validation Root Mean Squared Error (RMSE) is saved, ensuring that we retain the best-performing model and prevent overfitting. This methodical approach provides granular control and transparency over the entire training lifecycle.

### 🏆 Final Results & Model Comparison

The LSTM model demonstrated a remarkable improvement over all previous attempts. It successfully captured the intricate temporal dynamics of the sensor data, leading to a state-of-the-art performance for this task.

Here is the final comparison of all models evaluated on the unseen test set:

| Model Architecture            | Final Test RMSE | Key Characteristic                       |
| :---------------------------- | :-------------- | :--------------------------------------- |
| Prophet                       | 37.7467         | Statistical (Seasonality-Focused)        |
| SARIMAX                       | 14.6500         | Statistical (Auto-Correlation Focused)   |
| HistGradientBoostingRegressor | 7.6233          | Best Classical ML Model                  |
| Simple ANN                    | 5.3142          | Basic Neural Network (no time awareness) |
| **LSTM (Deep Learning)**      | **1.4127**      | **Sequence-Aware Neural Network**        |

The LSTM model achieved a **Final Test RMSE of 1.4127**, a staggering **73% improvement** over the simple ANN and an **81% improvement** over the best classical machine learning model. This result unequivocally demonstrates the power of using sequence-aware deep learning architectures for complex time-series forecasting tasks.

#### Visualization: LSTM Performance

![actual vs. predicted values for the final LSTM model](img/LSTM.png)

---

### 🚀 Future Improvements & Scalability

This project lays a strong foundation, but there are always avenues for enhancement and innovation.

- **Architectural Exploration:** While the LSTM performed exceptionally well, other advanced architectures could be explored. A **Gated Recurrent Unit (GRU)** offers similar performance with less computational overhead. For capturing even longer-term dependencies, a **Transformer-based model** with its attention mechanism could yield further improvements.
- **Hyperparameter Optimization:** A more exhaustive, automated hyperparameter tuning process using powerful libraries like **Optuna** or **Ray Tune** could potentially squeeze out additional performance gains by systematically exploring a wider range of configurations.
- **Feature Engineering:** Deeper analysis could reveal new features. For example, creating lagged features or interaction terms (e.g., `Heater_voltage * R1`) might provide the model with more explicit signals.
- **Scalability:** The current system, built with **PyTorch** and its `Dataset` and `DataLoader` API, is inherently scalable. This combination can efficiently handle massive datasets that don't fit in RAM by loading data in batches. For a production environment, the trained model can be deployed via services like **TorchServe** or hosted on cloud platforms (AWS, GCP, Azure) using services like Amazon SageMaker or Google Vertex AI, allowing it to handle high-throughput, real-time prediction requests with ease.
