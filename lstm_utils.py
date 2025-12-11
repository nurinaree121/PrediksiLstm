import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# -----------------------------
# PREPROCESS DATA
# -----------------------------
def preprocess_data(df, feature_cols, target_col):
    """
    Scaling fitur dan target menggunakan MinMaxScaler
    Hanya kolom numerik yang diproses, drop NaN
    df: dataframe
    feature_cols: list kolom fitur
    target_col: kolom target
    """
    # Pastikan kolom numerik
    df = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    df = df.dropna()

    X = df[feature_cols].values
    y = df[target_col].values.reshape(-1,1)

    scaler_X = MinMaxScaler(feature_range=(0,1))
    scaler_y = MinMaxScaler(feature_range=(0,1))

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    return X_scaled, y_scaled, scaler_X, scaler_y

# -----------------------------
# BUAT DATASET UNTUK LSTM
# -----------------------------
def create_dataset(X, y, time_step=60):
    """
    Membuat sequence untuk LSTM
    """
    Xs, ys = [], []
    for i in range(len(X) - time_step):
        Xs.append(X[i:(i+time_step)])
        ys.append(y[i+time_step])
    return np.array(Xs), np.array(ys)

# -----------------------------
# BANGUN MODEL LSTM
# -----------------------------
def build_lstm_model(time_step, feature_dim, units=100, dropout=0.2):
# def build_lstm_model(time_step, feature_dim, units=1, dropout=0.0):

    """
    time_step: panjang sequence
    feature_dim: jumlah fitur
    units: jumlah neuron LSTM
    dropout: dropout rate
    """
    model = Sequential([
        LSTM(units, return_sequences=True, input_shape=(time_step, feature_dim)),
        Dropout(dropout),
        LSTM(units, return_sequences=False),
        Dropout(dropout),
        Dense(units//4),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model
    # model = Sequential([
    #     LSTM(units, return_sequences=False, input_shape=(time_step, feature_dim)),
    #     Dense(1)  # output langsung 1 neuron (Close)
    # ])
    # model.compile(optimizer='adam', loss='mean_squared_error')
    # return model


# -----------------------------
# TRAINING MODEL
# -----------------------------
# def train_model(model, X_train, y_train, epochs=50, batch_size=32, val_split=0.1):
#     """
#     Melatih model dengan EarlyStopping otomatis
#     """
#     early_stop = EarlyStopping(
#         monitor='val_loss',
#         patience=5,
#         restore_best_weights=True
#     )

#     history = model.fit(
#         X_train, y_train,
#         epochs=epochs,
#         batch_size=batch_size,
#         validation_split=val_split,
#         callbacks=[early_stop]
#     )

#     return model, history

# -----------------------------
# EVALUASI MODEL
# -----------------------------
def evaluate_model(model, X_test, y_test, scaler_y):
    """
    Mengembalikan prediksi, actual, RMSE, MAPE, dan Akurasi
    """
    predictions = model.predict(X_test)
    predictions = scaler_y.inverse_transform(predictions)
    y_true = scaler_y.inverse_transform(y_test)

    # RMSE
    rmse = np.sqrt(np.mean((predictions - y_true) ** 2))

    # MAPE (%)
    mape = np.mean(np.abs((y_true - predictions) / y_true)) * 100

    # Akurasi
    accuracy = 100 - mape

    return predictions, y_true, rmse, mape, accuracy


# -----------------------------
# PREDIKSI HARI KE DEPAN
# -----------------------------
def predict_future_days(model, last_sequence, scaler_X, scaler_y, days=7):
    """
    last_sequence: array 2D (time_step, feature_dim)
    Mengembalikan prediksi Close untuk beberapa hari ke depan
    """
    predictions = []
    current_sequence = last_sequence.copy()

    for _ in range(days):
        next_pred = model.predict(current_sequence.reshape(1, current_sequence.shape[0], current_sequence.shape[1]))
        predictions.append(next_pred[0,0])

        # Update sequence: hanya kolom Close diganti
        next_row = current_sequence[-1].copy()
        next_row[3] = next_pred  # index 3 = Close
        current_sequence = np.vstack([current_sequence[1:], next_row])

    return scaler_y.inverse_transform(np.array(predictions).reshape(-1,1))