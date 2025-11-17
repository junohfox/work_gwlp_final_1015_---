import os
import torch
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import pickle
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score
from preprocessing_1010 import apply_normalization

# ===============================
# 시퀀스 생성 함수
# ===============================
def create_multivariate_sequences(data, target_col, seq_length):
    xs, ys = [], []
    data_np = data.values
    target_idx = data.columns.get_loc(target_col)

    for i in range(len(data_np) - seq_length):
        x = data_np[i : i + seq_length]
        y = data_np[i + seq_length, target_idx]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys).reshape(-1, 1)

# ===============================
# LSTM 모델 클래스
# ===============================
class SequenceModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=1):
        super(SequenceModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# ===============================
# 역정규화 함수
# ===============================
def inverse_scale_data(data, scaler_dict, target_column):
    scaler = scaler_dict[target_column]

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n_features = len(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else 1

    if n_features > 1:
        data_full = np.zeros((data.shape[0], n_features))
        target_idx = list(scaler.feature_names_in_).index(target_column)
        data_full[:, target_idx] = data[:, 0]
        inversed = scaler.inverse_transform(data_full)
        return inversed[:, target_idx]
    else:
        return scaler.inverse_transform(data).flatten()

# ===============================
# metrics 계산 함수
# ===============================
def calculate_metrics(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    nse = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    
    r = np.corrcoef(y_true, y_pred)[0, 1]
    alpha = np.std(y_pred) / np.std(y_true)
    beta = np.mean(y_pred) / np.mean(y_true)
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    return {"R2": r2, "RMSE": rmse, "NSE": nse, "KGE": kge}

# ===============================
# evaluate & visualize
# ===============================
def evaluate_and_visualize(model, X_test, y_test, test_df, scaler_dict,
                           target_column, seq_length, device, station_name,
                           save_path="figures"):
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test.to(device)).cpu().numpy()

    predicted_raw = inverse_scale_data(test_outputs, scaler_dict, target_column)
    actual_raw = inverse_scale_data(y_test.numpy(), scaler_dict, target_column)
    
    os.makedirs(save_path, exist_ok=True)
    figure_file = os.path.join(save_path, f"{station_name}_{target_column}_prediction.png")

    plt.figure(figsize=(15,7))
    plt.plot(test_df.index[seq_length:], actual_raw, label="Actual", color="blue")
    plt.plot(test_df.index[seq_length:], predicted_raw, label="Predicted", color="red", linestyle="--")
    plt.xlabel("Date")
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figure_file)
    plt.close()
    
    print(f"Figure saved to: {figure_file}")
    return predicted_raw, actual_raw

# ===============================
# 메인 실행
# ===============================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_col = "elev"
    seq_length = 30

    test_df = pd.read_csv("data/test_processed.csv")
    test_df_with_pred = test_df.copy()
    test_df_with_pred["predicted_elev"] = np.nan

    results = {}
    metrics_summary = {}

    for station in test_df['code_new'].unique():
        print(f"\n===== Predicting for station {station} =====")

        station_data = test_df[test_df['code_new']==station].drop(columns=['code_new']).reset_index(drop=True)

        # 모델 로드
        model_path = f"model/LS/SequenceModel_{station}.pt"
        checkpoint = torch.load(model_path, map_location=device)
        input_size = checkpoint["input_size"]

        model = SequenceModel(input_size=input_size).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        # scaler 로드
        scaler_path = f"model/LS/scaler_{station}.pkl"
        with open(scaler_path, 'rb') as f:
            scaler_dict = pickle.load(f)

        # 스케일링
        scaled_data, _ = apply_normalization(station_data, is_train=False, scaler_dict=scaler_dict)
        scaled_data = scaled_data.select_dtypes(include=['float64','float32','int64','int32'])

        # 시퀀스 생성
        X_test, y_test = create_multivariate_sequences(scaled_data, target_col, seq_length)
        X_test_tensor = torch.from_numpy(X_test).float()
        y_test_tensor = torch.from_numpy(y_test).float()

        # 모델 예측
        predicted_raw, actual_raw = evaluate_and_visualize(
            model=model,
            X_test=X_test_tensor,
            y_test=y_test_tensor,
            test_df=station_data,
            scaler_dict=scaler_dict,
            target_column=target_col,
            seq_length=seq_length,
            device=device,
            station_name=station,
            save_path="figures"
        )

        # seq_length 앞부분 실제값 패딩
        original_values = test_df[test_df['code_new'] == station][target_col].values
        padded_predicted = np.concatenate([
            original_values[:seq_length],
            predicted_raw
        ])

        idx = test_df_with_pred[test_df_with_pred['code_new']==station].index
        test_df_with_pred.loc[idx, "predicted_elev"] = padded_predicted

        # results 저장
        results[station] = {
            "predicted_raw": predicted_raw,
            "actual_raw": actual_raw,
            "padded_predicted": padded_predicted,
            "original_values": original_values,
            "scaler": scaler_dict
        }

        # metrics 계산
        y_true_model = original_values[seq_length:]
        y_pred_model = predicted_raw
        metrics = calculate_metrics(y_true_model, y_pred_model)
        results[station]["metrics"] = metrics
        metrics_summary[station] = metrics

    # metrics CSV 저장
    metrics_df = pd.DataFrame.from_dict(metrics_summary, orient="index")
    metrics_df.to_csv("data/metrics_summary_py.csv")

    # 예측값 CSV 저장
    test_df_with_pred.to_csv("data/test_df_with_predicted_py.csv", index=False)
    print("Prediction complete. CSV files saved.")
