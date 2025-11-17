import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import pickle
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
# DataLoader 생성
# ===============================
def create_data_loaders(X_train, y_train, X_val, y_val, batch_size):
    X_train = torch.from_numpy(X_train).float()
    y_train = torch.from_numpy(y_train).float()
    X_val = torch.from_numpy(X_val).float()
    y_val = torch.from_numpy(y_val).float()
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(X_val, y_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

# ===============================
# LSTM 모델 클래스
# ===============================
class SequenceModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=1):
        super(SequenceModel, self).__init__()
        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# ===============================
# EarlyStopping 클래스
# ===============================
class EarlyStopping:
    def __init__(self, patience=10, verbose=False, delta=0, path="checkpoint.pt"):
        self.patience, self.verbose, self.delta, self.path = patience, verbose, delta, path
        self.counter, self.best_score, self.early_stop, self.val_loss_min = 0, None, False, np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...")
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

# ===============================
# 모델 학습 함수
# ===============================
def train_model(model, train_loader, val_loader, device, num_epochs, learning_rate, patience=10):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    early_stopping = EarlyStopping(patience=patience, verbose=True)

    for epoch in range(num_epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            output = model(batch_X)
            loss = criterion(output, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                output = model(batch_X)
                val_losses.append(criterion(output, batch_y).item())

        val_loss = np.mean(val_losses)
        print(f"Epoch [{epoch+1}/{num_epochs}], Val Loss: {val_loss:.6f}")

        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered.")
            break

    model.load_state_dict(torch.load("checkpoint.pt"))
    return model

# ===============================
# 메인 실행
# ===============================
if __name__ == "__main__":
    # 설정
    target_col = "elev"
    seq_length = 30
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    patience = 10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("model", exist_ok=True)

    # 데이터 로드
    train_df = pd.read_csv("data/train_processed.csv")

    results = {}

    for station in train_df['code_new'].unique():
        print(f"\n===== Training for station {station} =====")

        station_data = train_df[train_df['code_new'] == station].drop(columns=['code_new']).reset_index(drop=True)

        # 정규화
        scaled_data, scaler_dict = apply_normalization(station_data, is_train=True)
        scaled_data = scaled_data.select_dtypes(include=['float64', 'float32', 'int64', 'int32'])

        # 시퀀스 생성
        X, y = create_multivariate_sequences(scaled_data, target_col, seq_length)

        # Train/Val 분리
        val_ratio = 0.1
        val_size = int(len(X) * val_ratio)
        X_val, y_val = X[-val_size:], y[-val_size:]
        X_train, y_train = X[:-val_size], y[:-val_size]

        # DataLoader
        train_loader, val_loader = create_data_loaders(X_train, y_train, X_val, y_val, batch_size)

        # 모델 정의
        input_size = X.shape[2]
        model = SequenceModel(input_size=input_size, hidden_size=64, num_layers=2, output_size=1).to(device)

        # 학습
        model = train_model(model, train_loader, val_loader, device, num_epochs, learning_rate, patience)

        # 모델 저장
        model_path = f"model/SequenceModel_{station}_py.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_size": input_size
        }, model_path)

        # 스케일러 저장
        scaler_path = f"model/scaler_{station}_py.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler_dict, f)

        print(f"✅ Saved model to {model_path}")
        print(f"✅ Saved scaler to {scaler_path}")

    print("🎉 All stations trained successfully!")
