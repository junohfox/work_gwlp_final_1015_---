import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ===============================
# 1. 데이터 로드 함수
# ===============================
def load_and_sort_data(train_path, test_path):
    train_df = pd.read_csv(train_path, encoding='cp949').sort_values(["code_new", "ymd"])
    train_df["ymd"] = pd.to_datetime(train_df["ymd"])
    test_df = pd.read_csv(test_path, encoding='cp949').sort_values(["code_new", "ymd"])
    test_df["ymd"] = pd.to_datetime(test_df["ymd"])
    return train_df, test_df


# ===============================
# 2. 결측치 보간 함수
# ===============================
def interpolate_data(df):
    return df.groupby("code_new", group_keys=False).apply(
        lambda g: g.set_index("ymd").interpolate(method="time").bfill().ffill().reset_index()
    )


# ===============================
# 3. 특성공학 함수
# ===============================
def feature_engineering_station(group):
    group = group.sort_values('ymd').copy()
    
    # 시간 기반
    group['month'] = group['ymd'].dt.month
    group['day'] = group['ymd'].dt.day
    group['hour'] = group['ymd'].dt.hour
    group['month_sin'] = np.sin(2 * np.pi * group['month'] / 12)
    group['month_cos'] = np.cos(2 * np.pi * group['month'] / 12)
    group['hour_sin'] = np.sin(2 * np.pi * group['hour'] / 24)
    group['hour_cos'] = np.cos(2 * np.pi * group['hour'] / 24)
    
    # lag features
    for lag in [1,3,7,14,30]:
        group[f'강수량(mm)_lag_{lag}'] = group['강수량(mm)'].shift(lag*24)
        group[f'ec_lag_{lag}'] = group['ec'].shift(lag*24)
    
    # 이동합/이동평균
    group['강수량(mm)_3d_sum'] = group['강수량(mm)'].rolling(window=3*24, min_periods=1).sum()
    group['강수량(mm)_7d_sum'] = group['강수량(mm)'].rolling(window=7*24, min_periods=1).sum()
    group['기온(°C)_3d_mean'] = group['기온(°C)'].rolling(window=3*24, min_periods=1).mean()
    group['지면온도(°C)_3d_mean'] = group['지면온도(°C)'].rolling(window=3*24, min_periods=1).mean()
    
    # 상호작용/증발 지표
    group['humidity_frac'] = group['습도(%)'] / 100.0
    group['potential_evap'] = group['풍속(m/s)'] * (1 - group['humidity_frac'])
    group['net_precip'] = group['강수량(mm)'] - group['potential_evap']
    group['delta_pressure'] = group['현지기압(hPa)'].diff()
    group['delta_temp'] = group['지면온도(°C)'] - group['wtemp']
    group['delta_ec'] = group['ec'].diff()
    
    # 추가 파생 변수
    group['K_log'] = np.log1p(group['K'])
    group['K_times_precip_3'] = group['K_log'] * group['강수량(mm)_3d_sum']
    group["precip_elev_interaction"] = group["강수량(mm)"] * group["EL_m"]
    return group


# ===============================
# 4. 정규화 함수
# ===============================
def apply_normalization(df, is_train=True, scaler_dict=None):
    if scaler_dict is None:
        scaler_dict = {}

    groundwater_cols = [col for col in df.columns if 'elev' in col]
    if groundwater_cols:
        if is_train:
            scaler_elev = MinMaxScaler()
            df[groundwater_cols] = scaler_elev.fit_transform(df[groundwater_cols])
            scaler_dict['elev'] = scaler_elev
        else:
            df[groundwater_cols] = scaler_dict['elev'].transform(df[groundwater_cols])
    
    weather_cols = [
        col for col in df.columns
        if "elev" not in col and col not in ["code_new", "ymd"]
    ]

    for col in weather_cols:
        if is_train:
            scaler = StandardScaler()
            df[col] = scaler.fit_transform(df[[col]]).flatten()
            scaler_dict[col] = scaler
        else:
            df[col] = scaler_dict[col].transform(df[[col]]).flatten()
    
    return df, scaler_dict


# ===============================
# 5. 메인 실행부
# ===============================
if __name__ == "__main__":
    # 1️⃣ 데이터 불러오기
    train_df, test_df = load_and_sort_data(
        "data/2014_2020_시계열_지하수_기상_train.csv",
        "data/2021_2023_시계열_지하수_기상_test.csv"
    )

    # 2️⃣ 결측치 보간
    train_df = interpolate_data(train_df)
    test_df = interpolate_data(test_df)

    # 3️⃣ K, EL_m 매핑
    k_vals = [0.0132, 0.01879, 0.1507, 0.0008457,
              0.004522, 0.000794, 0.0001332, 0.00159,
              0.000171, 0.000382, 0.0003328, 0.0003048]
    EL_m = [108.29, 204.58, 59.17, 82.07, 84.72, 144.22,
            128.91, 226.849, 218.862, 30.203, 8.38, 116.75]

    train_df["K"] = train_df["code_new"].map(dict(zip(train_df["code_new"].unique(), k_vals)))
    train_df["EL_m"] = train_df["code_new"].map(dict(zip(train_df["code_new"].unique(), EL_m)))
    test_df["K"] = test_df["code_new"].map(dict(zip(test_df["code_new"].unique(), k_vals)))
    test_df["EL_m"] = test_df["code_new"].map(dict(zip(test_df["code_new"].unique(), EL_m)))

    # 4️⃣ 특성공학 적용
    train_df_fe = train_df.groupby('code_new').apply(feature_engineering_station).reset_index(drop=True)
    test_df_fe = test_df.groupby('code_new').apply(feature_engineering_station).reset_index(drop=True)

    # 5️⃣ 결측치 처리
    lag_cols = [col for col in train_df_fe.columns if 'lag' in col]
    diff_cols = ['delta_pressure', 'delta_temp', 'delta_ec']

    for df in [train_df_fe, test_df_fe]:
        df[lag_cols] = df[lag_cols].fillna(0)
        df[diff_cols] = df[diff_cols].fillna(0)
        df.interpolate(method='linear', inplace=True)

    # 6️⃣ 불필요한 고정값 제거
    constant_cols = ['K', 'EL_m', 'K_log']
    train_df_fe.drop(columns=constant_cols, inplace=True)
    test_df_fe.drop(columns=constant_cols, inplace=True)

    # 7️⃣ 저장
    train_df_fe.to_csv("data/train_processed_py.csv", encoding="utf-8", index=False)
    test_df_fe.to_csv("data/test_processed_py.csv", encoding="utf-8", index=False)

    # 8️⃣ 정규화
    train_scaled, scalers = apply_normalization(train_df_fe, is_train=True)
    test_scaled, _ = apply_normalization(test_df_fe, is_train=False, scaler_dict=scalers)

    train_scaled.to_csv("data/train_processed_normal_py.csv", encoding="utf-8", index=False)
    test_scaled.to_csv("data/test_processed_normal_py.csv", encoding="utf-8", index=False)

    print("✅ Preprocessing complete. Processed files saved.")
