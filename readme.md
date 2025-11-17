# AI 기반 지하 수위 예측 분석 모델

> 과거 7년간의 기상 및 지하수위 데이터를 활용하여, 최근 3년간의 7일전 지하수위 데이터를 사용하여 향후 지하수위를 예측하는 AI모델

## 설치 / 준비 (실행환경)
- Python >= 3.12
- Pytorch >= 2.7.
	-가능하면 GPU 사용(cu126)
- sklearn >= 1.7
- pandas >= 2.3


## 데이터 설명
| 파일명 | 설명 | 형식 | 비고 |
|--------|------|------|------|
| `data/2014_2020_시계열_지하수_기상_train.csv` | 학습용 데이터 | CSV | 날짜, 관측소 코드, 지하수위 등 포함 |
| `data/2021_2023_시계열_지하수_기상_test.csv`  | 테스트 데이터 | CSV | 날짜, 관측소 코드 포함 |
| `data/test_processed.csv` | 학습용 전처리 및 특성공학 데이터 | CSV | 날짜, 관측소 코드, 지하수위 등 포함 |
| `data/train_processed.csv`  | 테스트 전처리 및 특성공학 데이터 | CSV | 날짜, 관측소 코드 포함 |
| `model/Trans/scaler_1_1.pkl`     | 정규화용 Scaler | Pickle | 학습 시 사용한 Scaler 저장 |
| `model/Trans/SequenceModel_1_1.pt`     | 학습된 모델 가중치 | Pytorch Model | LSTM+Transformer 결합 모델의 학습 완료된 파라미터 저장 파일 |

## 모델
- **LSTM**  
  - 입력 → LSTM Layers → Fully Connected → 출력

학습된 모델은 관측소별로 분리 저장됩니다.

model/LS/
├─ SequenceModel_1.pt
├─ SequenceModel_2.pt
└─ ...

- **LSTM + Transformer (TransModel)**
 - 입력 → LSTM Layers → Transformer Encoder Layers → Fully Connected → 출력


모델은 관측소별로 학습되어 개별 저장됩니다.

model/Trans/
├─ SequenceModel_1_1.pt
├─ SequenceModel_2_1.pt
└─ ...

## 노트 및 소개

### python
 
### notebook
- 학습 / 추론 수행 방법

- 학습 t(b)_Trans.ipynb
- 추론 predict(b)_Trans.ipynb

1. 학습 수행 방법

모델 학습은 2014~2020년 시계열 지하수 및 기상 데이터를 입력으로 하여 수행하였으며, 다음 절차에 따라 진행된다.

데이터 전처리 및 정규화 (preprocessing.ipynb)

apply_normalization() 함수를 통해 수위(MinMaxScaler) 및 기상 변수(StandardScaler)를 정규화함

결측값은 시계열 보간(temporal interpolation) 방식으로 보완

학습 데이터 구성

시계열 길이(sequence_length=30)을 기준으로 입력 데이터를 슬라이딩 윈도우 방식으로 구성

TensorDataset 및 DataLoader를 활용하여 배치 단위(batch_size=32)로 학습 데이터 생성

모델 학습 실행 (t(b)_Trans.ipynb)

train.py 또는 train_model() 함수를 실행하여 LSTM 또는 LSTM+Transformer 모델 학습 수행

최적화 함수(Optimizer)는 Adam, 손실 함수(Loss)는 MSELoss를 사용

학습 파라미터: epoch=100, learning_rate=0.001, patience=10

2. 추론(예측) 수행 방법

예측은 학습된 모델 가중치를 불러와 2021~2023년 테스트 데이터에 대해 수행한다.

테스트 데이터 전처리 (preprocessing.ipynb)

학습 시 사용한 scaler.pkl을 불러와 동일한 방식으로 입력 데이터 정규화

학습 구간과 동일한 시퀀스 길이(seq_length=30)로 입력 구성

모델 가중치 로드 및 예측 수행

각 관측소에 해당하는 모델 가중치(.pt 파일)를 불러옴

GPU 또는 CPU 환경에서 추론 수행

역정규화 및 결과 저장

예측된 수위 값을 MinMaxScaler를 이용해 실제 단위로 복원

예측 결과는 data/test_df_with_predicted_1.csv 와 metrics_summary_1.csv 형태로 저장

 - 물알림단 지하수위 현황과 예측 및 분석 대시보드 웹서비스 시연 영상 : https://www.awesomescreenshot.com/video/45335614?key=22b6bf02e01734f2ad832fc28d025077

자료는 demo 폴더에 첨부함

## 참고자료

- [kaggle] (https://www.kaggle.com/code/pierrejeanne/groundwater-level-prediction-from-monitoring-data/notebook#1.2:-feature-engineering)
	- 관련 특성공학기법 자료 참고
- [kaggle] https://www.kaggle.com/code/vlarmet/a-super-learner-for-water-availability-forecasting/notebook#Problem-overview
	- 관련 기초 자료를 스크랩


## 라이센스 
MIT
