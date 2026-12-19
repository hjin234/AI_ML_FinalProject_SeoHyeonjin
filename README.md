# 복싱 동작 인식 (Boxing Action Recognition)

스마트폰으로 찍은 복싱 동작 영상을 **MediaPipe 3D 관절 좌표**로 바꾸고, **PyTorch 분류기(1D-CNN)**로
4가지 동작을 분류

| 클래스 | 설명 |
|---|---|
| `hook` | 옆에서 휘두르는 펀치 |
| `straight` | 앞으로 곧게 뻗는 펀치 |
| `uppercut` | 아래에서 위로 올려치는 펀치 |
| `weaving` | 상체를 숙여 피하는 동작 |

**최종 모델: 1D-CNN + 회전 증강 (Exp3)**
- 테스트 window 정확도 **0.874**
- 영상 단위 정확도 **6/8**

---

## 파이프라인

```
영상 (mp4, 24fps)
 → [p1] MediaPipe Pose world landmarks: 프레임마다 33관절 × xyz (엉덩이 중심, m)   (T, 33, 3)
 → [p2] 30프레임 윈도우, 15프레임 간격 (50% 겹침)                                  (N, 30, 99)
 → [p3] 1D-CNN 학습 → 4개 클래스 logit
 → [p5] 테스트 평가: window 정확도, 영상 단위 정확도(윈도우 확률 평균), 혼동행렬
 → [p4, p6, p7] 예측 결과 확인 / 시각화
```

---

## 데이터

| 구분 | 세션 | 구성 | 영상 수 | 윈도우 수 |
|---|---|---|---|---|
| 학습 | s1 | 클래스당 5개 | 20 | 741 |
| 검증 | s1 | 클래스당 1개 (영상 단위 분할) | 4 | 146 |
| 테스트 | **s2** | 클래스당 2개 | 8 | 198 |

- s1은 클래스마다 정면 3개, 45° 3개를 촬영
- 학습/검증은 **영상 단위로 분할** 윈도우가 겹치기 때문에 윈도우 단위로 나누면 데이터 누수 발생
- 테스트셋은 일반화 성능을 보기 위해 **촬영 조건이 다른 세션**으로 따로 구성
- ⚠️ **원본 영상은 촬영자의 얼굴이 나오므로 저장소에 올리지 않음**
  - 대신 추출한 키포인트(`data/raw_keypoints/`, `data/test_keypoints/`)와 데이터셋(`data/dataset/`)을 포함
  - 영상 없이도 p2 → p3 → p5를 그대로 재현 가능

---

## 모델

| | 구조 | 파라미터 |
|---|---|---|
| **1D-CNN** | (B,99,30) → Conv1d(k=5) ×2 + BatchNorm + ReLU → 시간축 평균 풀링 → Dropout 0.3 → Linear 4 | 52,804 |

- 입력은 `(B, 30, 99)`, 출력은 `(B, 4)` logit
- 학습 설정: CrossEntropyLoss, Adam (lr 0.001), batch 16, epoch 30
- **검증 정확도가 가장 높은 epoch**의 가중치 저장

---

## 실험 결과 (테스트셋 s2)

| Exp | 내용 | Val best | Test window | Test 영상 | hook | straight | uppercut | weaving |
|---|---|---|---|---|---|---|---|---|
| 0 | MLP 기본 | 0.973 | 0.818 | 7/8 | 52/57 | 16/37 | 38/48 | 56/56 |
| 1 | + 클래스 가중치 | 0.973 | 0.833 | 7/8 | 51/57 | 15/37 | 43/48 | 56/56 |
| 2 | 1D-CNN (+가중치) | 1.000 | 0.813 | 6/8 | 57/57 | 2/37 | 46/48 | 56/56 |
| **3** | **1D-CNN + 회전 증강 ±45°** | **1.000** | **0.874** | 6/8 | 57/57 | 15/37 | 45/48 | 56/56 |

- **클래스 가중치 (Exp1)**
  - 가중치 = `N / (클래스 수 × 클래스별 개수)`
  - weaving 윈도우가 많은 불균형에 대응했지만 straight는 개선 안됨 즉 straight 오류의 원인은 불균형이 아님
- **회전 증강 (Exp3)**
  - 학습할 때만 샘플마다 세로축(y) 기준으로 −45°~+45° 무작위 회전 적용
  - 엉덩이 중심 좌표를 y축으로 돌리면 카메라가 사람 주위를 옆으로 도는 것과 같은 효과
- **오류 분석**
  - straight가 주로 hook으로 오분류
  - straight는 카메라를 향해 뻗는 동작이라 단안 카메라 기반 MediaPipe가 **깊이(z) 방향 움직임**을 잘 추정하지 못함
  - 정면 영상에서는 팔이 거의 뻗지 않은 것처럼 나옴(팔꿈치 최대 각도 95–140°)
  - 회전 증강으로 straight 정답이 2개에서 15개로 늘었지만, 이미 사라진 깊이 정보까지 복원 불가능

결과 파일 `reports/evaluation/`

| 파일 | 내용 |
|---|---|
| `<exp>_confusion_matrix.png` | 혼동행렬 |
| `<exp>_per_video.csv` | 영상별 예측 |
| `<exp>_per_window.csv` | 윈도우별 예측 |
| `<exp>_train_log.txt` | 학습 로그 |

---

## 설치

```bash
conda env create -f environment.yml
conda activate ai_ml_final
```

- 환경: Python 3.9, PyTorch 2.8.0, MediaPipe 0.10.21
- 전체 목록 `requirements.txt`
- 영상 변환에는 ffmpeg가 필요 `environment.yml`에 포함
---

## 실행 방법 (프로젝트 루트에서)

### 1. 키포인트 추출 (영상 필요)
```bash
python scripts/p1_create_raw_keypoints.py
```
- `data/raw_videos/`(학습)와 `data/test_videos/`(테스트)의 mp4를 읽음
- 결과는 `data/raw_keypoints/<class>/`와 `data/test_keypoints/<class>/`에 npz로 저장
- 영상 파일 이름은 `<class>_<session>_<view>_<번호>.mp4` 형식 ex: `hook_s1_front_01.mp4`

### 2. 데이터셋 생성
```bash
python scripts/p2_create_dataset.py
```
`data/dataset/`에 `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `labels.json` 생성

### 3. 학습
```bash
python scripts/p3_train_mlp.py          # Exp0/1 → checkpoints/best_mlp.pth
python scripts/p3_train_1D-CNN.py       # Exp2   → checkpoints/best_cnn.pth
python scripts/p3_train_cnn_rotate.py   # Exp3   → checkpoints/exp3_cnn_rotate.pth
```
- `checkpoints/`에는 실험별 가중치가 이미 들어 있음: `exp0_mlp_raw.pth`, `exp1_class_weight.pth`, `exp2_cnn.pth`, `exp3_cnn_rotate.pth`
- Exp0은 `p3_train_mlp.py`에서 클래스 가중치를 끄고 학습한 결과

### 4. 테스트 평가
```bash
python scripts/p5_evaluate.py --model cnn --model-path checkpoints/exp3_cnn_rotate.pth --name exp3_cnn_rotate
```
`--model`에는 `mlp` 또는 `cnn`을 넣음 결과는 `reports/evaluation/<name>_*`에 저장

### 5. 예측 / 시각화
```bash
python scripts/p4_predict.py                          # 키포인트 파일 하나 예측 + viser 3D 재생
python scripts/p6_visualize_predictions.py --all      # 영상 + 스켈레톤 + 실험별 예측 mp4 (영상 필요)
python scripts/p7_live_viewer.py                      # 실시간 뷰어 → http://localhost:8080 (영상 필요)
```
- **p7 실시간 뷰어**는 원본 영상, 3D 스켈레톤, 실험별 예측, 4개 클래스 확률을 프레임마다 함께 시각화

---

## 폴더 구조

```
checkpoints/          학습된 모델 가중치
data/
  raw_keypoints/      s1 키포인트 (클래스별 npz)
  test_keypoints/     s2 키포인트 (클래스별 npz)
  dataset/            p2 결과 (윈도우 배열, labels.json)
reports/evaluation/   실험별 평가 결과
scripts/              p1 ~ p7 파이프라인
utils/                후처리 함수, 스켈레톤 정의(viser_test.py)
tests/                후처리 함수 테스트
hand_landmarker.task  MediaPipe 손 인식 모델 (p1에서 사용)
```

---

## 후처리와 Unity 시각화

- `scripts/p1_2` ~ `p1_6`, `utils/`의 후처리 함수, `tests/`는 **Assignment 3에서 개발한 후처리 파이프라인을 재사용**
  - 처리 내용: 가시성/결측 처리, 이상치 제거, Savitzky-Golay 스무딩, 발 접지 보정
- 이번 프로젝트에서는 이 파이프라인을 **Unity 아바타로 동작을 재생하는 시각화에만** 사용
- **분류 모델 학습과 평가는 모두 후처리하지 않은 원본 좌표**

```bash
python scripts/p1_6_post_processing_final.py \
  --input-dir data/raw_keypoints/hook --video-dir data/raw_videos \
  --output-dir data/processed/final/hook --work-dir data/processed/work/hook
```

---

## 한계와 개선 방향

- **촬영자 1명, 테스트 영상 8개**: 영상 하나가 정확도를 크게 흔듦
- **단안 카메라의 깊이 추정 한계**: 카메라 방향 동작(straight)의 인식이 어려움
- **검증셋이 학습과 같은 세션**: 촬영 조건 변화를 검증 단계에서 잡지 못함
- 개선 방향:
  - 여러 사람과 여러 각도 데이터 수집
  - 관절 각도·손목-어깨 거리 같은 관계 특징 추가
  - 다른 세션을 검증에 사용
  - 후처리 데이터로 학습해서 비교
