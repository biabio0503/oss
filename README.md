# ClimbDiff

같은 볼더링 문제의 성공 참조 영상과 대상 시도 영상에서 **관찰되는 2D 움직임 차이**를 찾는 로컬 Python CLI입니다. 분석 결과는 실패의 원인이나 정답 자세가 아닙니다. 서로 다른 사람을 비교할 수 있지만 체형·유연성·촬영 각도·풀이 방식 차이는 정규화만으로 제거되지 않습니다.

> **현재 상태: 초기 프로토타입.** 합성 pose 데이터로 분석 파이프라인을 검증했으며, 실제 클라이밍 영상과 MediaPipe 모델을 이용한 검증은 아직 하지 않았습니다. 영상 추출 단계의 호환성과 결과 품질은 실제 영상으로 확인해야 합니다.

## 준비

Python 3.10–3.12와 pip가 필요합니다. 영상 분석은 지원되는 운영체제에서 OpenCV 및 MediaPipe와 별도의 Pose Landmarker 모델 파일이 필요합니다.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install -e '.[video]'
```

[MediaPipe Pose Landmarker 모델 페이지](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models)에서 Pose Landmarker 모델(.task)을 내려받은 뒤 `--model`에 경로를 지정하세요. 모델은 이 저장소에 포함하거나 자동으로 내려받지 않습니다. 이용 전 해당 모델의 사용 조건을 확인하세요. CSV 분석만 할 때는 `python -m pip install -e .`로 충분합니다.

## 사용

같은 문제를 같은 카메라 위치에서 촬영한 영상들을 준비하세요. 전신이 보이는 고정 카메라를 권장합니다. 시작 전 대기, 착지 후 장면은 미리 잘라내고, 풀이 방식(beta)이 다른 참조 영상은 따로 분석하세요. 이 버전은 자동 trim을 하지 않습니다.

```text
dataset/
  reference_success/     # 성공 영상 (비슷한 beta)
  target_attempts/       # 대상 시도 영상
```

```bash
# 한 쌍의 영상
climbdiff compare --reference ref.mp4 --target mine.mp4 --model models/pose_landmarker.task --output results/pair

# 여러 영상의 그룹 비교
climbdiff analyze --reference dataset/reference_success --target dataset/target_attempts \
  --model models/pose_landmarker.task --output results/group

# 영상 하나에서 자세 추출
climbdiff extract climb.mp4 --model models/pose_landmarker.task --output poses/climb.csv
```

`compare`와 `analyze`는 파일 또는 폴더를 받습니다. 폴더에서는 MP4, MOV, ClimbDiff pose CSV를 읽습니다. 그룹마다 3개 이상을 권장하며 한 개씩도 가능합니다. 하나씩일 때는 반복 패턴이나 통계적 유의성을 주장하지 않습니다. 명령어 옵션은 `climbdiff analyze --help`를 확인하세요.

### 영상 없이 예제 실행

아래 예제는 실사 영상이 **아닌 인공 관절 좌표**를 생성합니다. 설치 없이 저장소 루트에서 NumPy가 있는 Python으로도 실행할 수 있습니다.

```bash
python -m examples.make_synthetic
python -m climbdiff analyze --reference examples/synthetic/reference \
  --target examples/synthetic/target --output results/synthetic
```

## 분석 방법

1. 기본 초당 10프레임으로 MediaPipe 33개 관절의 이미지 좌표와 visibility를 기록합니다.
2. confidence 기준 미달 점을 결측 처리하고 양쪽이 관측된 짧은 간격만 보간합니다. 긴 결측은 그대로 유지합니다.
3. 어깨 중심–골반 중심 거리의 영상별 중앙값으로 나누고, 첫 관측 골반 위치를 기준으로 이동시킵니다. 팔·다리 뻗음은 양쪽 관절 사이의 직선 거리 / 두 분절 길이의 합입니다.
4. 골반·손목 위치를 바탕으로 참조 영상의 medoid를 선택하고 동적 시간 정렬(DTW)을 수행합니다. 대상 영상의 끝은 참조의 중간에서 종료될 수 있습니다. 비교되지 않은 이후 구간을 만들지 않습니다. 정렬은 시작 위치가 비슷하다는 가정을 사용합니다.
5. 관절 각도, 뻗음 비율, 골반·손목 위치, 골반 속도를 기준 진행률의 5% 창마다 비교합니다. 우선순위는 특성별 수동 기준으로 나눈 차이 크기, 두 그룹 사이 차이 방향의 일관성, 창에 참여한 시도 비율을 곱한 탐색 점수입니다. **통계적 유의성이나 검증된 운동 점수가 아닙니다.**

`hip_x/y`는 첫 골반 위치 대비 몸통 길이 단위의 화면상 이동이고 `wrist_x`는 현재 골반 기준 상대 위치입니다. 화면 y는 아래 방향이 양수입니다. `hip_speed`는 몸통 길이/초입니다. 촬영 각도와 거리 변화, 가림, 포즈 추정 오차가 결과에 영향을 줍니다. 품질 지표는 모든 33개 관절·프레임 기준 원본 검출 비율과 보간 비율이며, 높은 값이 정확성을 보증하지 않습니다.

## 결과

- `report.txt`: 상위 차이, 그룹별 평균과 표본 수, 주의문
- `result.json`: 설정, 시도별 품질, 정렬된 범위, 상위 결과
- `comparison.csv`: 각 진행 구간·특성별 평균, 표준편차, 차이, 일관성, 참여 비율과 점수
- `alignment.csv`: 각 시도 진행률과 참조 진행률의 정렬 경로
- `poses/`: 각 입력 영상·CSV에서 생성한 원본 관절 좌표와 시간

`standardized_difference`는 두 그룹 각각 두 개 이상의 유효 관측치와 0보다 큰 합동 표준편차가 있을 때만 제공합니다. 분모가 0이거나 표본이 부족하면 빈 값입니다. 결과는 시도 단위의 평균을 사용하며, 그룹 내 인물·시도 간 독립성을 보장하지 않습니다. 결과의 진행률은 참조 medoid 기준이며 실제 시간은 `poses/`에서 확인할 수 있습니다.

## 현재 한계와 다음 단계

- 영상 자동 trim, 홀드 감지, 동작 시작 순서, 3D 분석, 타임라인 이미지, pose 캐시는 아직 구현하지 않았습니다.
- 대상이 시작 위치부터 너무 다르거나 가림이 심하면 정렬이 잘못될 수 있습니다. 실제 영상과 pose CSV·alignment CSV를 함께 검토하세요.
- 각도, 크기 정규화, 결측 처리, 부분 정렬과 CSV 파이프라인의 합성 데이터 테스트를 제공합니다. 실제 영상 정확도나 개인 간 비교의 유효성을 입증하지는 않습니다.

## 테스트

```bash
python -m unittest discover -s tests -v
```

## 참고 자료

- [MediaPipe Pose Landmarker 개요 및 모델](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [MediaPipe Pose Landmarker Python 가이드](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)
- [OpenCV VideoCapture 문서](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- DTW는 일반적인 동적 계획법을 바탕으로 이 저장소에서 직접 구현했습니다.

이 프로젝트 코드는 MIT 라이선스입니다. MediaPipe, OpenCV, NumPy와 별도로 내려받는 모델에는 각자의 라이선스 및 사용 조건이 적용됩니다. 개인의 영상은 촬영자와 당사자의 동의를 받고 다루세요.
