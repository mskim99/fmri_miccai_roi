# fMRI-Prism v10 · 독립 ROI Bank와 G33 → V4 → gen → A12

## ROI Bank로 학습과 추론 실행

`g33_v4_a12.yaml`의 데이터, 동결 fMRI ViT, TRELLIS 경로를 맞추세요. 기본 모드는 `g33.mode=roi`입니다. 아래 명령의 atlas 경로를 실제 정합 파일 폴더로 바꾸거나 기존 soft mask를 쓸 때는 `--roi-masks`를 사용합니다.

```bash
python prism.py --config g33_v4_a12.yaml g33-v4-a12 \
  --subs sub-0001,sub-0006,sub-0007 --atlas-dir ./roi_atlas --gpu 0
```

G33이 학습 객체로 피험자별 여섯 ROI Bank를 만들고 매칭합니다. V4가 Semantic·Appearance 분기와 형상 LoRA를 피험자별로 함께 학습합니다. 시험 프로파일에서 조건 토큰을 예측해 TRELLIS로 GLB를 생성한 뒤 A12가 밝기를 보정합니다. 이 실행에는 S3·P10 학습이나 두 단계의 가중치가 필요하지 않습니다.

[실행 가이드](G33-V4-A12-v10.md)에서 기존 `mind3d_roi.yaml` 사용법, 한 피험자만 학습하는 방법, 입력 형식, Bank 계산, 저장과 재개 방법을 확인할 수 있습니다.

## 별도 실험용 S3 실행 안내

아래는 기존 PRISM 학습과 추론을 위한 설명입니다. 독립 G33 → V4 → gen → A12를 실행할 때는 이 절차를 건너뜁니다.

### 새로 학습하고 바로 추론할 때

```bash
python prism.py --config mind3d_roi.yaml s3 --infer-after
```

S-3 학습이 끝나면 마지막 파라미터 업데이트를 반영한 모델로 훈련 fMRI만 다시 읽습니다. 모든 유효 피험자·객체 쌍을 한 번씩 인코딩하고, 기존 EMA 값을 섞지 않고 Bank를 새로 채웁니다. 계산이 끝나면 새 Bank와 학습 가중치를 한 체크포인트로 저장합니다. `--infer-after`는 방금 저장한 체크포인트를 다시 열어 YAML의 추론 설정으로 실행합니다. 설정한 추론 피험자가 학습 목록에 없으면 학습한 첫 피험자를 사용하고 콘솔에 표시합니다.

이미 동일한 경로에 추론 결과가 있으면 덮어쓰지 않습니다. 별도 경로를 쓰려면 `--infer-out ./inference_s3`를 추가하세요. 이 옵션은 이번 추론에만 적용됩니다. 이후 `gen`과 `score`까지 같은 결과를 사용하려면 YAML의 `paths.run`과 `paths.prediction`도 그 결과에 맞추세요.

### 학습과 추론을 따로 실행할 때

```bash
python prism.py --config mind3d_roi.yaml s3
python prism.py --config mind3d_roi.yaml infer
```

`s3`만 실행해도 Bank 재구성까지 완료합니다. `infer`는 저장한 Bank를 사용합니다. `--out_dir` 또는 `--resume-from`으로 별도 학습 폴더를 썼다면 `infer --ckpt <학습 폴더>/model_final.pt`로 지정하세요. `--infer-after`를 쓰면 경로를 자동으로 연결합니다. 추론은 기본 설정에서 조건 토큰, `components.npz`, 프롬프트와 외형 정보를 생성합니다. 3D 메시 생성은 별도 `gen` 단계입니다.

### 기존 S-3 학습을 마쳤을 때

```bash
python prism.py --config mind3d_roi.yaml s3 --rebuild-bank --infer-after
```

이 명령은 기존 `<paths.outputs>/s3/model_final.pt`에서 가중치와 피험자별 참조 정보를 읽습니다. 추가 역전파, OpenCLIP, DINO 타깃, 외형 타깃, 외부 ROI 마스크 없이 훈련 Bank만 갱신합니다. 원본 체크포인트, 동일한 ViT 가중치, 원래 피험자와 UID 순서, 훈련 fMRI가 필요합니다. 원본은 그대로 남고 새 파일은 `<paths.outputs>/s3/rebuilt/model_final.pt`에 저장됩니다. 재구성 결과로 나중에 추론할 때는 해당 파일을 `--ckpt`로 지정하세요. 기존 `rebuilt` 폴더에 결과가 있으면 `--out_dir`로 새 폴더를 선택합니다.

최종 Bank 재계산 중 중단된 경우 마지막 업데이트는 `model_latest.pt`에 있습니다. 예를 들어 출력 경로가 `/data/jionkim/fmri_outputs_roi`이면 다음처럼 복구할 수 있습니다.

```bash
python prism.py --config mind3d_roi.yaml s3 \
  --rebuild-bank /data/jionkim/fmri_outputs_roi/s3/model_latest.pt \
  --infer-after --infer-out ./inference_rebuilt
```

### 중단한 학습을 재개할 때

```bash
python prism.py --config mind3d_roi.yaml s3 --resume --infer-after
```

재개는 학습 당시 EMA Bank, 모델, 옵티마이저, 스케줄러와 완료 step을 복원합니다. 중단 전 난수 상태와 데이터 순서까지 복원하지는 않습니다. `--max_step`은 누적 목표이며 저장된 step과 같으면 학습을 반복하지 않고 최종 Bank를 재구성합니다. 특정 시점부터 이어가려면 `--resume-from <체크포인트 경로>`를 사용합니다. 기본 출력 위치는 `s3/from_<파일명>/`입니다.

## 어떤 파일을 사용해야 하나요?

| 기본 위치 | 용도 |
|---|---|
| `s3/model_step<N>.pt` | 저장 주기와 `--save_steps`에 따라 보관하는 재개용 체크포인트 |
| `s3/model_latest.pt` | 가장 최근의 재개용 상태. 마지막 업데이트 후 최종 Bank 계산 전에 저장 |
| `s3/model_final.pt` | 정상 학습 종료 후 재구성한 Bank와 최종 가중치. 기본 추론용 |
| `s3/rebuilt/model_final.pt` | 기존 체크포인트로 `--rebuild-bank`를 별도로 실행할 때만 생성 |
| `s3/progress.log` | 초기화, 학습, 체크포인트, 최종 Bank 진행률과 완료 경로 |
| `s3/train_log.csv` | 첫 step, 설정된 간격, 마지막 step의 손실과 지표 |

`[BANK]`는 학습 전 초기화이며 `[BANK-FINAL]`은 마지막 가중치로 다시 계산하는 과정입니다. 두 과정에는 역전파가 없습니다. `[READY]`에서 최종 파일 경로를 확인하세요. `bank_rebuilt`, `bank_rebuilt_step`, `bank_pairs`는 최종 체크포인트에 기록됩니다. 유효 행 수가 맞지 않거나 특징에 NaN 또는 Inf가 있으면 최종 파일을 발행하지 않습니다.

`--bank-log-every 5`는 Bank 계산 중 피험자별 첫 배치, 5의 배수인 배치, 마지막 배치에서 진행률을 출력합니다. `--print_every 5`는 본 학습 지표 출력 간격을 바꿉니다. 콘솔과 진행 로그에는 최근 최대 20개 학습 step의 평균 손실, 토큰 MSE와 코사인 오차, 범주 손실, 외형 손실, 범주 정확도 및 이번 업데이트에 사용한 학습률을 표시합니다. 평균 손실은 재개 후 새로 집계합니다. CSV에는 배치별 지표를 기록합니다.

## 코드 위치

| 파일 | 확인할 내용 |
|---|---|
| [prism.py](prism.py) | CLI, YAML, 추론 자동 연결 |
| [train/train_s3.py](train/train_s3.py) | `train()` 학습 반복문, `finalize()` 종료 시 재구성, `rebuild_existing()` 기존 체크포인트 처리 |
| [train/model_s3.py](train/model_s3.py) | `S3Model.forward()`의 특징 추출, 매칭, 디코딩, EMA 갱신 |
| [train/common.py](train/common.py) | 데이터셋, Bank 계산, 손실, 저장 및 재개 |
| [train/model.py](train/model.py) | ViT, 시간 모듈, 디코더, 비ROI 모델 및 체크포인트 복원 |
| [train/roi_layers.py](train/roi_layers.py), [train/roi_bank.py](train/roi_bank.py) | ROI별 공통 층과 Bank 연산 |
| [train/roi_masks.py](train/roi_masks.py), [train/roi_model.py](train/roi_model.py) | 마스크 생성과 ROI 모델 복원 |
| [train/train_a19.py](train/train_a19.py), [train/model_a19.py](train/model_a19.py) | 선택적 밝기 학습 |
| [test/](test/) | 전체 단위 테스트와 통합 테스트 |

P-10 학습 명령과 파일을 제거했습니다. 이전 YAML에서 기본값으로 지정된 `<paths.outputs>/p10/model_final.pt`는 실행 시 S-3 최종 파일로 연결되며 사용자 YAML 원본은 수정하지 않습니다. 다른 이름의 사용자 지정 경로와 명시적인 `--ckpt`는 유지합니다. `python prism.py --config mind3d_roi.yaml infer --dry-run`에서 실제로 적용되는 경로를 확인하세요.

직접 진입점은 `python -m train.train_s3 --config mind3d_roi.yaml`과 `python train/train_s3.py --config mind3d_roi.yaml`입니다. 전체 검사는 `python prism.py test` 또는 `python -m unittest discover -s test -v`로 실행합니다.

## 1. 무엇을 바꾸는가

기존 v4의 `Prism.forward()`는 ViT와 시간 인코더의 출력을 `s, v, p`로 분할합니다. `s`는 의미 특징을, `v`는 외형 점수를 만듭니다. `p`는 피험자별 Bank에 들어가며, 매칭 결과로 의미 특징에 FiLM을 적용합니다.

첨부 그림에서는 **Perceptual Encoder가 두 분기보다 앞에 있습니다.** ROI 모델 `S3Model`은 ROI별로 패치를 먼저 선택하고, 공유 ViT와 시간 인코더로 ROI별 응답을 만듭니다. 피험자별·ROI별 Bank와 매칭한 결과를 Semantic과 Appearance 두 분기가 함께 읽습니다. 두 분기의 특징이 모두 Transformer decoder로 전달됩니다. 기존 `Prism`도 그대로 선택할 수 있습니다.

| 그림의 구성 | 구현 파일 및 함수 | 코드가 하는 일 |
|---|---|---|
| 하단 (c) Atlas prior | `project_atlas.py`의 `read_labels`, `project` | 좌우 반구의 HCP-MMP 라벨을 기존 MinD-3D 시각 피질 영상에 정합합니다. |
| 하단 (c) Soft ROI mask | `train/roi_masks.py`의 `fit_mask`, `build_subject` | 학습 프레임에서 패치와 ROI의 시계열 상관계수를 계산하고 피험자별 가중치를 저장합니다. |
| 상단 (a) Patch Select와 ROI Pool | `train/roi_layers.py`의 `encode_frames` | 패치의 원래 위치를 유지해 ROI별로 ViT에 넣고 CLS를 제외한 출력에 가중 평균을 적용합니다. |
| 상단 (a) Neural Encoder | `train/model_s3.py`의 `encode_query` | 동결된 ViT 출력에 기존 TemporalStem을 잔차 방식으로 적용하고 시간 평균 후 Bank 차원으로 사상합니다. |
| 상단 (b) ROI-wise Bank Matching | `train/roi_bank.py`의 `roi_match`, `update_roi_bank` | 동일 객체 제외, 공통 참조 객체 선택, 피험자 간 유사도 차이 계산, S-3 학습 중 이동평균 갱신을 담당합니다. |
| Semantic / Appearance | `train/model_s3.py`의 `decode_profiles` | 의미 분기는 ROI attention pooling으로 범주와 의미 토큰을 예측합니다. 외형 분기는 ROI 순서를 보존해 외형 점수 두 개와 외형 토큰을 예측합니다. |
| Reconstruction | `train/roi_layers.py`의 `decode`와 `train/model.py`의 `BranchDecoderLayer` | 의미·외형 토큰 두 개에 교차 어텐션을 적용해 기존 형식의 생성 조건을 예측합니다. |
| 훈련 및 복원 | `train/train_s3.py`, `train/common.py`, `train/roi_model.py` | 모델 선택, 초기화, 단계 간 로딩, 학습 재개 및 추론 결과 저장을 처리합니다. |


## 2. 기존 서버 설정으로 실행

별도 폴더에 압축을 풀고 `prism.py`가 있는 폴더에서 실행합니다. 기존 `mind3d_pp.yaml`은 그대로 두세요. 다음 예의 경로와 피험자 목록은 실제 서버에 맞게 수정합니다. 상대 경로로 설정했던 입력은 원래 YAML에서 절대 경로로 바꾸거나 원래 작업 폴더 기준으로 실행합니다.

### 2.1 준비물

- 기존 v4의 fMRI-Shape 데이터, `annotations/core_train_list.txt`, `sub-XXXX/npy_data/<synset>/<uid>.npy`, ViT 체크포인트와 `shape_targets`를 재사용합니다. S-3 학습에는 `dino/<uid>.npy`, `app_target.npz`가 필요합니다. A-19를 실행하는 경우에만 `bri_target.npz`를 준비합니다. S-3 초기화에는 기존 OpenCLIP 프로토타입 생성 환경도 필요합니다.
- [BALSA의 HCP_MMP1.0_Glasser.32k_fs_LR.dlabel.nii](https://balsa.wustl.edu/DLabel/Brp5)를 로그인 후 내려받아 둡니다. 라벨 파일은 압축본에 포함되지 않습니다. 사용자가 제공한 MinD-3D 자료에서 S1200 좌우 평면 표면, cortex 마스크, `vc_roi.npz`, `cmask.npy`만 `geometry/`로 복사했습니다. 이진 시각 피질 마스크만으로는 여섯 영역을 구분할 수 없습니다.
- 기존에 실행되던 v4 환경에는 다음 추가 패키지만 설치하면 됩니다. 새 환경에는 맞는 PyTorch와 torchvision, `requirements.txt`도 필요합니다. 메시·이미지 평가 의존성은 `requirements-eval.txt`를 참고하세요.

```bash
python -m pip install -r requirements-roi.txt
```

### 2.2 피험자별 마스크와 별도 YAML 만들기

```bash
python prepare_roi.py \
  --config /home/jionkim/fmri_miccai/mind3d_pp.yaml \
  --dlabel /data/jionkim/atlas/HCP_MMP1.0_Glasser.32k_fs_LR.dlabel.nii \
  --subjects sub-0001 sub-0006 sub-0007 \
  --out-config mind3d_roi.yaml
```

`--subjects`를 생략하면 원래 YAML의 학습 피험자 목록을 사용합니다. `--outputs`로 새 출력 폴더를 지정할 수 있습니다. 기본값은 기존 출력 폴더명 뒤에 `_roi`를 붙인 경로입니다. 예를 들어 기존 출력이 `/data/jionkim/fmri_outputs`이면 새 출력은 `/data/jionkim/fmri_outputs_roi`입니다.

이 명령은 `roi_atlas/<subject>.npz`와 `roi_masks/<subject>.npz`를 만든 뒤 별도 YAML을 저장합니다. 원본 설정의 데이터·타깃·인코더 경로를 사용하고, 기존 단계의 학습 재개 및 초기 체크포인트 경로를 해제합니다. 테스트 분할을 학습 중 반복 조회하지 않도록 `val_every=0`을 적용합니다. 새 YAML이 이미 있으면 덮어쓰지 않습니다. 설정과 마스크가 준비되었다면 다음 단계로 바로 진행합니다.

**이미 정합한 atlas가 있다면** `--dlabel 파일경로` 자리에 `--atlas-dir 폴더경로`를 씁니다. 파일명은 `sub-0001.npz` 형식입니다. 각 파일의 `atlas` 키에는 `[6,256,256]` 픽셀 지도, `[6,16,16]` 패치 지도 또는 `[6,256]` 가중치를 넣습니다. 영역 순서는 V1, V2, V3, V4, LO1, LO2이며 값은 0~1입니다. 임의의 이미지 좌표 분할은 해부학적 ROI로 해석할 수 없습니다.

### 2.3 학습과 추론

```bash
python prism.py --config mind3d_roi.yaml s3 --dry-run
python prism.py --config mind3d_roi.yaml s3
python prism.py --config mind3d_roi.yaml infer
```

첫 명령의 출력에서 `roi_masks`, `out_dir`, `subs`, `enc_path` 또는 `enc_dir`를 확인하세요. `--dry-run`은 실제 스캔이나 가중치를 읽지 않습니다. 기존 v4 설정으로 다시 작업할 때는 `training.roi_masks`가 없거나 `null`인 v4 YAML을 사용합니다. 인코더 가중치는 재사용하지만, Bank와 분기·디코더의 입력이 바뀌므로 **비ROI v4 체크포인트로 ROI 학습을 재개할 수 없습니다.** 동일한 설정의 v5 또는 v6 S-3 ROI 체크포인트는 이어서 사용할 수 있습니다.

| 단계 | 동작 |
|---|---|
| S-3 | 훈련 객체로 Bank를 초기화합니다. ViT는 고정하고 시간 모듈, Bank 투영, 두 분기와 디코더를 학습합니다. 매칭 후 관측된 행만 이동평균으로 갱신합니다. 종료 시 최종 가중치로 훈련 Bank 전체를 다시 계산합니다. |
| A-19 선택 | `python prism.py --config mind3d_roi.yaml a19`로 S-3의 최종 Bank를 유지하고 외형 분기에 밝기 예측을 추가합니다. 추론하려면 `paths.checkpoint`를 새 출력 폴더의 `a19/model_final.pt`로 변경합니다. |
| infer | 기본 체크포인트는 `s3/model_final.pt`입니다. 마스크와 Bank는 체크포인트에서 복원합니다. 외부 ViT 파일은 계속 필요합니다. 등록된 피험자 본인의 마스크와 Bank를 사용합니다. |

`infer`의 결과는 기본적으로 새 출력 폴더의 `inference/<subject>_keep/`에 저장됩니다. 같은 폴더가 이미 있으면 다른 `paths.run` 또는 `--out`을 지정하세요. 새로운 피험자를 대상으로 한 무보정 전이, 이전 `perceptive=mean` 및 `film_off=true` 비교는 ROI 모델에서 지원하지 않습니다.

### 2.4 3D 생성과 평가

```bash
python prism.py --config mind3d_roi.yaml check-trellis
python prism.py --config mind3d_roi.yaml gen
python prism.py --config mind3d_roi.yaml render
python prism.py --config mind3d_roi.yaml score --check-files
python prism.py --config mind3d_roi.yaml score
```

기존 TRELLIS Python 환경과 모델, 렌더링 및 정답 경로 설정이 필요합니다. DINO와 외형 타깃이 이미 있다면 마스크 생성과 S-3에는 TRELLIS를 불러오지 않습니다. `a11-prep`과 `a11-train`은 별도의 텍스트 SLat 실험입니다. ROI 모델 전환을 위해 다시 실행할 필요가 없습니다.

## 3. 수식과 텐서가 연결되는 방식

배치 크기는 B, 프레임 수는 T, 피험자 수는 S, 패치 수는 P, ROI 수는 R, 학습 목록의 객체 수는 K, Bank 특징 차원은 D입니다. 아래는 v4 기본 입력에 맞춘 값입니다.

| 처리 지점 | 크기 |
|---|---|
| 선택한 fMRI 프레임 | `[B,6,256,256]` |
| 피험자별 마스크 | `[S,6,256]` |
| ROI별 ViT 입력 | `[B_s × T,1 + N_sr,1024]`. 첫 토큰은 CLS이며 선택된 패치 수는 영역에 따라 다릅니다. |
| ROI pooling과 정규화 | `[B,T,6,1024]` |
| 시간 통합 후 매칭할 특징 | `[B,6,D]`. 기본 `bank_c=32`입니다. |
| 원본 응답 Bank와 유효 객체 표 | `[S,K,6,D]`와 `[S,K]` |
| 매칭 가중치와 최종 프로파일 | 각각 `[B,6,K]` |
| 두 분기의 디코더 입력 | `[B,2,768]` |
| 생성 조건 / 외형 점수 | `[B,1374,1024]` / `[B,2]` |

### 피험자별 마스크

16×16 픽셀을 한 패치로 묶습니다. 고정된 256개 패치에서 학습 객체의 0 기반 프레임 2~7만 사용합니다. 각 피험자에 대해 패치 평균 BOLD를 \(X_{t,p}\), 패치 내 ROI의 면적 비율을 \(A_{r,p}\)라고 하면 다음을 계산합니다.

\[
b_{t,r}=\frac{\sum_p A_{r,p}X_{t,p}}{\sum_p A_{r,p}},\qquad
C_{r,p}=\operatorname{corr}_t(X_{t,p}, b_{t,r}).
\]

\[
M_{r,p}=\frac{A_{r,p}\exp(C_{r,p}/\tau)}
{a_{0,p}\exp(c_0/\tau)+\sum_j A_{j,p}\exp(C_{j,p}/\tau)}.
\]

기본값은 \(\tau=1\), \(c_0=0\), \(a_{0,p}=1\)입니다. `--tau`는 마스크용입니다. Bank에는 별도 온도가 없습니다. 배경 항 때문에 한 패치에서 여섯 ROI 가중치의 합은 1보다 작을 수 있습니다. \(A_{r,p}=0\)인 영역은 상관계수가 높아도 가중치가 0입니다. 두 영역이 겹치는 경계 패치에서는 두 가중치가 피험자마다 달라질 수 있습니다.

표준 프레임 인코더의 패치 투영 및 위치 임베딩을 적용한 다음 \(M_{r,p}>0\)인 패치만 선택합니다. 한 피험자의 각 ROI가 같은 ViT 가중치를 사용하며, 서로 다른 ROI의 패치가 self-attention에서 섞이지 않습니다. 인코딩 후 CLS를 제외하고 ROI 내부에서 \(M_{r,p}/\sum_p M_{r,p}\)로 가중 평균합니다. 전체 패치에 ViT를 먼저 적용하고 결과를 ROI별로 나누면 그림의 Patch Select 순서와 달라집니다.

### ROI별 Bank 매칭

피험자 \(s\)와 ROI \(r\)에 대해 공통 참조 객체의 응답을 행별로 평균 제거 및 L2 정규화한 행렬을 \(U_s^{(r)}\)라 둡니다. 현재 응답도 같은 방식으로 정규화합니다.

\[
w^{(r)}=\mathrm{MaskedSoftmax}\!\left(U_s^{(r)}\hat q^{(r)}\right),\qquad
S_s^{(r)}=U_s^{(r)}U_s^{(r)\top}.
\]

\[
p^{(r)\top}=w^{(r)\top}
\left(S_s^{(r)}-\frac{1}{S-1}\sum_{j\ne s}S_j^{(r)}\right).
\]

모든 피험자에 공통으로 존재하는 훈련 UID만 사용하고 현재 UID는 양쪽 축에서 제외합니다. 제외한 좌표는 원래 K개 열의 순서를 유지하면서 0으로 둡니다. 코드에서는 \((w^\top U)U^\top\) 순서로 곱하므로 \(K\times K\) 행렬을 매번 생성하지 않습니다. 한 명만 쓰면 \(w^\top S_s\)를 반환하고 피험자 간 비교는 수행하지 않습니다. 피험자 간 차이가 주된 연구 대상이면 둘 이상을 사용하세요.

### 두 분기와 손실

그림에서 구체적으로 정하지 않은 결합 방식은 두 개의 메모리 토큰을 쓰는 것으로 구현했습니다. `decode_profiles`는 ROI마다 프로파일을 RMS로 정규화하고 각 분기에 독립적인 선형 투영을 적용합니다. 의미 분기는 학습된 ROI 가중치로 집계합니다. 외형 분기는 ROI 순서가 유지된 표현으로 외형 점수와 토큰을 예측합니다. `torch.stack((sem_vec, app_vec), dim=1)`으로 만든 두 토큰이 디코더의 key와 value가 됩니다. 두 분기 모두 3D 생성 조건을 예측하는 손실에서 기울기를 받습니다.

v4의 DINO 조건 일치, 범주 프로토타입 분류, 외형 회귀 손실을 유지합니다. A-19에서 밝기 회귀를 추가합니다. 별도 피험자 분류기와 FiLM을 사용하지 않습니다. 그림에 없는 세부 설정인 `bank_c`, 마스크 온도, 두 토큰 결합는 검증을 위한 구현 선택입니다.

## 4. 검증 및 실험 시 주의점

```bash
python prism.py test
```

- 원본 MinD-3D 표면으로 복원한 피질 범위와 256×256 시각 영역 마스크가 제공된 자료와 픽셀 단위로 일치하는지 확인합니다. 이 검사는 HCP 라벨 하나하나의 해부학적 정합 정확도까지 입증하지 않습니다.
- 합성 입력에서 패치 순서, 마스크 수식, ROI별 attention 입력, 피험자별 배치 복원, 동일 UID 제외 및 이동평균 갱신을 확인합니다. 축소 ViT로 S-3 학습·재개, 최종 Bank 재구성, A-19, 추론과 범주 평가를 실행합니다. 이 통합 테스트에서 OpenCLIP 프로토타입은 합성 벡터를 사용합니다.
- `components.npz`의 `roi_names`, `roi_uids`, `roi_profile`, `roi_weights`와 `roi_attn`을 함께 확인하세요. `roi_attn`은 의미 분기에서 학습된 ROI 집계 가중치입니다. 각 영역의 인과적 기여를 평가하려면 해당 ROI를 제외한 재구성과 비교해야 합니다.
- 동일 UID의 가중치를 0으로 만들어도 0이 된 열 위치가 훈련 객체의 단서가 될 수 있습니다. 훈련·검증·테스트 UID를 분리하고 각 실험에서 해당 훈련 분할만으로 마스크와 Bank를 다시 맞추세요. 참조 객체가 많으면 `w_ent`와 `w_max`를 균등분포의 로그 개수와 역수에 각각 비교해 매칭이 얼마나 구별되는지 점검하세요.
- 실제 HCP-MMP 라벨과 피험자 데이터, 학습된 ViT, GPU에서의 전체 학습 및 TRELLIS 메시 품질은 별도 확인이 필요합니다.

## 참고 자료

- [MinD-3D 원 논문 3.2절과 그림 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06365.pdf#page=7)
- [MinD-3D 전처리 스크립트](https://github.com/JianxGao/MinD-3D/tree/main/data_process)
- [BALSA의 HCP-MMP 1.0 fs_LR 32k 라벨](https://balsa.wustl.edu/DLabel/Brp5)

