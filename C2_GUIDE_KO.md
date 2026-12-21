# ROI-Prism v13.3 C-2 빠른 실행

C-2는 고정된 ROI Bank에서 얻은 표현에 피험자별 FiLM과 ROI attention을 적용해 DINOv2 토큰을 직접 예측합니다. CLIP 캐시, semantic·appearance 헤드, 두 헤드의 출력을 주입하는 층, 3D 형상 타깃과 LoRA가 학습에서 모두 빠집니다. C에서 두 보조 손실의 가중치만 0으로 설정하면 해당 층은 남습니다.

| 설정 | V4 학습 목표 | 메시 생성 |
|---|---|---|
| `c2` | DINO global + residual | 기본 TRELLIS |
| `c` | DINO 두 항 + semantic + appearance | 기본 TRELLIS |
| `cd` | C의 네 항 + flow | TRELLIS + 학습한 LoRA |

기존 v13·v13.2에 패치를 적용할 경우 `prism.py`가 있는 폴더에 패치의 하위 폴더까지 함께 덮어쓰세요. 서버에서 따로 수정한 Python 파일은 먼저 백업하세요. 패치에는 `mind3d_pp.yaml`이 없습니다. 전체 배포본은 별도 폴더에서 기존 YAML의 절대 경로를 `--config`에 지정해 사용할 수 있습니다.

## 학습

기존 설정 파일에서 `method_cd.variant`를 `c2`로 바꾸거나 아래처럼 `--variant c2`를 사용하세요. 명령행 옵션이 우선합니다. 기존 C·C+D와 같은 Bank를 쓰려면 `method_cd.out`과 피험자, 검증 비율을 그대로 유지하세요. 기존에 별도 `--out`을 썼다면 학습과 생성에 같은 `--out`을, 평가에 같은 `--root`를 지정하세요.

```bash
cd /home/jionkim/fmri_miccai_roi/fMRI-Prism-ROI-v5
CFG="$PWD/mind3d_pp.yaml"
python -u prism.py --config "$CFG" --dry-run g33-v4-a12 \
  --variant c2 --to-stage v4 --steps 4000 --bs 12 --accum 2 --gpu 0
```

첫 줄에서 `[CONFIG v13.3]`과 실행 파일의 절대 경로를 확인하세요. 학습 순서는 `g33 → dino → v4`입니다. 아래 두 명령 중 하나만 실행하세요.

**같은 출력 폴더에서 G33이 끝난 경우**에는 Bank와 쿼리를 그대로 사용합니다.

```bash
python -u prism.py --config "$CFG" v4 \
  --variant c2 --steps 4000 --bs 12 --accum 2 --gpu 0 --resume
```

**새 출력 폴더에서 시작하는 경우**에는 G33부터 실행합니다.

```bash
python -u prism.py --config "$CFG" g33-v4-a12 \
  --variant c2 --to-stage v4 --steps 4000 --bs 12 --accum 2 --gpu 0 --resume
```

- v12 Bank가 남아 있으면 두 번째 명령에 `--reuse-v12 /data/jionkim/fmri_outputs/branch_clip/roi_prism_method_a`를 추가할 수 있습니다. 일치하는 Bank와 쿼리를 복사합니다. v11 Bank와 CLIP 파일은 필요하지 않습니다. 재사용할 Bank가 없으면 옵션을 생략하고 `g33.reuse_bank`를 `null`로 두세요.
- `g33.dino`를 기존 DINO 특징 폴더로 지정하세요. 누락된 학습 UID만 입력 프레임에서 추출합니다. 전체 캐시가 준비된 경우 V4 학습에는 입력 이미지가 필요 없습니다. A12와 이미지 평가는 별도로 프레임을 사용합니다.
- 3명 기준으로 피험자마다 반복을 포함해 32,000개를 학습합니다. 메모리가 부족하면 첫 실행부터 `--bs 3 --accum 8`로 지정해 같은 학습량을 유지하세요.
- 기본 가중치에서는 `loss = dino_global + dino_residual`입니다. 가중치를 변경하면 `dino_weight × (global_weight × dino_global + residual_weight × dino_residual)`로 계산합니다. 검증은 `hold > 0`이고 `val_every > 0`일 때 실행됩니다.
- `method_cd.out` 아래 `c2/train_log.csv`에서 손실과 `seen_sub-0001` 등 누적 표본 수를 확인하세요. 학습은 `c2/state_latest.pt`에서만 재개합니다. `--steps`는 누적 목표입니다. 첫 C-2 실행은 새 모델로 시작합니다. 기본 저장 간격은 500스텝이며 마지막 스텝도 저장합니다.

## 학습 후 생성 및 평가

생성은 `c2/decoder_4000.pt`에서 시작합니다. 테스트 fMRI 예측, 기본 TRELLIS를 이용한 메시 생성, A12 보정과 렌더링 순으로 진행합니다. 마지막 명령은 저장된 결과의 8개 지표를 독립적으로 계산합니다.

```bash
python -u prism.py --config "$CFG" g33-v4-a12 \
  --variant c2 --from-stage gen --steps 4000 --gpu 0 --resume
python -u evaluate_v4.py --config "$CFG" \
  --mode c2 --steps 4000 --stage both --device cuda --gpu 0
```

피험자별 결과는 `<subject>/c2_step_4000/` 아래에 저장됩니다. `pred/analysis.npz`에는 `uids`, `roi_names`, `global_attn`, `patch_attn`이 들어 있습니다. ROI 제거 실험은 생성과 평가에 같은 `--drop-roi V2` 옵션을 추가합니다. 전체 평가의 2-way·10-way 점수는 기존 ResNet-50 방식으로 계산합니다.
