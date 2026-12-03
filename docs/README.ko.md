# LiRAC — KSC 논문 재현 코드

LiRAC은 **LLM-Guided Listwise Ranking with Adaptive Cutoffs**의 약자입니다. 각 문서의 가까운 후보 20개를 LLM이 순위화하고 동일 범주 경계를 정합니다. 이 판단을 시그모이드 엣지 가중치로 변환하여 스펙트럴 군집화의 입력 그래프를 만듭니다.

[논문 PDF](paper.pdf) · [전체 실행 안내(영문)](../README.md) · [정확한 실험 설정](protocol.md)

![방법론](overview.svg)

## 설치

Python 3.10을 권장합니다. 저장소 루트에서 다음 명령을 실행합니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Slurm 서버에서는 설치와 실행을 계산 노드에서 수행하세요. 일반 PC에서는 Slurm이 필요 없습니다.

## 경로 1: 저장된 LLM 판단으로 논문 결과 재평가

```bash
lirac reproduce --dataset all --suite main --verify --output outputs/main
```

이 명령은 결과표를 불러오는 것이 아닙니다.

```
당시 LLM의 순위·cutoff
    → 시그모이드 그래프 재구성
    → spectral clustering 새로 실행
    → 새 군집 배정을 정답 레이블과 비교하여 ACC·NMI 계산
```

LLM 호출, API 키, GPU, 문서 원문이 필요 없습니다. 정답 레이블은 마지막 평가에만 사용합니다. 기본 비교 대상인 Spectral은 저장된 union cosine 그래프에서 군집화를 다시 수행합니다.

`dataset_results.csv`, `macro_results.csv`, `table.html`과 실제 그래프·군집 배정이 출력됩니다. 논문 기준 평균은 LiRAC **ACC 66.51 / NMI 73.56**, Spectral **59.90 / 67.12**입니다. `--verify`는 재계산 결과가 저장된 참조 성능과 다르면 오류를 반환합니다.

```bash
# 구성 요소 분석
lirac reproduce --suite ablation --verify --output outputs/ablation
# GPT / Gemini / Qwen 모델 비교의 저장 응답 재평가
lirac reproduce --suite models --verify --output outputs/models
# 랜덤 앵커 0/10/30/50/100% 실험
lirac reproduce --suite budget --verify --output outputs/budget
```

## 경로 2: 새로운 문서에서 처음부터 실행

API 비용이 발생합니다. 각 행에 `id`, `text`가 있는 JSONL 파일과 군집 수 K를 준비합니다. 예제 파일은 가상 문서 24개입니다.

```bash
python -m pip install -e '.[api]'
# OPENAI_API_KEY를 환경변수로 설정합니다.

lirac embed --documents examples/documents.jsonl --output outputs/example/embeddings.npz
lirac prepare --documents examples/documents.jsonl \
  --embeddings outputs/example/embeddings.npz \
  --criterion "Group by the specific customer-support intent." \
  --output outputs/example/candidates.npz
lirac rank --documents examples/documents.jsonl \
  --candidates outputs/example/candidates.npz --output outputs/example/llm
lirac cluster --rankings outputs/example/llm/ranking_cutoff.npz \
  --clusters 6 --output outputs/example/clustering
```

`rank`에 `--dry-run`을 추가하면 실제 API 호출 없이 요청 예시를 확인할 수 있습니다. 이미 임베딩이 있으면 `embed`를 건너뛰고 `prepare`에 동일 문서 순서의 `.npy`를 제공하면 됩니다.

기본값은 **KSC 당시 GPT-5-mini medium, F1 지시·합성 예시 포함 프롬프트**입니다. 이후 연구의 신규 C 프롬프트나 임베딩 refinement는 포함하지 않습니다. 새 API 응답은 확률적이므로 저장 응답과 동일한 숫자를 보장하지 않습니다. 논문 수치의 재평가는 경로 1을 사용하세요.
