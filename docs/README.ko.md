# LiRAC

**LLM-Guided Listwise Ranking with Adaptive Cutoffs**<br>
LLM의 목록 단위 순위와 적응형 경계로 의미 그래프를 구성하는 스펙트럴 문서 군집화 방법입니다.

[논문 PDF](paper.pdf) · [English](../README.md) · [상세 실행 가이드](usage.md) · [실험 설정](protocol.md)

## 연구 소개

임베딩상 가까운 문서라도 의도나 감정 등 군집화 기준에 따라 다른 범주에 속할 수 있습니다. LiRAC은 이러한 의미적 관계를 **스펙트럴 군집화의 입력 그래프**에 반영합니다.

1. 각 문서에서 임베딩 거리 기준으로 가까운 후보 **20개**를 검색합니다.
2. **한 번의 LLM 응답**으로 후보의 순위와 동일 범주 경계(cutoff)를 얻습니다.
3. 순위·경계를 **시그모이드 엣지 가중치**로 변환하고 그래프를 대칭화합니다.
4. **스펙트럴 군집화(`cluster_qr`)**로 최종 군집을 얻습니다.

![LiRAC 방법론](overview.svg)

임베딩은 고정하며 정답 레이블은 평가에만 사용합니다. 군집 수 K는 입력으로 제공합니다.

이 저장소는 KSC 논문 **「거대언어모델 기반 문서 의미 그래프를 활용한 스펙트럴 군집화」**의 코드와 저장된 LLM 판단을 제공합니다. 기본 설정은 `text-embedding-3-small`과 **GPT-5-mini medium, 기존 F1 지시·합성 예시 프롬프트**입니다.

## 주요 결과

BANK77, CLINC, GoEmo, Massive-D, Massive-I의 단순 평균입니다. 단위는 %입니다.

| 방법론 | 평균 ACC | 평균 NMI |
|:---|---:|---:|
| Spectral — union KNN20 cosine | 59.90 | 67.12 |
| **LiRAC — GPT-5-mini** | **66.51** | **73.56** |
| w/o cutoff | 65.17 | 71.83 |
| w/o cutoff & listwise ranking | 58.65 | 66.64 |

기본 스펙트럴 군집화 대비 평균 ACC **6.61%p**, NMI **6.44%p** 향상입니다. [데이터별 결과와 재현 검증](validation.md)을 함께 제공합니다.

## 빠른 실행: 저장된 판단으로 논문 결과 재평가

**API 키, GPU, 문서 원문 다운로드가 필요하지 않습니다.** Python 3.10을 권장합니다.

```bash
git clone https://github.com/MinSeok-e/LiRAC.git
cd LiRAC

python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# BANK77부터 확인
lirac reproduce --dataset bank77 --suite main --verify --output outputs/bank77

# 전체 5개 데이터셋 재평가
lirac reproduce --dataset all --suite main --verify --output outputs/main
```

Windows에서는 `.venv\Scripts\activate`로 가상환경을 활성화합니다. Slurm 서버에서는 설치와 실행을 계산 노드에서 수행하세요. [배치 스크립트 예시](../examples/reproduce.sbatch)도 제공합니다.

실행 과정은 **저장된 순위·cutoff → 그래프 재구성 → 스펙트럴 군집화 재실행 → ACC·NMI 평가**입니다. 기존 결과표만 출력하는 것이 아닙니다. 비교 기준인 Spectral은 저장된 union cosine 그래프에서 다시 군집화합니다.

`dataset_results.csv`, `macro_results.csv`, `table.html`과 실제 그래프·군집 배정이 저장됩니다. `--verify`는 재계산한 ACC·NMI가 참조 성능과 일치하는지 검사합니다.

### 추가 실험

| `--suite` | 재평가 대상 |
|:---|:---|
| `main` | LiRAC과 기본 Spectral |
| `ablation` | 목록 단위 순위와 cutoff의 구성 요소 분석 |
| `models` | GPT-5-mini, Gemini, Qwen 9B, Qwen 35B의 저장 응답 |
| `budget` | 랜덤 앵커 0·10·30·50·100% |
| `all` | 위 실험 전체 |

```bash
lirac reproduce --suite ablation --verify --output outputs/ablation
```

모든 재평가는 추가 LLM 호출 없이 진행합니다. 그래프당 spectral seed 10개를 사용하며, 부분 앵커 실험은 sampling seed 5개를 추가로 사용합니다.

## 새로운 문서에 적용

**문서 JSONL → `embed` → `prepare` → `rank` → `cluster`** 순서로 실행합니다.

최소 21개 문서의 `id`·`text`, 자연어 군집화 기준, 군집 수 K를 준비합니다. [가상 문서 24개 예제](../examples/documents.jsonl)와 [단계별 실행 명령](usage.md#run-on-your-own-documents)을 제공합니다.

`embed`와 `rank`는 API 비용이 발생합니다. 기존 임베딩을 재사용할 수 있고, 유효한 순위·cutoff 응답은 저장하여 다시 호출하지 않습니다. API 키는 `OPENAI_API_KEY` 환경변수로 제공하며 코드에 기록하지 않습니다.

## 재현 범위와 참고 문서

이 저장소는 **KSC 당시 실험 설정**을 보존합니다. 이후의 신규 C 프롬프트, 임베딩 refinement, 전역 재배정 실험은 포함하지 않습니다. 새 API 응답이 논문 당시의 응답과 같지는 않을 수 있으므로, 논문 수치 재평가에는 `reproduce`를 사용하세요.

실행 가능한 비교 대상은 LiRAC과 기본 Spectral입니다. 논문에 수록된 다른 연구 방법의 독립 실행 코드는 이 패키지에 포함하지 않습니다.

- [상세 사용법](usage.md): API 실행, 출력 파일, 재시도·캐시
- [코드 구조 안내](code_guide.md): 파일별 역할, 읽는 순서, 자료 구조, 최적화 내용
- [실험 설정](protocol.md): 데이터 구성, 그래프, 평가 지표, 반복 seed
- [저장 파일 명세](artifacts.md): 순위·cutoff·평가 레이블과 그래프
- [검증 결과](validation.md): 재현 성능과 자동 테스트

문서 원문과 원본 임베딩 배열은 배포하지 않으며, 재현에 필요한 숫자형 자료와 익명 평가 레이블을 제공합니다. 저장소의 라이선스는 아직 지정되지 않았습니다.
