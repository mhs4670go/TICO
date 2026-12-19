# TICO PR #1188 · 3단계 독립 수치 검증과 재평가

## 판정

검토 기준은 [리뷰 브랜치의 `b1dd2563`](https://github.com/mhs4670go/TICO/commit/b1dd2563571055bd76ca7d42f6c71b0d4acb5bb2)이다. [직전 공개 경로 `18fb75d3`](https://github.com/mhs4670go/TICO/commit/18fb75d3f3d4920471c080d11cc7bcce4b65d23d)도 같은 입력과 독립 기준으로 재실행했다. 두 과거 버전은 각각 해당 커밋의 제품 패키지를 분리해 불러왔다. 수정 후 결과는 이 보고서와 함께 커밋한 코드를 기준으로 한다.

**검증한 정적 per-tensor affine 경로에서는 Basic Plan을 후속 최적화의 비교 기준으로 사용할 수 있다.** 최종 Basic Plan과 공개 export에서 25개 모델을 O1 off/on으로 각각 50회 저장하고 다시 열었다. 두 경로 모두 유효 그래프 거부, 외부 ABI 변경, 잘못된 코드, 설명되지 않은 복원값 차이가 0건이었다. 각 모델의 정답은 원본 연산과 미리 고정한 ABI에서 산출했다. 이후 최적화를 검증할 때도 독립 기준을 함께 쓸 필요가 있다.

4단계는 설계 검토에 들어갈 수 있다. 이번 구현은 3단계에서 멈췄다. 공개 변환기는 기존 공유 정책을 계속 사용한다. 공개 설정 추가, 선택적 공유 최적화, 기존 PR 변경은 수행하지 않았다.

[사례별 결과 CSV](TICO_PR_1188_Stage_3_Cases.csv)에서 각 모델의 출력별 오류 수, 전체 NATIVE 실행 여부와 수정 후 Circle 연산 목록을 확인할 수 있다. `local Basic`과 `local public` 열은 각각 수정 후 Basic Plan과 공개 export의 결과다.

## 검출 순서와 집계

첫 테스트 실행에서는 제품 코드를 수정하기 전에 21개 모델의 계획과 파일을 점검했다. 독립 계획 재생에서 O1 두 설정에 걸쳐 24건의 수치 실패가 발생했다. Basic Plan의 유효 그래프 거부 4건과 공개 D의 충돌 4건도 검출했다. 별도의 저장 파일 실행에서도 같은 잘못된 코드와 거부를 확인했다. 이후 FP32 양의 하한, Split, 출력 scale 변경, 더 넓은 C 구간을 추가했다.

다음 표는 최종 25개 모델을 모든 버전에 동일하게 적용한 결과다. 한 행은 모델 25개 × O1 설정 2개다. 잘못된 코드 하나 이상을 낸 파일을 수치 실패 1건으로 센다. 거부된 모델은 ABI나 수치 성공에 포함하지 않는다.

| 제품과 정책 | 시도 | 성공 | 유효 모델 거부 | ABI 실패 | 수치 실패 | 틀린 출력 원소 |
|---|---:|---:|---:|---:|---:|---:|
| `18fb75d3` 공개 | 50 | 26 | 0 | 0 | 24 | 2,790 |
| `b1dd2563` Basic | 50 | 16 | 4 | 0 | 30 | 2,830 |
| `b1dd2563` 공개 | 50 | 22 | 4 | 0 | 24 | 2,790 |
| 수정 후 Basic | 50 | 50 | 0 | 0 | 0 | 0 |
| 수정 후 공개 | 50 | 50 | 0 | 0 | 0 | 0 |

25개 중 A 4개, B 12개, C 7개, D 2개다. O1 설정 및 정책을 한 번씩만 세면 입력 원소는 200,752개다. 이 중 FP32 40개, UINT8 4,096개, INT16 196,616개다. UINT8 모델 16개는 각각 0~255를 전수검사했다. B 반복 입력 모델 3개는 각각 INT16 전체 65,536개를 확인했다. D 두 모델은 합계 8개다. 정책 하나당 O1 두 설정을 합치면 입력 401,504개와 출력 807,024개를 비교했다. 모델과 설정별 중복을 포함하는 원소 수다.

비교표의 전체 시도는 250회다. 최종 두 정책의 100회와 별도 대조 실험, 과거 버전의 재현 시도, 디렉터리 테스트의 중복 실행을 구분했다. 최종 50회씩의 저장 파일에서 Basic의 QUANTIZE 73개와 공개 경로의 QUANTIZE 82개를 각각 추출해 NATIVE 코드를 검사했다. 공개 경로의 일부 중간 UINT8 변환에는 선언된 입력 grid의 전체 코드 벡터를 해당 shape에 맞춰 공급했다. 새 테스트 모듈 1회 실행에서는 위 100회 외에 명시적 경계와 포화·narrow 모델 8회, 잘못된 계획을 복사본에 넣어 보는 1회, 의도한 거부 대조군 3회를 시도한다. 모델 한 번의 변환으로 전체 입력 벡터를 실행했다.

## 모델별 결과

아래 표에서 괄호 안 숫자는 O1 설정 하나에서 잘못된 출력 원소 수다. O1 off/on의 결과 및 성공 여부는 모든 행에서 일치했다. B의 두 번째 출력은 파일을 생성한 모든 경우에 일치했다. N은 전체 NATIVE 정수 출력 비교, F는 전체 FAKE_QUANTIZE 복원값 비교, Q는 추출한 QUANTIZE의 NATIVE 코드 비교, P는 저장된 상수 코드 및 qparam 검사다. 모든 저장 파일에 대해 구조 검증도 따로 실행했다.

| 모델 | 독립 기준 | 수정 전 Basic | 수정 전 공개 | 수정 후 Basic | 수정 후 공개 | 최초 차이와 최종 검증 |
|---|---|---|---|---|---|---|
| A FP32 → Reshape → Clamp | `[-2,-2,2,2]` | `[-3,-2,2,3]` (2) | 일치 | 일치 | 일치 | 계획이 FP32 Clamp 뒤에서 반올림. N·F·Q·P |
| A 경계와 양옆, Permute 유무 | ±.625 경계는 ±2, 내부 .125 tie는 ±1 | 각각 4 | 일치 | 일치 | 일치 | 같은 경계 효과 누락. N·F·Q·P |
| A 하한 .625, 상한 .75 | 하한에서 2, 바로 위에서 3 | 11 | 1 | 일치 | 일치 | 입력 변환 뒤의 단순 MAXIMUM도 경계 구별에 실패. N·F·Q·P |
| B 마지막 Clamp 없음 | 첫 피연산자 ±2, fine ±5 | 일치 | 일치 | 일치 | 일치 | 직접 관찰 대조군. F·Q·P |
| B 마지막 ±2 또는 ±.75 | .625에서 ±2, .75에서 ±3 | 각각 253 | 각각 253 | 일치 | 일치 | Concat 후 내부 값이 된 .625의 출처 소실. F·Q·P |
| B 첫 출력 단독 | ±2와 ±3 | 유효 경로 거부 | 일치 | 일치 | 일치 | 불필요한 중간 raw 저장을 요구. F·Q·P |
| B 역순 선언, Reshape·Permute | 같은 출력 ABI에 같은 값 | 각각 253 | 각각 253 | 일치 | 일치 | 원본 피연산자 경계 소실. F·Q·P |
| B Split, 입력 .25 | 잘린 .625는 ±2 | 126 / 251 | 126 / 251 | 일치 | 일치 | 경계를 지나는 레이아웃과 입력 grid 변경. F·Q·P |
| B 출력 .5 | .625는 ±1, .75는 ±2 | 일치 | 일치 | 일치 | 일치 | 출력 scale 대조군. F·Q·P |
| B 반복, 하한 없음 또는 -70 | INT16 코드 범위 [-5,4] | 일치 | 일치 | 일치 | 일치 | 도달 범위 대조군. F·P |
| B 반복, 하한 -70.0625 | 위와 동일 | 유효 경로 거부 | 일치 | 일치 | 일치 | raw Clamp 뒤의 실제 범위를 잃음. F·P |
| C [.025,.03] | 입력 132·133 → [2,2] | [2,3] (1) | [2,3] (1) | 일치 | 일치 | 경계 직전 FLOAT32 값의 오분류. F·Q·P |
| C 음수 대칭, 반대쪽 경계와 넓은 구간 | 123 또는 133의 내·외부 판정 | 각 1 | 각 1 | 일치 | 일치 | 내부 tie를 잘못 누르는 역방향도 검출. F·Q·P |
| C 입력 scale의 두 이웃 | FLOAT32 복원 후 재판정 | 일치 | 일치 | 일치 | 일치 | 바로 이웃한 scale 대조군. F·Q·P |
| D 버퍼 FQ와 Q/DQ, Reshape 유무 | 두 출력 모두 `[-5,-4,4,5]` | 일치 | 두 모델 모두 거부 | 일치 | 일치 | 공개 경로에서 저장 후보 중복. F·P |

D 거부는 `18fb75d3`에서는 발생하지 않은 공개 경로 신규 회귀였다. 공개 B와 C, A 양의 하한의 한 원소 차이는 그 이전 버전에서도 재현했다. 수정 과정에서 Basic Plan만 먼저 고친 뒤 다시 측정했을 때 공개 경로에 B 수치 실패가 12회 남았다. 공개 경로에도 같은 피연산자별 합성 근거를 적용한 뒤 0회가 됐다.

## 원인과 수정

- **A** — `source is None`일 때 계획에서 원본 관찰자의 효과가 빠지고 검증도 이 Clamp를 건너뛰었다. FP32 입력은 그대로 유지하고 해당 Q/DQ 경로에서 변환과 경계 코드를 계획한다. 비교가 필요한 경우 원래 FP32 값으로 판정한다. 원본 입력 `[-1,-.5,.5,1]`의 두 끝은 생성 QUANTIZE만 실행하면 ±4다. 원본 FQ의 경계 코드 ±2를 선택한 최종 출력은 O1 off/on 모두 정확히 `[[-2,-2],[2,2]]`다.
- **B** — raw로 정확하게 보존한 .625도 이후 .25로 바꾸면 Circle의 2.5 tie가 3이 된다. .625를 만든 원본 Clamp의 FQ는 2를 요구한다. 같은 affine 입력 grid에서 온 Clamp들을 복사하는 Concat과 연결된 layout에 대해 각 피연산자의 한계와 마지막 Clamp를 먼저 합성한다. ±.75인 경우 첫 입력은 ±.625, 두 번째는 ±.75를 사용한다. fine 형제는 원래의 ±.625와 ±1을 사용한다. 공개 resolver는 합성한 경로에 기존 공유 판정을 적용한다. Basic Plan은 관찰자별로 필요한 경로만 실행한다. raw Clamp의 무손실 증명이 성립한 경우 그 좁은 범위를 유지한다. 반복 Concat에 도달 가능한 하한 -.5625를 주면 raw I16(.125)에서 표현할 수 없어 여전히 거부한다. 기존 손실 Concat 거부 테스트도 유지했다.
- **C** — 132와 133은 각각 0.01999999955와 0.02499999851로 복원된다. 둘 다 하한 0.02500000037보다 작다. 원래 FQ는 2를 요구하지만 변환을 먼저 하면 133이 3이 된다. 반대로 .025가 상한인 경우 133은 내부에 있어 3을 유지해야 한다. 양 끝만 검사하는 대신 각 경계를 사이에 둔 입력 코드를 FLOAT32로 비교한다. 정수 입력은 코드 범위를 이분 탐색하며 컴파일 시 텐서 전수검사를 하지 않는다. 반올림 전후에 판정이 달라지는 경우에만 원래 입력의 비교 결과로 SELECT_V2가 경계 코드와 변환 결과를 선택한다. 해당 사례에 저장된 UINT8 비교 상수는 133·134, INT16 선택 상수는 2·3이다. 이 값들은 계산 결과다.
- **D** — 텐서 FQ의 출처를 보존하면서 같은 grid의 두 요청을 입력 저장 후보 하나로 인정한다. 실제 반올림 동작은 계속 별개로 검사한다. .125와 .25를 동시에 요구하는 미확정 입력은 두 정책 모두 거부한다.

주요 차이는 계획과 수치 동등성 판정에서 발생했다. 잘못된 계획이 내보낸 코드와 파일의 오차가 일치했다. 필수 사례에서 FX 적용, 상수 저장, 직렬화, 런타임만의 별도 수치 오류는 발견하지 못했다.

## 독립 검증과 재현

- [새 수치 테스트](../../test/quantization/passes/test_basic_transport_numerics.py)는 먼저 외부 입력 코드, dtype, shape, 출력 순서와 scale을 정한다. UINT8은 zp 128과 [0,255], INT16은 zp 0과 [-32768,32767]을 사용한다. narrow 하한은 -32767이다. 양자화는 per-tensor이고 저장된 quantized_dimension은 0이다. FP32 입력은 qparam이 없다. A는 [1,4] 또는 [1,12]를 [2,2], [2,6] 또는 [6,2]로 바꾼다. B는 [1,256]에서 [1,512], [256,2] 또는 [1,384]를 만든다. 반복 B는 [1,65536]에서 [2,65536]을 만든다. C는 [1,256], D는 [1,4]에서 [1,4] 또는 [2,2] 두 개다.
- 원본 scalar·tensor FQ, Q/DQ 및 standalone Q는 PyTorch 연산을 직접 실행한다. 경계 자체와 잘린 값은 원본 quantizer의 코드를 쓴다. 생성된 변환의 내부 값은 NumPy에서 FLOAT32로 나누고 FLOAT64로 올린 뒤 절댓값에 0.5를 더해 정수로 내린다. 부호를 복원하고 포화시킨다. 코드와 복원값에 일괄 오차 허용을 두지 않았다.
- [변환 테스트 도우미](../../test/quantization/passes/basic_transport.py)가 첫 제품 계획을 FX 변경 전에 전달한다. 테스트의 작은 재생 함수는 선택된 변환 순서, layout, 결합, bound와 선택 조건을 계산한다. 제품의 후보 선택이나 수치 helper를 사용하지 않는다. 별도 복사본의 경계 코드 -2를 -3으로 바꾸면 독립 비교가 첫 입력에서 실패한다. 기존 구조 검증, 실패 시 무변경, RESTART와 마지막 refresh, 공유 함수 호출 차단도 유지한다.
- 명시적 I16(.125) Q/DQ를 거치면 .625는 이미 정해진 코드 5다. 다음 .25 변환에서 내부 tie로 3이 되고, 같은 원본 Clamp의 직행 FQ는 2다. 별도 INT16 전수검사에서 .125 → .0625 포화 → .25 변환과 직접 변환의 차이를 확인했다. standalone narrow Q의 -32768 → -32767도 저장 상수 및 복원값으로 대조했다.
- `convert → save → CircleDocument.load → verify`로 구조를 확인한 뒤 CPU CircleReferenceRuntime을 실행했다. FP32 비교가 들어간 A는 전체 NATIVE를 실행했다. 정수 MINIMUM/MAXIMUM과 정수 양자화 비교는 NATIVE가 지원하지 않아 전체 F와 실현 가능한 Q·P를 분리했다. FP32·BOOL 노드 등에 대한 QuantCheck 경고가 있었으며, 양자화된 데이터의 ABI는 별도로 검사했다. 실제 NPU와 외부 백엔드는 실행하지 않았다. 비교 연산 및 SELECT_V2의 타깃 지원과 비용은 별도 확인이 필요하다.

## 실행 명령과 시간

Linux x86_64, Python 3.12.14, PyTorch 2.13.0+cpu, NumPy 2.5.4에서 실행했다. 아래 명령은 저장소 루트 기준이다. 실행 시간은 다른 검사와 병행한 환경에서 측정한 경과 시간이다. 테스트 그룹끼리 중복되는 항목이 있어 합산하지 않았다.

### 빠른 확인

경계 계산만 재검사하려면 부록의 명령을 실행한다. 5.52초에 192개 조합과 6,316,032개 입력 원소를 대조했다. 58개 조합에서 입력 비교와 선택이 필요했고, 134개에서는 일반적인 정수 Clamp로 충분했다. 코드 불일치는 0개였다. 이 검사는 경계 판정과 인코딩을 대상으로 하며 export 횟수에 포함하지 않는다.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m unittest -v test.quantization.passes.test_basic_transport_numerics
python -m unittest -v \
  test.unit_test.passes.test_cast_clamp_mixed_type_args \
  test.unit_test.passes.test_decompose_fake_quantize \
  test.unit_test.passes.test_decompose_fake_quantize_quant_type \
  test.unit_test.passes.test_decompose_fake_quantize_tensor_qparam
```

### 확장 확인

```bash
python -m unittest discover -s test/quantization/passes -v
lintrunner \
  test/quantization/passes/basic_transport.py \
  test/quantization/passes/test_basic_transport_numerics.py \
  tico/quantization/passes/basic_transport_plan.py \
  tico/quantization/passes/legalize_quantized_clamp.py \
  tico/quantization/passes/resolve_transport_domains.py
./ccex format --no-apply-patches
git diff --check
```

아래 명령은 [이전 보고서](TICO_PR_1188_Basic_Plan_Stages_1_3_KO.md)의 Basic Plan 추가 21개 사례를 그대로 실행한다. MX 직접 affine과 지원하지 않는 분기, narrow INT16, 순차 requantization, Split과 Concat, 상수의 float 사용자, embedding을 포함한다.

```bash
sed -n "/^python - <<'PY'/,/^PY$/p" \
  docs/archive/TICO_PR_1188_Basic_Plan_Stages_1_3_KO.md | bash
```

| 검사 | 최종 결과 | 경과 시간 |
|---|---|---:|
| 신규 수치 검증 | 6개 통과 | 151.20초 |
| Clamp와 FQ 분해 단위 테스트 | 35개 통과 | 27.54초 |
| 기존 사례를 Basic Plan으로 추가 실행 | 21개 통과 | 78.69초 |
| quantization/passes 전체 | 389개 통과, 실패·건너뜀 0개 | 889.32초 |
| 변경 Python 파일 5개의 UFMT, Pylint, mypy | 통과 | 35.11초 |
| 저장소 전체 lint | 통과 | 606.85초 |
| 패치 공백과 적용 검사 | 통과 | 별도 측정하지 않음 |

공개 B 수정 전에 시작한 디렉터리 검사는 중단하고 최종 코드로 다시 실행했다. 최종 디렉터리 실행의 unittest 내부 시간은 878.505초였다. 별도 MX 대조 실험에서 MXINT8의 두 Clamp 합성은 직접 affine marker가 필요하다는 진단으로 거부됐다. 이 단계에서 저장소 전체의 일반 테스트 스위트와 모델별 opt-in 테스트는 실행하지 않았다. 이전 보고서의 전체 스위트 결과는 이번 변경의 검증 수치에 포함하지 않았다.

### 코드 위치

| 변경 파일 | 역할 |
|---|---|
| [basic_transport_plan.py](../../tico/quantization/passes/basic_transport_plan.py) | 관찰자별 합성 경계, 도달 범위, FP32 경로와 선택 조건 검증 |
| [legalize_quantized_clamp.py](../../tico/quantization/passes/legalize_quantized_clamp.py) | 경계 양옆 검사, 비교 상수와 선택 코드의 직렬화 전 FX 생성 |
| [resolve_transport_domains.py](../../tico/quantization/passes/resolve_transport_domains.py) | 계획 적용, 공개 경로의 Concat 경계 처리와 동일 grid 입력 판정 |
| [basic_transport.py](../../test/quantization/passes/basic_transport.py) | 초기 계획을 변경 없이 관찰하는 테스트용 콜백 |
| [test_basic_transport_numerics.py](../../test/quantization/passes/test_basic_transport_numerics.py) | 결정적 사례 생성, 독립 재생, 저장 파일 검증, 실패 대조군 |
| [설계 문서](../design.md)와 [양자화 안내](../../tico/quantization/README.md) | 수치 계약과 백엔드 확인 사항 |

## 부록 · 경계 계산만 독립 확인하는 명령

입력의 2개 dtype, 8개 scale 쌍, 6개 상대 구간, 2가지 원본 반올림을 조합한다. 기대값은 먼저 원본 PyTorch 연산과 NumPy로 계산한다. 그 뒤 제품의 경계 선택과 상수 인코딩을 실행해 실제값을 비교한다. 이 작은 벡터 검사는 저장소 루트에서 바로 실행할 수 있다.

```bash
python - <<'PY'
import numpy as np
import torch
import torch.ao.quantization.fx._decomposed

from test.quantization.passes.test_basic_transport_numerics import _codes, _fq, _generated
from tico.quantization.passes.legalize_quantized_clamp import (
    _quantize_real_bound,
    clamp_guards,
)
from tico.serialize.quant_param import QuantParam

def compare(codes, x, src, dst, bounds, fake):
    step = dst.scale[0]
    v = torch.tensor(bounds, dtype=torch.float32)
    if fake:
        endpoints = _codes(_fq(v, step), step)
    else:
        endpoints = torch.ops.quantized_decomposed.quantize_per_tensor.default(
            v, step, 0, -32768, 32767, torch.int16
        ).numpy()
    lo, hi = v.numpy()
    interior = _generated(x, step)
    expected = np.where(
        x <= lo, endpoints[0], np.where(x >= hi, endpoints[1], interior)
    )

    guards = clamp_guards(src, dst, bounds, fake)
    if guards:
        actual = interior.copy()
        for lower, cutoff, code in guards:
            match = codes <= cutoff if lower else codes >= cutoff
            actual = np.where(match, code, actual)
    else:
        a, b = _quantize_real_bound(
            v, dst, context="sweep", from_fake=fake
        ).tolist()
        actual = np.clip(interior, a, b)
    np.testing.assert_array_equal(actual, expected, err_msg=str((src, dst, bounds, fake)))
    return bool(guards)

total = elements = guarded = 0
steps = [
    (.005, .01), (.05, .03), (.5, .25), (.125, .25),
    (.125, .375), (.005, .03), (.01, .02), (.007, .035),
]
intervals = [
    (2.5, 3), (-3, -2.5), (-5, 2.5), (-2.5, 5), (-2.5, 2.5), (-18.5, 18.5),
]
for dtype, zp in (("uint8", 128), ("int16", 0)):
    limits = np.iinfo(dtype)
    codes = np.arange(limits.min, limits.max + 1, dtype=np.int32)
    for source, step in steps:
        src = QuantParam(scale=[source], zero_point=[zp], dtype=dtype)
        dst = QuantParam(scale=[step], zero_point=[0], dtype="int16")
        x = (codes.astype(np.float32) - zp) * np.float32(source)
        for low, high in intervals:
            for fake in (True, False):
                bounds = (low * step, high * step)
                guarded += compare(codes, x, src, dst, bounds, fake)
                elements += x.size
                total += 1
print(total, elements, guarded)
PY
```
