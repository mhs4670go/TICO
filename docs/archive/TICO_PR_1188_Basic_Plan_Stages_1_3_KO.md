# TICO PR #1188 · Basic Plan 1~3단계 검토 보고서

**정적 per-tensor affine Concat·Clamp와 이를 잇는 layout 경로에서 소비자별 Basic Plan으로 A~D의 유효 사례를 내보냈다.** 내부 경로에서 기존 공유 로직을 차단한 상태로 저장한 Circle을 다시 열어 결과를 비교했다. 공개 export는 기존 resolver 정책을 유지하므로 A~C의 실패가 남아 있다.

[Samsung/TICO PR #1188](https://github.com/Samsung/TICO/pull/1188)의 검토 시점 [head `18fb75d3`](https://github.com/mhs4670go/TICO/commit/18fb75d3f3d4920471c080d11cc7bcce4b65d23d)에서 `review/pr-1188-basic-plan-stages-1-3` 브랜치를 분기했다. [리뷰용 변경 내역](https://github.com/mhs4670go/TICO/compare/18fb75d3f3d4920471c080d11cc7bcce4b65d23d...review/pr-1188-basic-plan-stages-1-3)은 이 시점 이후의 구현, 회귀 테스트, 문서만 포함한다. PR base는 `5be29a73c85465806c9d082dd4b39001bda7ca36`이다. 설계 판단에는 [독립 아키텍처 검토 보고서](https://github.com/mhs4670go/TICO/blob/e4fd6ff3e8bea0eee9a72e6b03a73d9a9d28ae0a/docs/archive/TICO_PR_1188_Architecture_Review_KO.md)의 §2.4~2.7, §4.4, §5.2~5.3을 참고했다.

## 단계별 검토 지점

| 단계 | 결과 | 확인할 코드와 근거 |
|---|---|---|
| 1. 수치 계약과 회귀 테스트 | 완료 | [A·B 입력 grid 및 Concat](../../test/quantization/passes/test_basic_transport_concat.py), [C 연속 Clamp 및 Reshape](../../test/quantization/passes/test_basic_transport_clamp.py), [D 경계와 상수 반올림](../../test/quantization/passes/test_basic_transport_rounding.py)에서 출력 계약과 수치 기준을 고정했다. |
| 2. 읽기 전용 분석 | 완료 | [원본 사실 수집](../../tico/quantization/passes/transport_analysis.py)과 [반복 실행 및 무변경 검사](../../test/quantization/passes/test_transport_domains.py)를 대조한다. 실패한 계획이 원본 그래프에 영향을 주는지도 검사한다. |
| 3. 소비자별 계획과 Circle 실행 | 완료 | [계획 수립](../../tico/quantization/passes/basic_transport_plan.py), [검증](../../tico/quantization/passes/transport_domains.py), [FX 적용](../../tico/quantization/passes/resolve_transport_domains.py), [변환과 저장 후 재로딩](../../test/quantization/passes/basic_transport.py) 순으로 추적할 수 있다. |

## 구현과 선택 방법

- `tico/passes/decompose_fake_quantize_tensor_qparams.py`에서 tensor FQ와 활성화된 cachemask FQ의 Q에 출처를 남긴다. 원래의 scalar FQ와 같은 FX custom metadata를 사용한다. 분해 후 Torch Q의 수치 계산 자체는 그대로다.
- `tico/quantization/passes/transport_analysis.py`가 기존 resolver의 marker 수집을 맡는다. 원본 anchor와 Q/DQ 또는 단독 Q의 source, dtype·코드 범위, FQ 출처, clipping을 읽는다. 상수는 기존 binding을 참조한다. `transport_domains.py`의 검증기는 계획된 qparam과 clipping 의무도 검사한다.
- `ResolveTransportDomains(basic_plan=True)`가 내부 진입점이다. `resolve_transport_domains.py`에서 `analyze → plan_basic → validate_plan → _apply_basic → _lower` 순으로 실행한다. `basic_transport_plan.py`는 원본 FX 노드와 소비자로 경로를 구분한다. 같은 grid를 후보로 한 번만 세되 실행 효과를 소비자별로 유지한다. `propagate_qparam_forward.py`에서 산술 fallback 계산을 재사용한다. `legalize_quantized_clamp.py`의 기존 판정에 실제 도달 범위와 합성한 경계를 전달한다.
- `tico/passes/const_prop_pass.py`, `tico/quantization/passes/qparam_safe_const_prop.py`, `transport_domains.py`가 변환 출처에 따라 상수 평가와 캐시를 구분한다. 생성된 transport Q만 FLOAT32 나눗셈과 half-away-from-zero를 쓴다. 직접 원본 Q는 Torch가 평가한다.
- 공개 설정과 `tico/utils/convert.py`의 순서는 유지했다. 공개 export는 기존 공유 경로를 선택한다. 내부 경로와 공통으로 tensor FQ 출처, marker 수집, 생성된 상수의 수치 규칙, Q/DQ 처리와 최종 검증을 사용한다. 공개 경로에는 A~C의 기존 한계가 남는다.
- `test/quantization/passes/basic_transport.py`의 `export_basic(model, inputs, optimize=True)`가 변환기의 resolver 생성 지점에 제품 인스턴스를 주입한다. 변환기의 실제 PassManager가 RESTART한 횟수와 마지막 refresh 1회를 구분하고 호출마다 plan_basic을 실행하는지 검사한다. 기존 공유 함수로 들어가면 실패한다. 이후 실제로 저장하고 다시 열어 검증한다.
- 회귀는 같은 디렉터리의 `test_basic_transport_{clamp,concat,rounding}.py`, `test_transport_domains.py`, `test_qparam_safe_const_prop.py` 및 `test/unit_test/passes/test_decompose_fake_quantize_tensor_qparam.py`에 있다. 설계의 반올림 범위와 사용자 안내는 `docs/design.md`, `tico/quantization/README.md`에 반영했다.

## 계약과 독립 기준

Python 3.12.14, Torch 2.13.0+cpu, CPU CircleReferenceRuntime으로 측정했다. 아래에서 U는 UINT8(zp 128), I는 INT16(zp 0)이며 숫자는 scale이다. 양자화 메타데이터가 있는 텐서는 모두 per-tensor이고 저장된 quantized_dimension 필드는 0이다. scale은 FLOAT32 직렬화값을 검사한다. 예를 들어 .03은 0.029999999329447746이다.

| 모델 | 입력 | 출력 순서 |
|---|---|---|
| A | [1,4] I.125 또는 U.125 | [1,4] 또는 [2,2] I.125 두 개 |
| B | 각 [1,256] U.5, U.25 | [2,512] I.125 raw, [1,512] I.125 fine, [1,512] I.25 coarse |
| C | [1,256] U.5 | [1,256] I.25 또는 I.375와 I.125. 추가 Reshape 변형에서 A는 [16,16] |
| D 경계 | [1,256] U.05 | [1,256] I.03, scalar·tensor32·tensor64·Q |
| D 내부 tie | [1,256] U.005 | [1,256] I.03, FQ 및 Q |
| D Concat | 각 [1,2] U.125, U.25와 FLOAT32 상수 [1,2] | [1,6] I.25. 대조군에 직접 Q(k) [1,2] INT16 코드(원본 Q의 scale .25, zp 0)와 k [1,2] FLOAT32 추가 |
| Reshape | [1,4] U.5 | [2,2] U.125와 [1,4] U.5 |

입력에 원래 grid의 값만 사용했다. 경계의 기준은 원본 FQ 또는 Q를 실제 호출한 값이다. 생성한 Circle 변환은 FLOAT32에서 나눈 값을 가장 가까운 정수로 반올림하고(정확히 절반이면 0에서 먼 쪽) zero point를 더한 뒤 코드 범위로 제한한다. 테스트는 독립 NumPy 식 또는 직접 명시한 코드를 사용한다. 전체 정수 MINIMUM/MAXIMUM을 NATIVE로 실행하면 미지원 오류가 발생한다. 전체 Clamp는 FAKE_QUANTIZE 복원값을 정확히 비교하고, 가능한 QUANTIZE prefix는 추출해 NATIVE 코드를 비교했다. verify는 구조 검사다. NPU 검증은 수행하지 않았다.

## 회귀별 결과

| 사례 | 수정 전 | Basic Plan | 현재 공개 export | 독립 기대 |
|---|---|---|---|---|
| A 미확정, Reshape 포함 | 동일 grid 충돌 | 두 출력 일치 | 충돌 | 두 출력 코드 [-5,-4,4,5] |
| A U8 anchor | 일치 | 일치 | 일치 | 위와 동일 |
| A 미확정 .125와 .25 | 거부 | 거부 | 거부 | 충돌 진단 |
| B -70, None | 일치 | 일치 | 일치 | 세 출력 일치 |
| B -70.0625 | 거부 | 세 출력 일치 | 거부 | 두 대조군과 동일 |
| B -63.0625 또는 범위만 맞는 .375/.75 raw Concat | 거부 | 거부 | 거부 | 무손실 증명 불가 |
| C .25, A 단독 / A+B / B 먼저 선언 | 최대 .5 / .75 / .75 | 모두 .5 | .5 / .75 / .75 | 최대 .5, 코드 ±2 |
| C .375, 같은 순서 | 최대 .375 / .75 / .75 | 모두 .75 | .375 / .75 / .75 | 최대 .75, 코드 ±2 |
| C B 단독·공유 | .625 | .625 | .625 | 코드 ±5 |
| C 두 번째 제거 / 실제 ±.25로 제한 | 일치 | 일치 | 일치 | 제거 시 A ±2, 제한 시 ±1, B ±5 |
| D .555, FQ scalar / f32 / f64 / Q | ±19 / ±19 / ±18 / ±18 | ±19 / ±19 / ±19 / ±18 | Basic과 동일 | 원본 FQ 세 종류 ±19, Q ±18 |
| D Concat 동적·상수 | [3,-3,4,-4,2,-2] | [3,-3,4,-4,3,-3] | Basic과 동일 | 생성 Q는 ±3, 원본 Q eager는 [2,-2,4,-4,2,-2] |
| D 내부 tie, eager와 다른 개수 FQ/Q | 8/36 | 8/36 | 8/36 | Circle 규칙과 불일치 0, 형제 차이 0 |
| Reshape 양 순서 | 일치 | 일치 | 일치 | NATIVE [120,124,132,136], 직접 분기 [126,127,129,130] |

### 최초 차이와 경로

- A는 원본과 분해 직후가 같았다. 기존 resolver가 storage 후보를 셀 때 FQ와 Q/DQ의 출처 차이를 별도 grid처럼 취급했다. B도 분해 직후는 같았고 기존 Clamp 경로 선택에서 도달 불가능한 하한을 이유로 실패했다. U.5와 U.25의 합집합은 [-64,63.5]이다. 두 입력 step은 .125의 4배와 2배이고 실제 양끝이 I.125에 들어간다. 중첩 Concat이 이 근거를 잇는다. raw 값 범위는 [-64,1.125]이고 두 형제는 [-64,63.5]이다.
- C는 256개 모두 원본과 분해 직후가 같았다. 두 번째 Clamp는 [-.625,.625]를 바꾸지 않는다. .25의 기존 공유 경로는 .125에서 정확히 보존된 .625를 Circle Q로 3으로 반올림했다. .375의 기존 단독 경로는 첫 Clamp의 .625를 U.5에서 .5로 먼저 줄여 두 번째 변환에서 코드 1이 됐다. 둘 다 253개가 틀렸다.
- C Basic의 실제 두 분기는 각각 U.5 → QUANTIZE → MINIMUM → MAXIMUM이다. A의 .25 경로는 .625/.25=2.5를 FQ가 ties-to-even으로 2로 만든다. .375 경로는 .625/.375가 약 1.667이어서 2다. 두 경로 모두 저장한 상·하한은 +2와 -2다. B는 .125에서 +5와 -5다. 입력 코드 [126,127,128,129,130]에 대한 A의 최종 코드는 .25에서 [-2,-2,0,2,2], .375에서 [-2,-1,0,1,2], B는 [-5,-4,0,4,5]다. NATIVE로 추출한 Q 출력에 저장된 MIN/MAX 상수를 적용하고 전체 256개를 비교했다.
- D에서 .555의 scalar FQ와 f64 FQ는 분해된 Q를 그대로 실행하면 233개가 원본과 다르다. f32 FQ와 명시 Q는 차이가 없다. 기존에는 scalar만 출처를 복구해 실제 bound를 맞췄다. 현재는 활성화된 tensor FQ도 출처를 보존한다. .005 진단에서 원본 FX, FQ 분해 직후, ATen 분해 직후, Circle의 불일치 개수는 FQ에서 0→28→28→8, Q에서 0→0→0→36이었다. O1 off/on 및 두 선언 순서에서 형제로 생긴 차이는 0이었다.
- D Concat에서 첫 차이는 동적 Q 실행과 생성된 상수 Q의 오프라인 평가 규칙이 달랐던 지점이다. 새 상수 payload는 [3,-3]이다. 같은 상수의 직접 Q(k)는 [2,-2], raw k는 원본 FLOAT32다. 대조군은 원본에서도 qparam 없는 노드 경고가 있었으며 검증과 실행은 성공했다.

### 읽기 전용 검증

FX 노드와 users, 그래프 문자열, 전체 metadata 표현, 중첩 qparam 복사본, signature, state_dict와 constants의 객체·포인터·내용을 비교했다. 두 번 분석·계획한 결과의 동등성, 상수 원본 참조, 앞선 유효한 분기가 있는 계획 실패의 무변경, 동일 및 새 resolver 재실행의 안정성을 검사했다. raw 경로 누락, narrow clipping 제거, 동일 grid의 잘못된 Clamp 출처를 주입해 검증 거부도 확인했다.

### 실행 중 추가로 확인한 문제

- 초기 구현의 반복 적용이 같은 Concat grid에서 입력의 진단용 min/max를 가져왔고, 보호된 embedding의 기존 qparam 객체도 같은 값의 새 객체로 대체했다. 처음 실행한 디렉터리 테스트에서 두 실패를 확인했다. 이미 일치하는 domain과 원래 객체를 유지하도록 수정했다.
- C에서 두 Clamp 사이에 Reshape를 넣으면 항등인 두 번째 Clamp도 첫 Clamp의 raw 값을 요구했다. 항등 처리 후에는 실제로 더 좁게 자르는 두 번째 Clamp가 단독일 때만 거부되는 현상도 재현했다. 최종 구현은 해당 경로에서만 첫 Clamp를 건너뛰고 원래 입력을 layout에 통과시켜 두 번째 Clamp에 합성한 경계를 적용한다. 중간 Clamp의 다른 사용자와 raw 경로는 유지된다. 두 step, 첫 출력 단독·두 출력 동시, ±1 및 ±.25의 8개 변형을 모두 비교했다. 이 합성은 명시적 Q/DQ, Concat, PAD, MX 제약을 건너뛰지 않는다.

## 실행 명령

저장소 루트에서 기존 가상환경을 사용했다. 회귀의 기대값은 독립적으로 계산하며 단독 결과와의 비교는 보조 검증이다.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

python -m unittest test.quantization.passes.test_basic_transport_clamp \
  test.quantization.passes.test_transport_domains.BasicTransportAnalysisTest \
  test.quantization.passes.test_basic_transport_concat \
  test.quantization.passes.test_basic_transport_rounding -v
python -m unittest test.quantization.passes.test_explicit_embedding_retarget -v
python -m unittest test.unit_test.passes.test_decompose_fake_quantize_tensor_qparam \
  test.unit_test.passes.test_decompose_fake_quantize \
  test.unit_test.passes.test_decompose_fake_quantize_quant_type
python -m unittest discover -s test/quantization/passes -v
for i in 0 1 2 3; do
    ./ccex test --shard-index "$i" --shard-count 4
done
git diff --check 18fb75d3f3d4920471c080d11cc7bcce4b65d23d HEAD
```

수정 전 수치는 PR head를 별도로 실행해 얻었다. 수정 후에는 같은 입력으로 공개 export와 Basic Plan을 따로 실행하고, 원본 FX·FQ 분해·ATen 분해·Circle 단계별 출력을 대조했다. 위의 회귀 테스트는 저장소 밖 진단 스크립트 없이 실행할 수 있다.

추가 21개 사례는 변환기가 생성하는 resolver에만 Basic Plan을 지정해 실행했다. MX 직접 affine 및 raw·다중·standalone 거부, embedding, split/Concat, narrow, 순차 rounding·saturation, 상수와 float 사용자가 대상이다. 별도 진단에서도 MX 입력에서 두 Clamp의 합성을 거부함을 확인했다.

```bash
python - <<'PY'
import unittest
from unittest.mock import patch
from tico.quantization.passes.resolve_transport_domains import ResolveTransportDomains

cases = [
    "transport_domains.NarrowInt16ExportTest",
    "legalize_mx_affine_domains_export.LegalizeMxAffineDomainsExportTest.test_mx_clamp_keeps_explicit_affine_output",
    "legalize_mx_affine_domains_export.LegalizeMxAffineDomainsExportTest.test_mx_clamp_requires_a_private_affine_marker",
    "legalize_mx_affine_domains_export.LegalizeMxAffineDomainsExportTest.test_independent_clamp_restart_preserves_mx_path_and_affine_output",
    "legalize_mx_affine_domains_export.LegalizeMxAffineDomainsExportTest.test_mx_clamp_uses_the_explicit_quantizer_for_bound_codes",
    "embedding_float_continuation",
    "split_concat_domain_export",
    "transport_domain_export.TransportDomainExportTest.test_transport_preserves_sequential_rounding_and_saturation",
    "transport_domain_export.TransportDomainExportTest.test_shared_concat_keeps_narrow_clipping_local_to_one_request",
    "transport_constant_export",
]
with patch("tico.utils.convert.ResolveTransportDomains",
           side_effect=lambda: ResolveTransportDomains(basic_plan=True)):
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["test.quantization.passes.test_" + name for name in cases]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
PY
```

## 검증 집계와 판단

| 실행 | 통과 | 건너뜀 | 실패 |
|---|---:|---:|---:|
| 핵심 Basic Plan 및 읽기 전용·변조 거부 테스트 최종 재실행 | 16 | 0 | 0 |
| 기존 사례의 Basic Plan 추가 실행 | 21 | 0 | 0 |
| 보호된 embedding retarget 재실행 | 4 | 0 | 0 |
| FQ 분해 관련 단위 테스트 | 24 | 0 | 0 |
| quantization/passes 디렉터리 전체 재실행 | 382 | 0 | 0 |
| 전체 기본 스위트 shard 0 | 1537 | 7 | 0 |
| shard 1 | 1511 | 33 | 0 |
| shard 2 | 1533 | 11 | 0 |
| shard 3 | 1535 | 8 | 0 |
| 전체 기본 스위트 합계 | 6116 | 59 | 0 |

각 그룹은 중복되므로 합산하지 않는다. 초기 디렉터리 실행은 380개 중 2개가 실패했다. 수정 후 382개가 통과했으며, 이 실행 시작 후 추가한 rounding 출처 변조 테스트는 핵심 16개에 포함돼 있다. 단일 프로세스의 첫 전체 실행은 수정 전 모듈이 이미 로드돼 중단했고, 수정 후 4개 shard로 병렬 재실행했다. 이 전체 실행 시작 뒤 보완한 Clamp 간 layout 합성과 MX 제한은 최종 코드에서 16개 및 21개 그룹과 별도 MX 거부 대조군으로 재검증했다. GPU, 일부 선택 의존성, 내부 데이터·컴파일러, 대형 모델·메모리 관련 opt-in 항목 등은 건너뛰었다. 외부 백엔드 및 NPU는 미실행이다.

수정한 Python 파일 16개를 대상으로 `ufmt format` 및 `lintrunner`가 통과했다. 마지막 MX 제한 추가 후 해당 파일에 다시 `lintrunner`를 실행했다. `git diff --check`와 별도 임시 인덱스에서 head 기준 패치의 `git apply --cached --check`, 작업 트리 기준 `git apply --reverse --check`도 통과했다.

**판단** — 요청한 정적 per-tensor affine 범위에서 대안 B의 4단계 검토에 진입할 근거가 있다. A~D의 유효 경로에는 기존 최대 coverage 선택이나 variant 재사용이 필요하지 않았다. O1이 일부 중복 연산을 제거해도 O1 이전 독립 경로의 정확성은 별도로 확인했다. 공개 경로에는 A~C가 남아 있으므로 공개 기본값 전환과 머지 판단은 별개다. 범용 동적 범위 분석, 추가 MX 경로, 전체 PyTorch 내부 반올림 재현, 선택적 공유 최적화는 이번 구현에 포함하지 않았다. 3단계에서 중단했다.
