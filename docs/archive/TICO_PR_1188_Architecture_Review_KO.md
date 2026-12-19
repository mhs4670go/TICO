# Samsung/TICO PR #1188 독립 아키텍처 검토 보고서

**[PR #1188 · Centralize transport domain resolution](https://github.com/Samsung/TICO/pull/1188)**  
**검토 기준** `18fb75d3f3d4920471c080d11cc7bcce4b65d23d`  
**머지 권고** 구조 변경 후 머지 · 대안 B 채택

> **결정 원칙**  
> 소비자별로 유효한 변환 경로가 존재하면, 경로 공유의 안전성을 증명하지 못해도 그 기본 경로로 export할 수 있어야 한다.

## 목차

1. [결론](#1-결론)
2. [원인과 증거](#2-원인과-증거)
3. [책임 분류표와 대표 그래프](#3-책임-분류표와-대표-그래프)
4. [기본 변환과 아키텍처 대안](#4-기본-변환과-아키텍처-대안)
5. [권장 아키텍처와 실행 계획](#5-권장-아키텍처와-실행-계획)
6. [검증 범위](#6-검증-범위)

## 1. 결론

**Transport domain 결정의 중앙화를 유지하고, 단일 resolver 내부에서 사실 수집·기본 계획·선택적 최적화·그래프 변경을 분리한 뒤 머지할 것을 권고한다.** 별도의 legalization pass와 optimization pass를 처음부터 독립적으로 구현하는 대안 C까지 요구할 근거는 부족하다.

### 판단 근거 세 가지

1. **중앙화가 해결하는 기존 결함이 실제로 존재한다.** Base에서는 quantizer 선언 순서에 따라 잘못된 Circle이 생성됐다. 구조 검증과 FAKE_QUANTIZE 실행이 성공해도 NATIVE 정수 코드가 틀렸다. 최신 PR은 두 선언 순서와 O1 활성화 여부 모두에서 이 문제를 해결했다.
2. **현재 resolver는 유효한 변환의 존재 여부와 경로 공유의 가능성을 충분히 구분하지 못한다.** 최신 커밋에서 같은 저장 grid를 요청하는 두 연산을 충돌로 판정했다. 도달할 수 없는 Clamp 하한 때문에 유효한 정수 그래프의 생성도 거부했다. 두 사례 모두 base와 직전 커밋에서는 성공했다.
3. **Pass 분리만으로 수치 계약을 보장하기 어렵다.** FQ 분해 단계부터 eager와 차이가 생겼고, quantizer가 하나인 그래프에서도 같은 값이 상수인지 동적 입력인지에 따라 다른 코드가 나왔다. 일부 MXINT8 그래프는 기존 quantizer를 이동해야 유효한 Circle을 만들 수 있었다.

| 판단 항목 | 권고 |
|---|---|
| Transport domain 결정 중앙화 | 유지 |
| 기존 `FoldQuantOps`와 backward propagation 복원 | 반대 |
| 현 상태 머지 | 반대 |
| 확인된 오류만 국소 수정 | 단기 대응으로 가능하나 구조적 재발 위험이 남음 |
| 단일 resolver 내부의 계획·변경 분리 | **채택** |
| 독립적인 후처리 optimization pass | 실제 중간 그래프가 필요한 범위에서 후속 검토 |
| 모든 eager 연산의 bit-exact 재현 | 별도의 수치 계약 결정 필요 |
| 새로운 NPU fallback 도입 | 권고하지 않음 |

이 보고서에서 `U8(s,z)`와 `I16(s,z)`는 각각 UINT8과 INT16의 scale과 zero point를 나타낸다. Q는 Quantize, DQ는 Dequantize, FQ는 Fake Quantize다. **Raw**는 해당 출력까지 가는 경로에 별도 quantizer가 없는 관측을 뜻한다. Raw라는 이름만으로 외부 dtype이 FLOAT32이거나 모든 eager 값이 보존된다고 가정하지 않는다.

## 2. 원인과 증거

### 2.1 수치 정확성의 비교 기준

| 비교 | 답하는 질문 | 이 비교만으로 확인할 수 없는 것 |
|---|---|---|
| PyTorch eager ↔ 단독 Circle | 개별 lowering이 원래 의도한 수치를 구현하는가 | 다른 분기가 추가돼도 보존되는가 |
| 단독 Circle ↔ 공유 Circle | 공유 때문에 추가적인 수치 변화가 생기는가 | 단독 lowering 자체가 정확한가 |
| Base ↔ 이전 PR ↔ 최신 PR | 기존 지원 그래프와 외부 계약에 회귀가 있는가 | 기존 구현이 올바른가 |

두 번째 비교에서는 입력과 해당 출력의 dtype, shape, scale, zero point가 동일한 경우만 직접 비교했다. TICO가 양자화된 입력을 외부 계약으로 채택하면 원래 FP32 입력에 있던 일부 정보는 경계에서 소실될 수 있다. [design.md L833–877](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/docs/design.md#L833-L877)과 [base design.md L724–767](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/docs/design.md#L724-L767)에 이 정책이 설명돼 있다.

| 대상 | 현재 확인되는 계약 | 권장 검증 기준 |
|---|---|---|
| Transport | 코드 복사와 올바른 domain mapping | 정수 코드와 해석된 실숫값 모두 보존 |
| 명시적 standalone Q | 정수 출력과 원래 quantizer 경계 유지 | 출력 코드 직접 비교. Backend tie 차이는 명시적 정책으로 관리 |
| Q/DQ 및 FQ | 도메인 표시로 fold 가능. 기존 requantization과 clipping 보존 | 채택한 입력 ABI에서 복원값과 코드 모두 비교 |
| Raw 출력 | 기존 저장 정책과 명시된 외부 계약 유지 | 공유 때문에 새로운 손실이 생기지 않는지 검사 |
| 상수 인코딩 | 실제 integer payload 생성과 float 사용자 보호 | 원래 quantizer 또는 명시적으로 채택한 backend 연산의 코드와 비교 |
| Backend requantization | Circle 연산으로 명시 | Reference 의미와 실제 NPU 의미를 각각 검증 |
| Narrow INT16 | `-32768`과 `-32767`의 차이 보존 | 경계 코드에서 clipping 검증 |

[design.md L424–441](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/docs/design.md#L424-L441)은 명시적 quantizer가 원래 생성할 코드와 반올림을 보존한다는 강한 표현을 사용한다. 한편 [test_concat_domain_legalization.py L771–788](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_concat_domain_legalization.py#L771-L788)은 Reference Runtime의 half-away-from-zero를 명시적으로 기대하고 실제 정수 backend는 별도로 취급한다. 두 기준의 적용 범위를 문서에서 구분할 필요가 있다.

### 2.2 원래 PR의 동기 — 기존 구현이 잘못된 Circle을 생성한다

다음 모델을 세 커밋에서 실행했다.

```text
             ┌─ Reshape(2,2) ─ FQ(.125,128) ─ output A
x [1,4] ─────┤
             └─ FQ(.5,128) ───────────────── output B
```

입력은 U8(.5,128)이고 코드는 `[126,127,129,130]`이다. 올바른 A 출력 코드는 `[120,124,132,136]`이다.

| 버전 | Reshape 분기 먼저 선언 | 직접 FQ 먼저 선언 |
|---|---|---|
| Base `5be29a7` | **[126,127,129,130]** | [120,124,132,136] |
| 이전 `44706bd` | [120,124,132,136] | [120,124,132,136] |
| 최신 `18fb75d` | [120,124,132,136] | [120,124,132,136] |

O1을 켜거나 꺼도 동일했다. Base의 실패 그래프에는 `RESHAPE`만 있었다. 입력 코드를 그대로 복사하면서 출력 scale만 .125로 바꿔 첫 값이 -1.0에서 -0.25로 해석됐다. 구조 검증과 FAKE_QUANTIZE 비교는 모두 통과했다.

최신 PR에서는 두 순서 모두 다음 그래프가 생성됐다.

```text
U8(.5) → RESHAPE[U8(.5)] → QUANTIZE[U8(.125)]
```

기존 구현은 Q/DQ를 순회하며 producer에 qparam을 할당하고 즉시 DQ를 제거했다. 이후 전파와 dtype bridge가 이미 변경된 그래프를 읽어 결정을 보완했다. 먼저 방문한 요청과 실제 producer storage가 혼동될 수 있었다. 최신 PR은 직접 producer 요청을 먼저 확정해 이 실패를 해결했다.

- 기존 경로 · [base fold_quant_ops.py L285–388](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/passes/fold_quant_ops.py#L285-L388), [base propagate_qparam_backward.py L45–130](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/passes/propagate_qparam_backward.py#L45-L130), [base insert_quantize_on_dtype_mismatch.py L270–354](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/passes/insert_quantize_on_dtype_mismatch.py#L270-L354), [base insert_quantize_on_dtype_mismatch.py L386–445](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/passes/insert_quantize_on_dtype_mismatch.py#L386-L445)
- 현재 경로와 회귀 테스트 · [resolve_transport_domains.py L432–517](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L432-L517), [test_transport_domain_export.py L35–80](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L35-L80), [test_transport_domain_export.py L608–648](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L608-L648), [test_transport_domain_export.py L761–812](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L761-L812)

### 2.3 첨부 진단의 세 버전 독립 재현

첨부 부록을 수정하지 않고 각 버전에서 17가지 export 조합을 O1 off/on으로 실행했다.

| 버전 | 저장·검증·실행 완료 | 예외 발생 |
|---|---:|---:|
| Base `5be29a7` | 20/34 | 14 |
| 이전 `44706bd` | 34/34 | 0 |
| 최신 `18fb75d` | 28/34 | 6 |

완료 횟수에는 수치 불일치가 포함된다. 부록은 예외를 기록하고 계속 실행하므로 각 출력 내용을 별도로 검토했다.

| 사례 | Base | 이전 PR | 최신 PR | 분류 |
|---|---|---|---|---|
| 입력 domain 없는 동일 grid FQ + Q/DQ | 성공 | 성공 | **실패** | 신규 export 회귀 |
| 위 사례에 Reshape 추가 | 성공 | 성공 | **실패** | 신규 export 회귀 |
| 입력 U8 domain 확정 | 성공 | 성공 | 성공 | 대조군 |
| 중첩 Concat, 하한 -70 | 성공 | 성공 | 성공 | 대조군 |
| 중첩 Concat, 하한 -70.0625 | 성공 | 성공 | **실패** | 신규 export 회귀 |
| Tensor FQ, float32 scale | 일치 | 일치 | 일치 | 대조군 |
| Tensor FQ, float64 scale | 일치 | 2개 불일치 | 2개 불일치 | PR 계열 수치 회귀 |
| .005 → .03 내부 tie | standalone Q 경로 실패 | FQ 8개, Q 36개 불일치 | 동일 | 분해 및 실행 의미 문제 |
| Concat 상수 ±.555 | 변환 또는 실행 준비 실패 | FQ 2개 불일치 | 동일 | 새 지원 경로의 인코딩 문제 |

최신 PR의 여섯 예외는 위 세 가지 실패 조합이 각각 O1 off/on에서 재현된 결과다.

### 2.4 구조적 결함과 신규 회귀

#### 동일한 저장 후보를 두 개의 충돌 후보로 해석한다

```text
x → Clamp(-.625,.625)
       ├─ FQ(INT16, .125, 0)
       └─ explicit Q(.125) → DQ(.125)
```

입력 qparam이 없을 때 최신 head는 다음 오류를 발생시켰다. 핵심 인자만 발췌했다.

```text
Ambiguous transport source clamp: incompatible unanchored requests
QuantParam(scale=[0.125], zero_point=[0], dtype='int16')
and QuantParam(scale=[0.125], zero_point=[0], dtype='int16')
```

1. [legalize_quantized_clamp.py L45–48](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L45-L48)에서 `QuantizeRoute`는 `(TensorDomain, bool | None)`으로 정의된다.
2. [resolve_transport_domains.py L838–863](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L838-L863)은 Clamp에 대해 FQ 출처가 다른 요청을 별도로 등록한다.
3. [resolve_transport_domains.py L595–605](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L595-L605)는 미확정 producer의 `proposals[node].values()`에 두 항목이 있으면 충돌로 판정한다.

입력에 U8(.125,128)를 먼저 지정하면 성공한다. 입력 domain이 없는 경우에도 base와 이전 PR은 I16(.125,0) 입력과 출력으로 변환했다.

**저장 후보는 하나이고 관측 방식은 두 개다.** 저장 후보의 호환성을 먼저 검사한 뒤 두 실행 효과가 이 사례에서 동일한 결과를 내는지 확인해야 한다. `from_fake`를 제거하거나 같은 grid의 요청을 무조건 합치면 다른 tie 사례를 다시 깨뜨린다.

#### 저장 가능한 전체 범위와 도달 가능한 값을 혼동한다

```text
x = U8(.5,128)     # [-64, 63.5]
y = U8(.25,128)    # [-32, 31.75]
c = concat(x, y)
fine, coarse = FQ_I16(c, .125), FQ_I16(c, .25)
out = concat(c, c)
raw = clamp(out, lower, 1.125)
```

하한 -70과 -70.0625는 모두 허용된 입력에서 도달할 수 없다. 최신 head는 -70에서 성공하고 -70.0625에서만 거부했다. 추가로 각 입력의 U8 코드 256개를 모두 포함한 배열을 사용했다. -70과 하한을 제거한 모델은 최신 head에서 세 출력 모두 eager와 일치했다. -70.0625 모델은 base와 직전 PR에서 세 출력 모두 일치했다.

[resolve_transport_domains.py L124–177](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L124-L177), [resolve_transport_domains.py L649–680](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L649-L680), [resolve_transport_domains.py L730–763](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L730-L763)은 중첩 Concat이 무손실로 표현 가능한 다른 grid를 전달한다. [legalize_quantized_clamp.py L323–357](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L323-L357)의 `clamp_observers()`는 해당 domain의 전체 dtype 양 끝을 사용해 Clamp 결과를 계산한다.

I16(.125,0)은 -4096까지 저장할 수 있다. 실제 이 그래프에서는 -64보다 작은 값이 생성되지 않는다. -70.0625는 .125의 정수배가 아니므로 전체 INT16 범위를 가정하면 표현 불가능한 하한으로 보인다.

**권고** · 확정된 입력의 코드 범위, 정적 literal의 실제 값, Concat 피연산자 범위의 합집합을 보존한다. 코드 보존 transport에서는 이 정보를 전달하고, 명시적 Q나 산술 경계에서는 보수적으로 갱신한다. 이 사례에는 범용 범위 분석기까지 필요하지 않다.


### 2.5 국소 구현 오류와 기존 수치 한계

#### U8(.005) → Clamp(±.6) → I16(.03)에서 최초 차이는 FQ 분해 단계에 생긴다

U8 코드 256개를 사용하고 원본 FX와 분해한 FX를 각 단계에서 실행했다. 아래 수치는 각 분기에서 원래 eager와 다른 코드의 개수다. 마지막 행만 공유 결과와 단독 결과를 비교한다.

| 실행 단계 | FQ 분기 | Standalone Q 분기 |
|---|---:|---:|
| 원본 ExportedProgram | 0 | 0 |
| `DecomposeFakeQuantize` 직후 | **28** | 0 |
| ATen decomposition 직후 | 28 | 0 |
| 단독 Circle FAKE_QUANTIZE | 8 | 36 |
| 공유 Circle FAKE_QUANTIZE | 8 | 36 |
| 공유 Circle ↔ 단독 Circle | **0** | **0** |

두 quantizer의 선언 순서를 바꿔도 결과가 같았다. 두 종류의 차이를 구분해야 한다.

**PyTorch 내부의 연산 차이.** ATen FQ는 FLOAT32 scale의 역수를 사용한다. Decomposed Q는 Python scalar의 역수를 먼저 계산한다. 두 연산이 모두 `round`를 사용해도 곱셈 결과가 반올림 경계의 양쪽에 놓일 수 있다. [decompose_fake_quantize.py L78–104](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/decompose_fake_quantize.py#L78-L104)가 기록하는 scalar FQ 출처는 나중에 분석에 사용된다. 생성된 decomposed Q 자체는 여전히 원래 Q의 계산 방식을 따른다.

**Reference Runtime의 변환 의미.** [quantization.py L53–60](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/circle/runtime/quantization.py#L53-L60)과 [quantization.py L120–147](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/circle/runtime/quantization.py#L120-L147)은 FLOAT32 나눗셈 후 half-away-from-zero를 적용한다. [quantize.py L42–56](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/circle/runtime/kernels/quantize.py#L42-L56)의 NATIVE requantization도 입력을 복원한 뒤 대상 grid로 양자화한다. 이 사례에서 독립적으로 계산한 FLOAT32 나눗셈과 half-away 결과는 Circle과 전부 일치했다.

| 입력 U8 코드 | Eager FQ | Eager Q | Circle |
|---:|---:|---:|---:|
| 245 | 20 | 19 | 20 |
| 131 | 0 | 0 | 1 |

[legalize_quantized_clamp.py L347–355](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L347-L355) 역시 내부 값에 대해서는 Circle rounding을 유지하고 경계에서는 원래 요청의 반올림을 별도로 검사한다. 이 사례에서 공유로 인한 추가 차이는 관측되지 않았다. 설계 문서에서 원본 Q의 반올림 보존이 적용되는 범위를 더 정확히 기술해야 한다.

#### 최신 커밋이 해결한 Clamp 반올림 문제

대조군으로 U8(.05) → Clamp(±.555) → I16(.03)을 U8 전체 코드에서 검사했다.

| 버전 | FQ 불일치 | Standalone Q 불일치 |
|---|---:|---:|
| `44706bd` | 233/256 | 0/256 |
| `18fb75d` | **0/256** | **0/256** |

최신 PR의 Circle에는 두 개의 Clamp 경로가 있었다. FQ 경로의 INT16 bound는 ±19였다. Q 경로의 U8 bound는 117과 139였고 이후 INT16 코드가 ±18이었다. 같은 .03 저장 grid에서도 실행 효과에 따라 분리해야 하는 경우가 있다. 이 개선은 유지해야 한다.

근거 · [decompose_fake_quantize.py L95–97](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/decompose_fake_quantize.py#L95-L97), [legalize_quantized_clamp.py L236–273](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L236-L273), [legalize_quantized_clamp.py L329–357](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L329-L357), [resolve_transport_domains.py L689–788](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L689-L788), [test_legalize_quantized_clamp.py L294–343](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_legalize_quantized_clamp.py#L294-L343)

#### Tensor qparams FQ의 출처 보존 누락

| 단계 | Float32 scale | Float64 scale |
|---|---:|---:|
| Eager FQ 경계 코드 | ±19 | ±19 |
| Tensor FQ 분해 직후 | ±19 | ±18 |
| 저장된 Clamp bound | ±19 | ±18 |
| Circle 결과 | ±19 | ±18 |

직렬화된 출력 scale은 두 경우 모두 `0.029999999329447746`이었다.

[decompose_fake_quantize_tensor_qparams.py L178](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/decompose_fake_quantize_tensor_qparams.py#L178), [decompose_fake_quantize_tensor_qparams.py L392–423](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/decompose_fake_quantize_tensor_qparams.py#L392-L423), [decompose_fake_quantize_tensor_qparams.py L435–464](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/decompose_fake_quantize_tensor_qparams.py#L435-L464)는 tensor 값에서 scalar를 추출하고 Q/DQ를 생성한다. 두 생성 경로 모두 scalar FQ에서 추가한 `FROM_FAKE_QUANTIZE` 태그를 기록하지 않는다. [resolve_transport_domains.py L220–221](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L220-L221)은 태그가 없으면 명시적인 decomposed Q와 같은 방식으로 처리한다.

분해 직후부터 차이가 나타났고 저장된 정수 bound 자체도 달랐다. 기존 분해의 수치 차이가 PR의 새 Clamp 경로를 통해 외부 결과 회귀로 드러났다. 원본 FQ의 종류와 scale 평가 방식을 보존해야 한다.

#### Concat 상수 ±.555의 오프라인 인코딩

| 단계 | FQ | Standalone Q |
|---|---:|---:|
| Eager | ±19 | ±18 |
| Scalar FQ 분해 직후 | ±18 | ±18 |
| 저장된 INT16 상수 | ±18 | ±18 |
| 단독 Circle NATIVE | ±18 | ±18 |
| 공유 Circle NATIVE | ±18 | ±18 |

1. [resolve_transport_domains.py L970–982](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L970-L982)의 `_concat()`이 float literal 연결에 새로운 Q를 삽입한다.
2. [resolve_transport_domains.py L301–345](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L301-L345)의 `_insert_conversion()`이 일반적인 affine Q를 생성한다.
3. [qparam_safe_const_prop.py L533–580](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/qparam_safe_const_prop.py#L533-L580)이 실제 float payload를 대상으로 Q의 평가를 허용한다.
4. [const_prop_pass.py L373–444](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/const_prop_pass.py#L373-L444)에서 `node.target(*args_data, **kwargs_data)`를 실행한다.

상수를 실제 정수로 인코딩하는 변경은 유지해야 한다. Base에서는 INT16 tensor에 FLOAT32 크기의 payload가 남아 Reference Runtime 초기화에 실패한 경로가 있었다.

현재 상수 인코더에는 어떤 원본 quantizer를 구현해야 하는지 판단할 정보가 충분하지 않다. 같은 grid의 상수를 공유할 수 있는지는 그 의미를 결정한 다음 판단해야 한다.

### 2.6 추가 반례 1 — 단일 quantizer에서도 수치가 달라진다

분리된 optimization pass가 수치 문제를 해결한다는 가설을 검증하기 위해 다음 모델을 구성했다.

```text
x = U8(.125,128), 값 [+0.625,-0.625]
y = U8(.25,128),  값 [+1,-1]
k = FLOAT32 상수 [+0.625,-0.625]

return standalone_Q_INT16(concat(x,y,k), scale=.25)
```

모든 scale과 입력값은 이진 부동소수점으로 정확히 표현할 수 있다. 저장·재로딩·구조 검증이 성공했고 O1 off/on의 NATIVE 결과가 같았다.

| 실행 | 정수 출력 |
|---|---|
| PyTorch eager | `[2,-2,4,-4,2,-2]` |
| Circle NATIVE | **`[3,-3,4,-4,2,-2]`** |

동일한 논리적 Q에 들어가는 ±.625가 동적 입력에서는 ±3, 상수에서는 ±2가 됐다. 실제 상수 payload도 `[2,-2]`였다. 동적 입력이 Reference의 half-away 변환을 거치고 상수는 decomposed Q의 ties-to-even으로 인코딩된 결과다.

이 모델에는 분기 간 경로 공유가 없다. .625를 .25로 나누는 계산은 정확히 2.5이므로 십진 scale 역수의 정밀도 차이도 배제할 수 있다. 이전 `44706bd`에서도 재현됐다. Base는 standalone Q의 metadata 문제로 이 모델을 정상 export하지 못했다.

**설계상 결론** · 동일한 논리적 Q가 입력의 상수 여부에 따라 서로 다른 rounding을 적용하지 않도록 하는 것을 권고한다. 오프라인 평가가 원본 Q의 의미를 구현하는지, 생성될 Circle Q의 의미를 구현하는지 계획 단계에서 결정해야 한다. Pass를 분리해도 이 계약이 빠져 있으면 문제가 남는다.

### 2.7 추가 반례 2 — 공유 때문에 결과가 달라지는 연속 Clamp

동일한 입출력 계약에서 단독 Circle과 공유 Circle이 달라지는 사례다. 아래에서 `u8(x, s)`는 zp 128의 UINT8 FQ, `fq(x, s)`는 zp 0의 full-range INT16 FQ다.

```python
c = u8(x, 0.5).clamp(-0.625, 0.625)
d = c.clamp(-1.0, 1.0)

a = fq(d, 0.25)
b = fq(c, 0.125)
return a, b
```

입력은 U8 코드 256개 전체다. 두 번째 Clamp는 첫 번째 Clamp의 결과에 적용되므로 원래 실수 의미상 항등이다. A 단독 모델과 공유 모델 모두 입력은 U8(.5,128)이고 출력 A는 I16(.25,0)이다. shape도 모두 `[1,256]`으로 동일하다.

**최신 head에서 저장한 Circle의 FAKE_QUANTIZE 결과**

| 모델 | A 최대 복원값 | A eager 불일치 | B eager 불일치 |
|---|---:|---:|---:|
| A 단독 | .5 | 0 | — |
| B 단독 | — | — | 0 |
| 공유 | **.75** | **253/256** | 0 |
| 공유, 선언 순서 반전 | **.75** | **253/256** | 0 |
| 공유, 두 번째 Clamp 제거 | .5 | 0 | 0 |

O1을 켜거나 꺼도 동일했다. 두 Clamp가 존재할 때의 실패는 세 커밋 모두에서 재현됐다. 두 번째 Clamp를 제거하면 직전 PR과 최신 head에서는 두 분기 모두 일치했다. Base에서는 제거 후에도 선언 순서에 따라 A 또는 B가 253개 달랐다.

**발생 원인**

- A 단독 모델은 첫 번째 Clamp를 입력의 .5 grid에서 수행한다. Bound가 .5로 인코딩되면서 .25 출력의 끝값 코드는 ±2가 된다.
- 공유 모델은 B 때문에 첫 번째 Clamp를 .125 grid에서 수행한다. 여기서는 .625가 정확히 보존된다.
- 두 번째 Clamp 경로에서 .25로 변환할 때 `.625 / .25 = 2.5`가 된다. PyTorch FQ는 2를, Reference requantization은 3을 생성한다.

저장된 Circle에서 해당 `QUANTIZE`만 추출해 앞선 Clamp의 결과에 해당하는 정수 코드를 직접 공급했다.

| 추출한 변환 | NATIVE 출력 코드 집합 |
|---|---|
| 단독 A의 변환 | `{-2,0,2}` |
| 공유 A의 변환 | `{-3,-2,0,2,3}` |

전체 정수 Clamp 그래프는 FAKE_QUANTIZE로 비교했다. 위 NATIVE 결과의 검증 범위는 추출한 변환에 한정된다.

관련 코드 · [resolve_transport_domains.py L180–192](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L180-L192)의 raw 사용 추적, [resolve_transport_domains.py L689–788](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L689-L788)의 Clamp별 후보 선택, [resolve_transport_domains.py L838–881](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L838-L881)의 역방향 요청 전파, [legalize_quantized_clamp.py L323–357](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L323-L357)의 내부 값 및 endpoint 증명

**중간값의 무손실성만으로 하류 양자화 관측의 동등성이 증명되지 않는다.** A 단독 경로가 최종 결과에 일치한 것도 첫 Clamp가 .625를 .5로 바꿨기 때문이다. 단독 경로를 무조건 수치 정답으로 사용하면 이 차이를 놓친다.

이 사례는 두 번째 Clamp가 항상 비활성임을 증명하고 첫 번째 Clamp에서 A와 B의 반올림 요구를 구분하는 경로로 처리할 수 있다.

### 2.8 정책 미정 — raw 출력의 의미

`c = U8(.5,128) → Clamp(±.625)`에 서로 다른 출력을 붙인 실험이다.

| 출력 구성 | Raw 출력 domain | Raw eager 불일치 |
|---|---|---:|
| Raw만 출력 | U8(.5,128) | 253/256 |
| Raw + FQ(.125) | I16(.125,0) | 0 |
| Raw + FQ(.125) + FQ(.25) | I16(.125,0) | 0 |

이 동작은 여러 버전에 걸쳐 존재했다. [resolve_transport_domains.py L691–692](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L691-L692)는 일부 요청 없는 경우 Clamp 후보 분석을 생략한다. 이후 [legalize_quantized_clamp.py L109–133](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L109-L133)의 `resolve_clamp_qparam()`이 입력 domain을 채택한다. [legalize_quantized_clamp.py L253–273](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L253-L273)에서 bound를 그 domain에 맞게 양자화한다.

이 비교에서는 raw 출력 ABI도 바뀌었다. 같은 ABI에서 발생한 2.7절의 공유 오차와 구분해야 한다. 기존 정수 출력 정책이 허용하는 반올림과 새 소비자로 인한 외부 domain 변경을 문서에서 따로 정의할 필요가 있다.

Mixed INT16 Concat의 최대 scale 선택도 기존 TICO 정책이다. 모든 입력값을 무손실로 보존하는 규칙은 아니다. 근거는 [base propagate_qparam_forward.py L220–237](https://github.com/Samsung/TICO/blob/5be29a73c85465806c9d082dd4b39001bda7ca36/tico/quantization/passes/propagate_qparam_forward.py#L220-L237), [resolve_transport_domains.py L101–116](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L101-L116), [resolve_transport_domains.py L164–173](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L164-L173), [design.md L810–817](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/docs/design.md#L810-L817)이다.

## 3. 책임 분류표와 대표 그래프

### 3.1 실제 pass 실행 순서

[convert.py L240–261](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/convert.py#L240-L261), [convert.py L266–328](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/convert.py#L266-L328), [convert.py L333–379](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/convert.py#L333-L379)에서 확인한 실행 순서다.

```text
ExportedProgram
  ├─ DecomposeFakeQuantize
  ├─ DecomposeFakeQuantizeTensorQParams
  ├─ traced_run_decompositions
  ├─ 일반 Circle legalization / optimization / ConstProp
  ├─ has_quantization_ops
  ├─ Pre-fold PassManager (RESTART)
  │    ├─ PreserveEmbeddingQuantization       선택
  │    ├─ MoveAffineQuantizeBeforeLayout     기본 활성화
  │    └─ LegalizeMxAffineDomains            선택
  ├─ Quantization PassManager (RESTART)
  │    ├─ RemoveWeightDequantOp
  │    ├─ QParamSafeConstPropPass
  │    ├─ ResolveTransportDomains
  │    ├─ PropagateQParamForward
  │    ├─ LegalizeQuantizedClamp
  │    ├─ QuantizeBias
  │    ├─ RemoveUnusedPlaceholder
  │    └─ InsertQuantizeOnDtypeMismatch
  ├─ 동일 resolver의 최종 재호출
  ├─ validate_transport_domains
  ├─ check_missing_qparam(strict=False)
  ├─ Circle serialization
  └─ Circle O1 최적화                       기본 활성화
```

[passes.py L45–76](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/passes.py#L45-L76)의 기본 전략은 `RESTART`다. Pass가 `modified=True`를 반환하면 해당 manager 처음부터 다시 실행한다. 두 manager가 분리돼 있어 Clamp 변경이 원래 Q/DQ를 요구하는 pre-fold 정책의 재실행으로 이어지지 않는다. 이 경계는 유지하는 것이 적절하다.

[quantize_bias.py L135–158](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/quantize_bias.py#L135-L158)의 `QuantizeBias`는 실제로 placeholder와 인자를 변경하고 `PassResult(False)`를 반환한다. 마지막 resolver 호출은 이런 늦은 변경을 포괄하는 안전장치다.

**`circle_optimize=False`의 정확한 의미**  
[v1.py L29–36](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/config/v1.py#L29-L36), [convert.py L399–415](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/convert.py#L399-L415), [convert.py L509–517](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/utils/convert.py#L509-L517)에 따르면 이 옵션은 Circle 생성 이후 O1 적용만 제어한다. FX layout 이동, 후보 탐색, Clamp 경로 선택과 복제, Concat 공유, 동일 domain marker 제거, 상수 인코딩은 계속 실행된다. 따라서 이번 O1 off 결과로 resolver 내부의 최적화를 끈 기본 경로의 동작을 추정하지 않았다.

### 3.2 대표 그래프의 실제 정보 흐름

U8(.05) → Clamp(±.555) → I16(.03) FQ와 standalone Q가 함께 있는 성공 사례를 선택했다. FX 그래프와 pass 호출 결과를 관찰하고 저장된 Circle의 연산 및 상수를 대조했다.

**1단계 · 원본 FX**

```text
x → FQ_U8(.05,128) → Clamp(-.555,.555)
                        ├─ FQ_I16(.03,0) ─ output A
                        └─ Q_I16(.03,0)  ─ output B
```

A는 복원된 실숫값을 관측하고 B는 정수 코드를 관측한다.

**2단계 · FQ 분해**

```text
x → Q_U8 → DQ_U8 → Clamp
                       ├─ Q_I16[FQ origin] → DQ_I16 → A
                       └─ Q_I16[explicit] ───────────→ B
```

`DecomposeFakeQuantize`가 생성한 Q에는 `custom["tico_from_fake_quantize"]`가 들어간다. 이 시점에 저장 요청과 평가 방식의 출처가 존재한다.

**3단계 · 요청 수집**

[resolve_transport_domains.py L224–298](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L224-L298)과 [resolve_transport_domains.py L379–472](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L379-L472)에서 직접 입력 marker의 U8(.05,128), Clamp FQ의 I16(.03,0), 범위·dtype·clipping·출처를 확인한다. 실제 `_requests()`의 결과에는 matching Q/DQ 두 개가 있었다. Standalone Q는 `_infer_missing()`의 별도 순회에서 추가 관측자로 수집됐다.

**4단계 · 실행 domain 선택**

| `_route_clamp()`에서 관찰한 실행 후보 | 보존 가능한 관측 |
|---|---|
| I16(.03), FQ 방식의 bound 인코딩 | FQ |
| I16(.03), explicit 방식의 bound 인코딩 | Standalone Q |
| U8(.05), 기존 bound 인코딩 | Standalone Q |

실제로 FQ용 I16 경로와 Q용 U8 경로가 선택됐다. 두 개의 Clamp가 필요하다는 판단은 수치 보존을 위한 조치다. 어떤 후보 조합으로 이를 달성할지는 비용 최적화가 개입할 수 있다.

**5단계 · 그래프 변경과 재실행**

```text
x [U8 .05]
 ├─ Clamp [I16 .03, FQ origin] ────── A
 └─ Clamp [U8 .05] → Q [I16 .03] ── B
```

첫 resolver 호출은 `modified=True`였다. 재실행 시 matching Q/DQ가 이미 제거돼 `_requests()`는 빈 목록이었다. 그 뒤 `LegalizeQuantizedClamp`가 실제 변환과 정수 bound를 생성하고 `modified=True`를 반환했다.

이 모델에서는 마지막 refresh를 포함해 resolver가 네 번 호출됐다. 첫 번째 호출 이후에는 원래 Q/DQ 목록 없이 남아 있는 qparam, quantizer, marker 집합, Clamp 메타데이터를 바탕으로 동작했다.

**6단계 · 저장된 Circle**

```text
x [U8 .05,128]
 ├─ QUANTIZE [I16 .03]
 │    └─ MINIMUM(+19)
 │         └─ MAXIMUM(-19) ────────────── A
 └─ MINIMUM(139)
      └─ MAXIMUM(117)
           └─ QUANTIZE [I16 .03] ─────── B
```

[circle_graph.py L161–173](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/serialize/circle_graph.py#L161-L173)은 qparam으로 실제 tensor dtype을 결정한다. [op_clamp.py L85–129](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/serialize/operators/op_clamp.py#L85-L129)는 MINIMUM과 MAXIMUM을 생성한다. [op_quantize_per_tensor.py L81–161](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/serialize/operators/op_quantize_per_tensor.py#L81-L161)는 Q metadata를 확인하고 필요한 경우 narrow INT16 clipping을 생성한다.


### 3.3 핵심 책임 분류표

각 함수가 동시에 수행하는 필수 결정과 선택적 최적화를 나누어 표시했다. 링크는 실제 검토한 SHA의 소스 행으로 연결된다.

| 함수와 근거 | 현재 책임 | 필수성 및 생략 조건 | 권장 소유자 |
|---|---|---|---|
| `TensorDomain`, `same_domain` · [transport_domains.py L58–83](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/transport_domains.py#L58-L83) | 저장 domain 비교 | **필수.** dtype만 비교하면 같은 dtype의 scale/ZP 변경을 놓친다 | 공통 domain 규칙 |
| `map_transport_domain` · [transport_domains.py L294–387](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/transport_domains.py#L294-L387) | Affine axis, partition, MX mapping | **필수.** Channel 또는 MX grouping이 바뀌면 코드의 의미가 달라진다 | 공통 transport 규칙 |
| `transport_inputs` · [transport_domains.py L192–215](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/transport_domains.py#L192-L215) | 데이터 입력, 반복 피연산자, split slot 식별 | **필수.** Shape/index나 tuple에 잘못된 domain이 전파될 수 있다 | 공통 transport 규칙 |
| `_requests`, `validate_quantize` · [resolve_transport_domains.py L237–298](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L237-L298), [transport_domains.py L390–458](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/transport_domains.py#L390-L458) | Q/DQ 일치, dtype, range, clipping 확인 | **필수.** Q/DQ 제거 후 원래 인자 복구가 어렵다 | 읽기 전용 요청 수집 |
| `call`의 직접 producer 할당 · [resolve_transport_domains.py L443–472](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L443-L472) | 최초 직접 요청을 입력·producer anchor로 채택 | **기본 정책.** 기존 NPU 입력 ABI를 유지한다. Circle 형식이 강제하지는 않는다 | 입력 및 producer 정책 |
| `_infer_missing.propose` · [resolve_transport_domains.py L838–905](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L838-L905) | 미확정 입력에 역방향 요청 전달 | **조건부 필수.** 다른 anchor가 없는 지원 그래프에 필요하다 | 분석 및 계획 |
| `_residual_uses` · [resolve_transport_domains.py L180–192](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L180-L192) | Raw 및 산술 소비자 식별 | **필수.** 특정 quantizer의 손실이 다른 소비자에게 전파될 수 있다 | 소비자별 관측 분석 |
| `_concat_fallback` · [resolve_transport_domains.py L101–116](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L101-L116) | 동일 입력 또는 mixed INT16 최대 scale 선택 | **기존 정책.** 임의의 새로운 손실성 grid 선택을 허가하지 않는다 | Concat 정책 |
| `_concat_storage_domains`의 후보 증명 · [resolve_transport_domains.py L124–177](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L124-L177) | 각 피연산자와 literal의 표현 가능성 검사 | Raw 또는 독립 요청 보존 시 **필수** | Concat 기본 계획 |
| `_concat_storage_domains`의 우선순위 · [resolve_transport_domains.py L164–173](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L164-L173) | 무손실 후보 중 저장 grid 결정 | 외부 계약과 실행 효과가 같을 때 **선택적** | 계획 비용 평가 |
| `_concat`, `_insert_conversion` · [resolve_transport_domains.py L301–345](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L301-L345), [resolve_transport_domains.py L970–1018](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L970-L1018) | 입력별 명시적 Q 삽입 | **필수.** 해석이 다른 코드를 그대로 Concat할 수 없다 | 그래프 생성 |
| `_route_grids`의 분기 복제 · [resolve_transport_domains.py L790–830](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L790-L830) | 원본 피연산자에서 독립 경로 생성 | **조건부 필수.** 첫 경로에서 잃은 값을 다른 요청에 복구할 수 없는 경우 | 기본 계획 |
| `_route_grids`의 `variants` 재사용 · [resolve_transport_domains.py L799–815](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L799-L815) | 동일 변환 경로 공유 | **선택적.** 생략하면 연산과 임시 tensor가 증가한다 | 최적화 |
| `clamp_observers` · [legalize_quantized_clamp.py L284–357](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L284-L357) | 실행 후보의 보존 가능성 검사 | **필수.** Bound와 내부 값의 반올림을 확인해야 한다 | Clamp 의미 분석 |
| `_route_clamp`의 MX 및 raw 검사 · [resolve_transport_domains.py L708–729](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L708-L729), [resolve_transport_domains.py L749–763](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L749-L763) | 미지원 관측과 실행 가능성 판단 | **필수.** Raw MX에 임의 affine domain을 부여할 수 없다 | Clamp 기본 계획 |
| `_route_clamp`의 `best` 선택 · [resolve_transport_domains.py L753–778](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L753-L778) | 많은 요청을 만족하는 후보 선택 | **선택적.** 개별 요청 경로가 먼저 존재해야 한다 | 최적화 |
| `_route_clamp`의 `node_copy` · [resolve_transport_domains.py L780–788](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L780-L788) | 서로 다른 bound 또는 경로 생성 | 수치적으로 충돌하는 요청에서 **필수** | 그래프 생성 |
| `_lower` · [resolve_transport_domains.py L947–968](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L947-L968) | Marker의 DQ 제거, 필요 시 Q 유지 | 채택한 정수 표현으로 lowering하는 데 **필수** | 계획 적용 |
| 최종 동일 grid Q 제거 · [resolve_transport_domains.py L521–540](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L521-L540) | 늦게 증명된 identity 제거 | Clipping 및 독립 효과가 없을 때만 **선택적** | 효과 검증 후 정리 |
| `LegalizeQuantizedClamp` · [legalize_quantized_clamp.py L474–578](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L474-L578) | 입력 정렬, 정수 bound, 불필요한 bound 제거 | 정렬과 인코딩은 **필수**. Identity 제거는 선택적 | Clamp lowering |
| `RemoveWeightDequantOp` · [remove_weight_dequant_op.py L214–283](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/remove_weight_dequant_op.py#L214-L283) | 실제 상수 storage와 DQ 확인 | **필수.** FX의 val만으로 실제 저장 dtype을 증명할 수 없다 | 상수·weight 처리 |
| `QParamSafeConstPropPass` · [qparam_safe_const_prop.py L520–586](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/qparam_safe_const_prop.py#L520-L586) | 상수 평가 및 qparam과 payload 결합 | 올바른 payload는 **필수**. Runtime Q의 오프라인 치환은 조건부 | 상수 평가 |
| `propagate_arithmetic_domain` · [propagate_qparam_forward.py L49–87](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/propagate_qparam_forward.py#L49-L87) | Neg, Clamp, MaxPool의 입력 기반 fallback | **기본 정책.** 하류 요청이 입력 기반 산술 domain을 덮지 않도록 한다 | 산술 domain 정책 |
| `InsertQuantizeOnDtypeMismatch` · [insert_quantize_on_dtype_mismatch.py L123–155](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/insert_quantize_on_dtype_mismatch.py#L123-L155), [insert_quantize_on_dtype_mismatch.py L285–325](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/insert_quantize_on_dtype_mismatch.py#L285-L325) | 산술 연산의 native output 정책 | 대상 연산 계약에 따라 **필수** | 산술 lowering |
| `MoveAffineQuantizeBeforeLayout` · [move_affine_quantize_before_layout.py L121–205](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/move_affine_quantize_before_layout.py#L121-L205) | 기존 INT16 변환을 MX layout 앞으로 이동 | 일부 MX 그래프에서는 **지원에 필수** | Pre-fold 정책 |
| `validate_transport_domains` · [transport_domains.py L460–516](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/transport_domains.py#L460-L516) | 최종 storage 및 Q metadata 확인 | **필수 검증.** 앞선 의미 보존 증명을 대체할 수 없다 | 독립 최종 validator |

`node_copy`, Q 이동, Q 제거처럼 같은 모양의 코드도 수행 목적에 따라 책임이 달라진다. 특정 변환을 생략했을 때 유효한 실행 경로가 사라지는지가 핵심 판단 기준이다.

### 3.4 최종 validator의 실제 검증 범위

| 현재 확인할 수 있는 조건 | 추가 증거가 필요한 조건 |
|---|---|
| Qparam 구조, 양의 유한한 scale, zero point 범위 | 이미 제거한 quantizer의 반올림 의미 |
| Transport 입력·결과의 domain 정합성 | Raw 소비자가 이전과 같은 값을 받는지 |
| Concat 각 입력의 domain 일치 | 공유로 인한 추가 반올림 |
| Per-channel 및 MX mapping의 유효성 | 후보 탐색 중 놓친 유효한 경로 |
| Affine constant의 실제 storage dtype | 상수의 정수 코드 자체가 올바른지 |
| Quantize 인자와 출력 qparam의 일치 | 일반 산술 연산 전체의 수치 의미 |
| Narrow range clipping 의무 표시 | 실제 NPU에서의 결과 |

`check_missing_qparam(strict=False)`는 qparam 존재 여부를 보고한다. 두 추가 반례 모두 구조 검증을 통과했다. 최종 validator와 별도로 원래 요청을 제거하기 전에 각 관측이 어떻게 충족되는지 검증해야 한다.

## 4. 기본 변환과 아키텍처 대안

### 4.1 경로 공유 없이 구성할 수 있는 기본 그래프

아래 기본 lowering은 정적 설계 분석이다. 실제 실행한 현재 PR의 결과는 별도로 표시했다. 검토 중 별도 baseline 구현이나 새 옵션을 만들지 않았다.

#### 사례 A · 확정 입력 뒤의 Reshape, Permute, Slice, Split

```text
x [U8 .5,128] → Reshape → Permute → Slice → SplitV
                                             ├─ output 0 → Q_A(.125)
                                             ├─ output 1 → Q_B(.25)
                                             └─ output 2 → raw
```

1. 코드 보존 연산은 입력 domain을 유지한다. Permutation으로 channel axis가 달라지면 명시적으로 mapping한다.
2. SplitV의 개별 결과는 해당 입력 domain을 유지한다.
3. 서로 다른 두 요청은 각 결과 이후에 변환한다. Raw 출력에는 원래 domain을 유지한다.

위 예에는 최대 두 개의 Q가 필요하다. Layout 체인 전체의 복제는 필요하지 않다. 여러 소비자가 동일한 요청을 하면 Q를 공유할 수 있다.

[op_split_with_sizes.py L59–72](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/serialize/operators/op_split_with_sizes.py#L59-L72)와 [op_split_with_sizes.py L93–142](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/serialize/operators/op_split_with_sizes.py#L93-L142)에 따라 사용하지 않는 출력도 포함해야 한다. 살아 있는 `getitem`만 검사하면 Circle의 모든 SplitV 출력 계약을 보장할 수 없다.

#### 사례 B · Mixed-domain Concat에 raw, 두 quantizer, float literal이 함께 있는 경우

```text
x = U8(.5,128)
y = U8(.25,128)
k = FLOAT32 [20,-20]
c = concat(x,y,k)
outputs = raw(c), FQ_I16(c,.125), FQ_U8(c,.5), k
```

I16(.125,0)은 x, y, k를 모두 정확히 저장할 수 있다. 독립적인 U8 요청은 원래 피연산자에서 직접 구성할 수 있다.

```text
x ─ Q_I16(.125) ─┐
y ─ Q_I16(.125) ─┼─ Concat_I16 ─ raw 및 동일 효과의 I16 출력
k ─ encode ±160 ─┘

x ───────────────┐
y ─ Q_U8(.5) ────┼─ Concat_U8 ─ U8 출력
k ─ encode ──────┘

k ───────────────────────────── 원본 FLOAT32 출력
```

I16 요청에 독립적인 실행 효과가 남으면 별도 경계를 유지한다. 최신 PR을 실험한 결과 `QUANTIZE` 3개, `CONCATENATION` 2개가 생성됐다. I16 raw 출력과 I16 요청은 정확했고 float 원본도 유지됐다. U8 요청은 전체 출력 514개 중 64개가 eager와 달랐다. .25 → .5 변환의 tie 정책과 연결되는 차이다.

**선택 가능한 최적화** · I16 결과를 U8로 한 번 변환해 두 번째 Concat을 줄일 수 있는지 검토할 수 있다. 동적 입력과 상수의 실제 인코딩까지 같다는 증명이 필요하다. 2.6절의 반례 때문에 저장 가능성만으로 이 이동을 승인하기 어렵다.

**상수를 ±.555로 바꾸는 경우** · 현재 후보인 .125와 .5 grid는 이 값을 정확히 보존하지 못한다. .03에서도 정확히 복원되지 않는다. Raw가 원래 실숫값을 요구한다면 이 후보 집합에서 거부하는 것이 타당하다. 명시적인 출력 domain이나 지원되는 표현 계약이 필요하다. 임의의 FP32 fallback 또는 새로운 손실성 requantization을 기본 해법으로 사용하지 않는다.

#### 사례 C · 중첩 Concat → Clamp와 서로 다른 반올림 요청

Concat 중간값을 저장할 수 있는 grid와 그 값에 대한 하류 Clamp의 실행 grid를 구분한다.

[test_transport_domain_export.py L382–405](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L382-L405)의 U8 .75 및 .375 입력은 I16 .125와 .1875 양쪽에서 정확히 표현할 수 있다. 그러나 Clamp bound .5625는 .1875에서만 정확하다. Concat에서 처음 발견한 무손실 후보만 유지하고 나머지 후보를 폐기하면 하류 Clamp의 유효한 경로를 놓친다.

[test_transport_domain_export.py L406–459](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L406-L459)는 안쪽 Concat의 무손실 증명을 다른 피연산자에 적용하면 안 된다는 음성 대조군이다. [test_transport_domain_export.py L471–509](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_transport_domain_export.py#L471-L509)에서는 U8 .125 grid가 20을 포화시키고 .5 grid가 .125를 잃는다. 허용된 두 grid를 사용할 때 양쪽 요청에는 원본에서 출발하는 독립 경로가 필요하다.

```text
원본 입력들
 ├─ 각 입력을 .125로 변환 → Concat(.125) → 필요한 후속 layout
 └─ 각 입력을 .5로 변환   → Concat(.5)   → 필요한 후속 layout
```

동일한 저장 grid를 쓰는 FQ와 Q가 서로 다른 Clamp bound 코드 ±19와 ±18을 요구할 때도 같은 원칙이 적용된다. 두 경로를 기본 계획에서 제공하고 관측 동등성이 증명될 때만 공유한다.

#### 사례 D · MXINT8 → Clamp → 직접 INT16 출력

```text
x [1,32] → MXINT8(axis=-1) → Clamp(±.625) → FQ_INT16(.125,0)
```

| 버전 | Export 및 구조 검증 |
|---|---|
| Base | 성공 |
| `44706bd` | 실패 |
| `18fb75d` | 성공 |

최신 head의 저장된 그래프는 다음과 같다.

```text
MXINT8(axis=1) → QUANTIZE[I16 .125] → MINIMUM(+5) → MAXIMUM(-5) → I16
```

직접적인 affine Q/DQ 요청이 유일하면 기존 출력 계약으로 Clamp 실행 domain을 정하는 정책이다. 이 지원 복구는 유지해야 한다.

Clamp의 raw 출력을 추가하면 실험 입력의 ±.0625가 문제가 된다. Raw는 이를 유지해야 하지만 .125 FQ는 0으로 만든다. Base는 두 출력을 모두 I16(.125)로 저장해 구조 검증에 성공했다. 이 표현으로는 raw 값을 유지할 수 없다. 최신 PR의 명시적 거부가 타당하다.

반면 **Clamp 이전의 MX 원본**을 별도 출력으로 유지하면 최신 head에서도 성공했다. 서로 다른 두 affine Q/DQ만 존재하는 MX Clamp는 독립적인 직접 변환 두 개로 지원할 여지가 있다. 현재의 미지원 정책과 raw 값 자체를 표현할 수 없는 경우를 구분해서 진단할 것을 권고한다.

근거 · [resolve_transport_domains.py L708–729](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L708-L729), [legalize_quantized_clamp.py L51–54](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L51-L54), [legalize_quantized_clamp.py L171–191](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/legalize_quantized_clamp.py#L171-L191), [test_legalize_mx_affine_domains_export.py L856–934](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_legalize_mx_affine_domains_export.py#L856-L934)

Reference Runtime은 MXINT8 tensor type `-7`의 value codec을 지원하지 않는다. 이 모델의 전체 수치 결과는 실측하지 못했다.

### 4.2 Legalization과 optimization을 별도 pass로 나누는 가설에 대한 반대 근거

유효한 기본 실행 경로를 먼저 확인해야 한다는 원칙에는 동의한다. 이를 실현하기 위해 FX 그래프를 완전히 생성한 뒤 별도의 pass에서만 최적화해야 한다는 주장에는 추가 근거가 필요하다.

**첫째, 일부 이동은 유효한 그래프를 만드는 전제다.** [test_move_affine_quantize_before_layout_export.py L208–254](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/test/quantization/passes/test_move_affine_quantize_before_layout_export.py#L208-L254)를 실행해 확인했다.

```text
MXINT8 [1,3,64] → Reshape [1,3,4,16] → Permute → INT16 Q/DQ
```

16개 단위의 head dimension이 기존 32개 MX block을 분할한다. `move_affine_quantize_before_layout=False`에서는 export가 실패했다. 활성화하면 기존 INT16 Q/DQ를 layout 앞으로 이동해 성공했다. O1 off/on 모두 동일했다. 저장한 그래프에서 INT16 suffix를 추출한 NATIVE와 FAKE_QUANTIZE 비교도 통과했다. 관련 구현은 [mx_qparam.py L67–94](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/mx_qparam.py#L67-L94)와 [move_affine_quantize_before_layout.py L121–205](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/move_affine_quantize_before_layout.py#L121-L205)다.

**둘째, 중첩 Concat에는 하류 정보가 필요하다.** .5625 Clamp 사례에서 상류에 두 무손실 저장 후보가 있어도 하류 실행에 적합한 후보는 하나다. 기본 legalization 단계에서도 요청 분석과 후보 전파가 필요하다.

**셋째, 원본 quantizer 정보가 먼저 사라질 수 있다.** FQ 분해, 초기 `ConstPropPass`, weight materialization, Q/DQ folding을 거친 정수 그래프만으로는 특정 Q가 존재했던 이유를 복구하기 어렵다. 같은 qparam도 FQ, standalone Q, narrow Q, resolver가 추가한 adapter, MX 경계에서 실행 의미가 다를 수 있다. C 역시 별도의 출처 정보 전달 수단이 필요하다.

### 4.3 대안 비교

| 평가 기준 | A. 현 구조 국소 수정 | B. 단일 resolver 내부 단계화 | C. 독립 legalization 후 optimization | D. PR 범위 축소 |
|---|---|---|---|---|
| 오류 원인 격리 | 낮음 | **높음** | 높음 | 축소 범위에 따라 다름 |
| 유효한 기본 경로 보장 | 현재와 유사 | 계획 검증으로 가능 | 실제 그래프로 검증 가능 | 지원 범위 내 가능 |
| 기존 모델 호환성 | 단기적으로 높음 | **높음** | 중간 | 기존 지원 제외 시 낮아짐 |
| 최적화 증명 실패 | Export 실패와 혼재 | 기본 계획 유지 | 기본 그래프 유지 | 해당 기능 거부 가능 |
| 중복 Q·Concat | 기존 수준 | 선택 후 한 번 생성 가능 | 중간 그래프에서 증가 가능 | 정책에 따라 다름 |
| 임시 tensor와 상수 메모리 | 현 수준 | 계획 정보 추가 | 실제 중복 생성 가능 | 범위 축소 시 감소 가능 |
| 원래 실행 의미 유지 | 부분적 | **계획 완료까지 보존 가능** | 별도 전달 필요 | 제외 기능에 의존 |
| 독립 테스트 | 제한적 | 계획 단위 및 저장 결과 검증 | 가장 명확한 pass별 검증 | 축소된 범위에서 용이 |
| 구현 및 이행 위험 | 낮음 | 중간 | 높음 | 중간 |
| 유지보수 | 예외 증가 가능성 | **가장 균형적** | 명확한 경계와 추가 상태 | 후속 통합 비용 |

**A · 국소 수정.** Unanchored 후보 수, 중첩 Concat 범위, tensor FQ 출처, literal rounding을 각각 고칠 수 있다. 변경량이 가장 작을 가능성이 높다. 다만 `_forward_known_domains()`가 추론하며 노드를 복제하고 변환을 삽입하고, `_infer_missing()`은 변경된 그래프를 다시 읽는다. 새 조합을 개별 예외로 흡수할 위험이 남는다.

**B · 단일 resolver 내부 단계화.** 기존 `TensorDomain`, `QuantParam`, mapping 규칙, serializer, arithmetic 및 constant 소유자와 최종 validator를 활용한다. 소비자별 관측, 후보 근거, 변환 계획을 추가한다. 추론 도중 변경된 `node.meta`, 미적용·적용 요청이 섞인 `desired`, 실제 복제 노드를 담은 `alternatives`, 제거된 Q/DQ를 추정하기 위한 임시 상태에 대한 의존을 줄일 수 있다. 계획을 선택한 뒤 실제 그래프를 한 번만 생성할 수 있다.

**C · 독립 legalization과 optimization.** C가 추가하는 보장은 실제로 생성한 기본 그래프의 독립 검증과 실행이다. 서로 다른 팀이 optimization pass를 확장하거나 최적화 전후의 저장된 Circle을 비교하는 데 유리하다. 반면 Q/DQ 출처와 raw 관측, 변환 위치 제약, MX 제한을 pass 간에 유지해야 한다. 중복 Concat과 상수까지 먼저 생성하면 변환 중 메모리 비용이 증가할 수 있다. 현재 측정 근거로는 추가 비용과 이행 위험을 정당화하기 어렵다.

**D · 범위 축소.** 신규 MX 다중 affine Clamp, 범용 경로 비용 최적화, 광범위한 산술 범위 분석과 전역 Q 이동은 후속으로 분리할 수 있다. 기존 입력 계약, 직접 MX 출력, 순차 반올림, narrow clipping, protected embedding, 지원하던 Concat까지 제외하면 중앙화된 그래프의 계약이 불완전해진다.

### 4.4 추천안의 가장 강한 반론과 판단 변경 조건

B의 위험은 함수를 몇 개 더 나누고도 같은 상태 의존성이 남는 것이다. 현재도 `_requests`, `_infer_missing`, `_forward_known_domains`, `_lower`가 존재하지만 서로 변경한 그래프와 metadata에 의존한다.

B의 승인 조건은 다음과 같다.

1. 분석 중 원본 그래프와 `node.meta`를 변경하지 않는다.
2. 선택적 공유를 적용하기 전의 기본 계획을 별도로 검증할 수 있다.
3. 테스트에서 공유하지 않은 계획을 실제 그래프로 생성할 수 있다.
4. 최적화 증명 실패가 기본 계획을 무효화하지 않는다.
5. 원본 요청을 제거하기 전에 모든 관측이 어떻게 충족됐는지 확인한다.

계획만으로 실제 FX 그래프의 의미를 검증하기 어렵거나, 최적화가 반복적으로 기본 계획의 불변조건을 깨뜨리면 C를 선택하는 편이 낫다. 독립적인 그래프 생성 비용이 충분히 작다는 측정 결과나 최적화 전후 분리로 기존 회귀가 체계적으로 검출된다는 실험 결과도 C로 판단을 바꿀 근거가 된다.


## 5. 권장 아키텍처와 실행 계획

### 5.1 목표 구조

```text
기존 ExportedProgram / Q-DQ / weight / constant
                       │
                       ▼
        ① 사실 및 요청 수집
           - 확정된 저장 domain
           - quantizer 실행 효과
           - raw 및 정수 소비자
           - 실제 상수와 도달 범위
                       │
                       ▼
        ② 기본 legalization 계획
           - source anchor 및 ABI 확정
           - transport mapping
           - 소비자별 변환 및 필수 분기
           - 미지원 조건 판정
                       │
                       ▼
              기본 계획 검증
                       │
                       ▼
        ③ 선택적인 계획 최적화
           - 동등한 경로 공유
           - 중복 Q 제거
           - 안전한 변환 위치 선택
           - 증명 실패 시 기본 계획 유지
                       │
                       ▼
        ④ FX 그래프 생성
           - 복제, 변환 삽입, 상수 생성
           - Q/DQ lowering
           - signature 및 metadata 갱신
                       │
                       ▼
        기존 arithmetic / bias / constant 처리
                       │
                       ▼
        필요 시 갱신 및 최종 storage 검증
                       │
                       ▼
               Circle 직렬화 및 O1
```

공개 API, checkpoint format, observer lifecycle은 유지한다. 기존 ExportedProgram을 사용하고 resolver 내부에 작은 불변 데이터와 소비자별 계획을 둔다. 새로운 범용 compiler IR까지 도입할 이유는 없다.

### 5.2 구분해야 할 정보

| 정보 | 의미 | 예시 |
|---|---|---|
| Storage domain | 실제 tensor의 정수 해석 | I16(.03,0) |
| Quantizer effect | 원래 요청이 수행할 연산 | FQ 역수 정밀도, Q 반올림, clipping |
| Reachable values | 실제 입력이 생성할 수 있는 값의 보수적 범위 | [-64,63.5] |
| Observation | 소비자가 확인하는 결과 | Raw, 정수 코드, DQ 복원값 |
| Assignment | 선택한 저장 domain과 선택 근거 | 직접 anchor, transport mapping, fallback |
| Conversion plan | 어느 연결에서 어떤 변환이 필요한가 | 입력별 Q, 독립 Clamp, 상수 인코딩 |

현재 `TensorDomain`은 첫 항목의 기반으로 적절하다. `QuantizationRequest.effect`도 이미 존재한다. 그러나 [resolve_transport_domains.py L224–234](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L224-L234)와 [resolve_transport_domains.py L270–296](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L270-L296)에서 구성하는 일반적인 effect tuple은 경로 동등성 판단의 중심 자료로 사용되지 않는다. 실제 판단은 별도의 `preserve_clipping`, `from_fake_quantize`, route key, node metadata에 분산돼 있다. 이를 하나의 명확한 실행 의미 계약으로 정리할 필요가 있다.

### 5.3 머지 전 필수 작업

#### 단계 1 · 수치 계약 및 회귀 테스트 고정

| 테스트 | 요구 결과 |
|---|---|
| 동일 .125 FQ + 명시적 Q/DQ, 입력 미확정 | 기존 I16 입력 계약으로 성공 |
| 위 사례의 Reshape 변형 | 동일한 domain 판단 |
| 실제로 다른 unanchored 요청 | 기존 충돌 진단 유지 |
| 중첩 Concat의 -70 및 -70.0625 | 동일한 의미와 외부 계약으로 성공 |
| 접근 가능한 비표현 bound 대조군 | 근거 없는 raw 보존 판정 금지 |
| Scalar 및 tensor FQ의 ±.555 | 동일한 원본 의미에 동일한 bound 인코딩 적용 |
| 연속 Clamp 공유 반례 | 단독·공유 A/B 결과 및 원본 기대값 확인 |
| 동일 literal과 동적 입력에 대한 standalone Q | 채택한 rounding 계약과 일관된 결과 |
| MX 직접 INT16 Clamp | 기존 지원 유지 |
| MX Clamp의 raw sibling | 근거 없는 domain 할당 거부 유지 |

정수 코드 한 단계 차이를 일괄 허용하면 이번 사례를 놓친다. 정수 코드는 직접 비교하고 실수 복원값의 허용 오차는 연산별로 근거를 둔다.

#### 단계 2 · 요청 수집을 읽기 전용 분석으로 전환

- **유지** · `TensorDomain`, `same_domain`, `transport_inputs`, `map_transport_domain`, 기존 MX mapping helpers, `validate_quantize`.
- **수정** · `DecomposeFakeQuantize`, `DecomposeFakeQuantizeTensorQParams`, `_requests`, `QuantizationRequest`, `_residual_uses`, `ResolveTransportDomains.call`의 anchor 수집 부분.
- **이동** · `_requests()`의 clipping flag 기록과 `call()`의 실제 `_assign()`을 계획 적용 단계로 옮긴다. 분석 중에는 결과를 별도 자료에만 기록한다.

검증 기준은 분석 전후의 그래프 구조, 입력과 출력 signature, qparam metadata, 상수 binding이 동일한 것이다.

#### 단계 3 · 기본 계획과 공유 선택 분리

| 현재 함수 | 권장 변경 |
|---|---|
| `_forward_known_domains` | 알려진 domain의 전파와 산술 fallback 계산을 유지하고 실제 FX 변경을 제거 |
| `_infer_missing.propose` | 호환 가능한 저장 후보 수집과 관측별 실행 효과 수집을 분리 |
| `_concat_storage_domains` | 후보의 적합성 증명과 후보 선택을 분리 |
| `_route_clamp` | 소비자별 가능한 실행 경로 계산과 공유 조합 선택을 분리 |
| `_route_grids` | 필수 경로 분기 판단을 기본 계획에 두고 `variants` 재사용을 선택 단계로 이동 |
| `_bare_request` | 즉시 전체 사용자 교체를 제거하고 변경할 연결을 계획에 기록 |
| `_lower` | 계획 검증 이후에만 실행 |

| 실패 유형 | 처리 |
|---|---|
| 허용된 정책과 domain으로 올바른 기본 경로를 구성할 수 없음 | 관측, source, domain, 미지원 이유를 포함해 export 거부 |
| 기본 경로가 있으나 공유 또는 이동의 동등성을 증명하지 못함 | 기본 경로 사용 |

현재 `_route_clamp()`의 `need_raw`, `remaining`, `eligible`, `best`는 실행 가능성과 최적화 선택을 밀접하게 결합한다. 이 부분을 먼저 분리한다. `best`의 covered 수 최대화는 기본 계획 검증 뒤에 수행한다.

#### 단계 4 · 제한적인 도달 범위와 Clamp 의미 보존

- Affine 입력의 전체 코드 범위와 실제 constant 값 또는 범위를 보존한다.
- Layout 및 split에는 보수적인 범위를 전달한다.
- Concat에서는 각 피연산자의 범위를 합치고 무손실 증명은 피연산자별로 확인한다.
- 정적으로 알려진 Clamp의 출력 범위와 경계값을 기록한다.
- 명시적 quantization boundary에서 정보의 유효성을 다시 판단한다.

`can_represent_domain()`의 전체 코드 검사는 충분조건으로 유지한다. 전체 domain이 표현되지 않을 때 해당 노드의 실제 값에 대한 더 좁은 증거가 있는지 확인한다.

연속 Clamp 반례에는 앞선 clipping endpoint가 이후의 내부 tie가 될 수 있다는 사실도 필요하다. 제한적인 정적 Clamp 합성이나 endpoint 전달로 해결할 수 있는지 먼저 검증한다.

#### 단계 5 · 그래프 생성과 재실행 안정화

`_insert_conversion`, `_concat`의 실제 변환 삽입, Clamp 및 layout의 `node_copy`, `_bare_request`의 연결 교체, `_lower`를 계획 적용 단계로 모은다. 기존 `LegalizeQuantizedClamp`, `RemoveWeightDequantOp`, `QParamSafeConstPropPass`, `InsertQuantizeOnDtypeMismatch`는 각 전문 책임을 유지한다.

상수 인코딩 시 원래 quantizer effect와 backend 변환 중 어떤 의미를 평가할지 정한다. [const_prop_pass.py L211–258](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/passes/const_prop_pass.py#L211-L258)의 quantized tensor cache key는 연산과 입력 storage, scale, zero point, range 등을 고려한다. 실행 의미를 새로 구분하면 캐시 공유 조건도 함께 검토해야 한다.

재실행 안정화 순서는 다음과 같다.

1. 현재 최종 resolver refresh와 signature replacement hook을 유지한다.
2. 늦은 변경 이후 재계획이 필요한 범위를 명확히 한다.
3. 기존 marker가 제거된 뒤에도 남은 clipping과 실행 효과를 확인할 수 있도록 한다.
4. 동일 resolver 재실행과 새 인스턴스에 의한 재검증을 구분해 테스트한다.
5. 마지막 refresh에서 새로운 변환이 생기면 미완료 후속 처리가 없는지 확인한다.

현재 `call()`은 `str(graph)`와 qparam 등 스냅샷의 차이로 수정 여부를 판단한다. [resolve_transport_domains.py L369–378](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L369-L378)과 [resolve_transport_domains.py L543–553](https://github.com/Samsung/TICO/blob/18fb75d3f3d4920471c080d11cc7bcce4b65d23d/tico/quantization/passes/resolve_transport_domains.py#L543-L553)에서 확인할 수 있다. 장기적으로는 그래프 생성 단계가 변경을 직접 보고하게 하고, 그 보고로 기존 restart 동작을 재현하는지 검증한 후 중복 스냅샷과 임시 상태를 삭제한다.

### 5.4 후속 PR로 넘길 항목

- 범용 interval 분석 또는 abstract interpretation 프레임워크
- 전역 경로 탐색과 최소 QUANTIZE 개수의 수학적 최적화
- MXINT8 다중 affine Clamp 지원 확장
- 모든 PyTorch quantizer의 bit-exact Circle 에뮬레이션
- 실제 backend별 rounding 모사
- 별도의 공개 resolver 최적화 플래그
- 대규모 모델의 메모리 및 지연시간 최적화

이번 PR에서는 지원할 연산과 수치 정책을 명확히 정의하고 선택적 공유가 기존 의미를 바꾸지 않는다는 증거를 확보하는 데 집중한다.

### 5.5 머지 종료 조건

다음 조건이 충족되면 추가적인 범용화를 기다리지 않고 머지할 수 있다. 아래 항목은 개발팀을 위한 권고 승인 기준이며 이번 리뷰에서 수정 완료한 항목을 뜻하지 않는다.

- [ ] 최초 Reshape 사례에서 두 선언 순서와 O1 off/on의 정확한 NATIVE 코드를 보존한다.
- [ ] 동일 grid 요청과 도달하지 않는 Clamp bound가 기존 유효한 입출력 계약으로 성공한다.
- [ ] 단독과 공유 계약이 같을 때 코드 및 복원값을 대조한다. 연속 Clamp 반례를 포함한다.
- [ ] Scalar FQ, tensor FQ, standalone Q, narrow INT16, 상수 평가의 실행 의미가 일관되게 전달된다.
- [ ] 공유 증명이 실패해도 유효한 기본 계획을 유지하는 성질을 테스트한다.
- [ ] Protected embedding, MX layout, bias, split, 순차 requantization, staged export 계약을 유지한다.
- [ ] O1, bytes/file API, resolver 재실행에서 구조와 수치를 각각 검증한다.
- [ ] Reference rounding과 실제 NPU 동작의 차이, 원래 Q의 반올림 보존 범위를 문서화한다.

### 5.6 이후 기능 추가 시 유지보수 판단 기준

새 기능을 추가할 때 다음 질문을 사용한다.

- 새 transport 연산은 기존 storage mapping 규칙을 추가하는 것으로 지원되는가?
- 새 quantizer의 실행 의미를 request 정보 확장으로 표현할 수 있는가?
- 새로운 공유 규칙을 꺼도 기본 그래프는 생성되는가?
- 독립적인 사용자의 방문 순서를 바꿔도 결과가 같은가?
- 새 기능이 무관한 연산의 예외 분기를 늘리는가?
- 기존 외부 입력과 출력의 계약을 바꾸지 않고 지원할 수 있는가?

**새 quantizer 하나를 추가하기 위해 Concat, Clamp, layout, constant propagation의 조건문을 동시에 수정해야 한다면 책임 경계를 다시 검토한다.**

## 6. 검증 범위

### 6.1 검토한 소스

| 항목 | SHA |
|---|---|
| 세션 시작 시 로컬 HEAD | `2d60d4cd379ba1b78d945d9b91b511043b3e720e` |
| Samsung/TICO PR #1188 검토 시점 head | [`18fb75d3f3d4920471c080d11cc7bcce4b65d23d`](https://github.com/Samsung/TICO/commit/18fb75d3f3d4920471c080d11cc7bcce4b65d23d) |
| 포크 `mhs4670go/TICO`의 `quantization/transport-domain-resolution` | `18fb75d3f3d4920471c080d11cc7bcce4b65d23d` |
| 직전 비교 커밋 | [`44706bd7b861de06eb6645f1d1b1680df4991b1a`](https://github.com/Samsung/TICO/commit/44706bd7b861de06eb6645f1d1b1680df4991b1a) |
| 검토 시점 Samsung/TICO main 및 실제 merge base | [`5be29a73c85465806c9d082dd4b39001bda7ca36`](https://github.com/Samsung/TICO/commit/5be29a73c85465806c9d082dd4b39001bda7ca36) |

로컬 checkout에 PR 커밋이 없어 별도의 임시 Git 저장소와 세 개의 archive를 사용했다. 원격 PR head는 검토 종료 직전에도 다시 확인했다.

| 비교 | 파일 | 추가 | 삭제 |
|---|---:|---:|---:|
| [Merge base → PR head](https://github.com/Samsung/TICO/compare/5be29a73c85465806c9d082dd4b39001bda7ca36...18fb75d3f3d4920471c080d11cc7bcce4b65d23d) | 47 | 6,805 | 1,619 |
| [직전 → 최신](https://github.com/Samsung/TICO/compare/44706bd7b861de06eb6645f1d1b1680df4991b1a...18fb75d3f3d4920471c080d11cc7bcce4b65d23d) | 9 | 527 | 103 |

직전 대비 변경은 중첩 Concat 후보 전달, scalar FQ 출처 구분, Clamp 실행 경로 선택, MX Clamp 지원에 집중돼 있었다.

### 6.2 실행 환경과 테스트

- Python 3.12.14, PyTorch 2.13.0+cpu, CPU 실행
- 기존 TICO 가상환경 사용. 각 SHA의 archive를 `PYTHONPATH`로 지정
- `PYTHONDONTWRITEBYTECODE=1`, `OMP_NUM_THREADS=1`로 주요 테스트 실행

**기존 테스트 총 408개 통과.** 일부 테스트에서 기존 QuantCheck 경고와 PyTorch 경고가 출력됐다.

| 그룹 | 결과 | 실행 시간 |
|---|---:|---:|
| Quantization passes | 366개 통과 | 193.916초 |
| FQ 분해와 SDPA serializer | 31개 통과 | 10.397초 |
| Gemma4 및 Qwen-VL 관련 wrapper | 11개 통과 | 35.628초 |

```bash
python -m unittest discover -s test/quantization/passes -t . -v

python -m unittest -v \
  test.unit_test.passes.test_decompose_fake_quantize \
  test.unit_test.passes.test_decompose_fake_quantize_tensor_qparam \
  test.unit_test.serialize.operator.test_op_sdpa

HF_HUB_OFFLINE=1 python -m unittest -v \
  test.quantization.wrapq.wrappers.gemma4.test_text_decoder_ple_export_boundary \
  test.quantization.wrapq.wrappers.qwen_vl.test_mx_text_export \
  test.quantization.wrapq.wrappers.qwen_vl.test_vision_mx_export
```

MX layout regrouping의 기존 export 테스트도 별도로 직접 실행해 통과를 확인했다. 이 테스트는 366개에 포함돼 있어 중복 합산하지 않았다.

**리뷰용 임시 진단 실행 기록**

아래는 각 archive 루트에서 실행한 진단 스크립트다. `audit.py`는 사용자 첨부 문서의 부록이다. 나머지는 리뷰 중 별도 임시 경로에 구성한 실험이며 저장소의 테스트 명령에 포함되지 않는다.

| 실행 명령 | 목적 |
|---|---|
| `python ../audit.py` | 첨부 부록 전체를 세 SHA에서 실행 |
| `python ../original.py` | 최초 Reshape 순서 문제의 NATIVE 재현 |
| `python ../numeric.py` | 원본 FX, FQ 분해 직후, ATen, Circle 수치 비교 |
| `python ../extra.py` | 전체 U8 코드, raw Clamp, 중첩 Concat, literal 대조군 |
| `python ../trace.py` | Resolver 호출 및 Clamp 후보 선택 관찰 |
| `python ../duality.py` | 단일 Q의 동적 입력과 상수 인코딩 차이 |
| `python ../chain.py` | 연속 Clamp의 단독·공유 결과 및 선언 순서 비교 |
| `python ../prefix.py` | 저장된 QUANTIZE 추출 후 NATIVE 코드 비교 |
| `python ../mx_audit.py` | MX 직접 출력 및 raw sibling의 세 버전 비교 |

### 6.3 미검증 범위

- 실제 NPU 컴파일 및 실행
- MXINT8 전체 그래프의 Reference Runtime 수치 실행
- 정수 MINIMUM/MAXIMUM을 포함하는 전체 그래프의 NATIVE 실행
- 이전 세션의 외부 테스트 86개
- 전체 non-model 테스트와 실제 pretrained 모델
- 다른 PyTorch 버전에서의 동일한 수치 동작
- 대안 B와 C 구현의 실제 성능 및 최대 메모리 비교

기본 legalization 경로와 아키텍처 비용 비교는 코드 분석 및 현재 구현의 실험에 근거한 설계 판단이다. 대안 구현은 작성하지 않았다. 검토 대상 저장소의 소스, 테스트, 문서, 설정은 변경하지 않았고 종료 시 로컬 working tree가 깨끗함을 확인했다.

---

**최종 권고** · PR #1188의 중앙화 방향을 유지하되, 단일 resolver 안에서 소비자별 기본 변환의 성립 여부를 먼저 결정하도록 구조를 변경한 후 머지한다. 수치 보존에 필요한 분기 복제와 변환 이동은 기본 계획에 포함하고, 동등한 경로의 재사용과 중복 연산 제거는 독립적으로 검증한다.
