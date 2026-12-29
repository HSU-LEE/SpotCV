# 함께 만들기

```bash
git clone https://github.com/HSU-LEE/SpotCV
```

```bash
cd SpotCV && python -m pip install -e ".[dev]"
```

```bash
python -m pytest -n auto
```

## 지킬 것
- 실행에 필요한 것은 numpy와 OpenCV뿐이에요. 다른 의존성은 더하지 않아요.
- Python 3.9, OpenCV 4.7부터 5.x까지 모두 돌아야 해요. CI가 양쪽을 시험해요.
- 놓치는 것보다 **잘못 알아보는 것**이 더 나빠요. 확실하지 않으면 답하지 않아요.
- 기능에는 시험이, 고친 버그에는 그 버그를 잡는 시험이 있어야 해요.
- 인식 성능을 건드리면 `benchmarks/`의 앞뒤 숫자를 함께 적어 주세요. **그린 그림과 실제 사진 둘 다** 재요. 그린 그림에서만 좋아지는 일이 흔해요.
- 문서의 파이썬 코드는 시험에서 정말로 실행돼요. docstring을 고쳤으면 `python docs/build_api.py`를 돌려 주세요.

## 구조
| 자리 | 있는 것 |
|---|---|
| `spotcv/types.py`, `results.py`, `registry.py` | 모두가 지키는 약속: `Detection`, `Results`, `Detector` |
| `spotcv/recognize/` | 등록한 물건 찾기. `segment`(오려 내기) → `texture`·`contour`(두 엔진) → `recognizer`(합치기) |
| `spotcv/detectors/` | 등록 없이 찾는 인식기. 파일 하나에 하나씩 |
| `benchmarks/` | 정확도와 속도 재기 |
| `examples/`, `docs/` | 예제와 문서 |

새 인식기를 만드는 방법은 [플러그인 안내](docs/plugins.md)에 있어요.
