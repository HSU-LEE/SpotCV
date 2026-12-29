# 터미널에서 쓰기

코드를 쓰지 않고도 찾고, 등록하고, 저장할 수 있어요. 설치하면 `spotcv` 명령이 생겨요. `python -m spotcv`도 같아요.

| 명령 | 하는 일 |
|---|---|
| `spotcv list` | 쓸 수 있는 인식기 이름 |
| `spotcv list 이름` | 그 인식기의 설명, 옵션과 기본값 |
| `spotcv detect SOURCE...` | 등록 없이 찾기 |
| `spotcv learn STORE LABEL PHOTO...` | 물건 등록하기 |
| `spotcv find STORE SOURCE...` | 등록한 물건 찾기 |
| `spotcv forget STORE LABEL` | 등록 지우기 |

`SOURCE`는 사진, 폴더, `"shots/*.jpg"`, 영상 파일, `rtsp://` 주소, 카메라 번호, `picamera2`예요. 명령마다 `--help`가 있어요.

## 등록 없이 찾기

```console
$ spotcv detect shapes.jpg --with shape
shapes.jpg: 9개
  triangle  0.99  중심 (480, 135)  크기 145x138  각도 70
  star  0.99  중심 (180, 585)  크기 162x165  각도 42
  ...
```

`--with`를 안 주면 색, 도형, 코드, 마커를 찾아요. 옵션은 `--option 이름.키=값`으로 주고, 여러 번 써도 돼요. 쓸 수 있는 키와 기본값은 `spotcv list color`처럼 보면 돼요. 파이썬에서 인식기를 만들 때 쓰는 이름 그대로예요([등록 없이 찾기 API](../api/detectors.md)).

```console
$ spotcv detect desk.jpg --with color,shape --option color.colors=red,blue --option shape.min_area=500
$ spotcv detect desk.jpg --with motion --option motion.background=empty.jpg
$ spotcv detect desk.jpg --with template --option template.template=mug.png
```

- `motion`은 영상에서 쓰거나, 위처럼 빈 자리 사진(`background`)을 주세요. 사진 한 장만으로는 찾을 것이 없어요.
- `list`에 보이는 `object`는 등록한 물건을 찾는 인식기예요. 등록 폴더가 필요해서 `detect`가 아니라 `find`로 써요.

## 등록하고 찾기

```console
$ spotcv learn things 차상자 product.jpg
차상자: 사진 1장으로 등록했어요 (things)
$ spotcv learn things 머그 desk.jpg --box 492,77,193,151
머그: 사진 1장으로 등록했어요 (things)
$ spotcv find things shelf.jpg --save out
```

- 이미 있는 이름이면 사진을 더해요. `PHOTO`에는 폴더를 줘도 돼요.
- `--box 왼쪽,위,너비,높이`는 물건의 자리예요. 사진이 여러 장이면 사진 차례대로 여러 번 쓰세요.
- `--background 빈자리.jpg`는 물건을 치운 같은 자리의 사진이에요.
- 등록 폴더는 파이썬의 `Recognizer.save()`와 같은 형식이라 서로 오갈 수 있어요.

## 결과를 보는 방법

| 옵션 | 하는 일 |
|---|---|
| `--save 폴더` | 결과를 그린 그림을 저장해요. 사진은 원래 이름으로, 영상은 `000001.jpg`부터 번호로요. 원래 사진이 있는 폴더에는 저장하지 않아요 |
| `--json` | 화면마다 JSON 한 줄. 다른 프로그램에 넘길 때 써요 |
| `--show` | 창으로 보여 줘요. `q`나 Esc로 끝내요 |
| `--track` | 영상에서 같은 것에 같은 번호를 붙여요. 두 번 이어서 본 것부터 나와요 |

```console
$ spotcv find things 0 --track --show
$ spotcv find things video.mp4 --track --json > result.jsonl
$ spotcv detect shots/ --with code --json | jq -r '.detections[].data.text'
```

JSON 한 줄은 `{"source": "이름", "detections": [...]}`이고, 안의 값은 [결과 다루기](results.md)의 저장 형식과 같아요. `--track`이면 화면의 시각 `time`(초)이 `source` 옆에 있고, 찾은 것마다 번호 `id`, 속도 `velocity`(1초에 px, `[x, y]`. 아래쪽이 +), 멈춰 있는지 `steady`가 있어요. 오류와 주의는 stderr로 나오니 JSON에 섞이지 않아요.

```json
{"source": "video.mp4#13", "time": 0.48, "detections": [{"label": "컵", "id": 1, "velocity": [84.2, -3.1], "steady": false, ...}]}
```

`time`은 영상이면 영상 안의 위치예요. 카메라면 컴퓨터를 켠 뒤로 가는 시계라서 두 화면의 차이만 뜻이 있어요.

## 끝낼 때의 값

| 값 | 뜻 |
|---|---|
| 0 | 됐어요. 아무것도 못 찾은 것도 0이에요 |
| 1 | 오류. 없는 파일, 열리지 않는 카메라 등. 이유는 stderr에 있어요 |
| 2 | 명령을 잘못 썼어요 |
| 130 | Ctrl-C로 멈췄어요 |

## 파이썬에서 부르기

```python
import spotcv
from spotcv import datasets
from spotcv.cli import main

spotcv.write("shapes.jpg", datasets.load("shapes").image)
code = main(["detect", "shapes.jpg", "--with", "shape", "--save", "out"])
print(code)         # 0
```

## 안 되는 것

- 추적 결과를 영상 파일로 묶어 주지는 않아요.
- 사진 폴더를 `--track`으로 이을 때는 한 장에 0.1초로 쳐요. 다른 간격이면 파이썬에서 [`open_source(..., fps=)`](video-tracking.md#clock)를 쓰세요.
- 세기와 구역 재기는 파이썬에서만 돼요. [세고 재기](analytics.md)를 보세요.
