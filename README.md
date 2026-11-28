# Rumor Verification Agent

클라우드AI프로그래밍 기말 프로젝트입니다. LangChain · LangGraph 멀티에이전트와 RAG로 구성하며, 채팅은 외부 LLM, 임베딩은 Gemini를 쓰는 하이브리드 구성입니다.

단톡방·SNS로 퍼지는 뉴스·루머를 텍스트 또는 캡처 이미지로 받아 검증 가능한 주장을 뽑고, 검사·변호 양측의 전속 리서처가 각자 관점(반박·지지)으로 근거를 수집한 뒤 검사 → 변호 반박 → 검사 재반박의 3턴 적대 토론과 판사의 자가 반박 루프를 거쳐 신뢰도 등급·근거 사슬·토론 전문·조작 기법 태그·반론 카드를 돌려주는 코치형 에이전트입니다.

단정적 라벨만 내놓는 분류기가 아니라 왜 헷갈리게 만드는지와 어떻게 반박할지까지 알려주어 사용자의 미디어 리터러시를 키우는 것을 목표로 합니다.

![실제 Examiner 웹 앱에서 검증 예시를 입력한 화면](docs/images/examiner-input.jpg)

*실행 중인 웹 앱에서 예시 텍스트를 입력한 화면입니다.*

## 기술 스택

| 영역 | 기술 | 역할 |
|---|---|---|
| 웹·API | HTML, CSS, JavaScript, FastAPI | 텍스트·이미지 입력과 판정·토론 화면 |
| 에이전트 | LangGraph, LangChain, Pydantic | 역할별 노드, 재검색 분기, 판정과 결과 구조화 |
| 검색 | Gemini 임베딩, ChromaDB | 출처가 구분된 번들 증거·기법 검색 |
| 배포 | Uvicorn, Docker, Render | 로컬 실행과 웹 서비스 구성 |

---

## 1. 워크플로우 (LangGraph StateGraph)

```mermaid
flowchart TD
    START([START]) --> EX[extract_claims<br/>주장 추출]
    EX --> RE[retrieve_evidence<br/>양측 전속 리서처 RAG]
    EX --> TT[tag_techniques<br/>조작 기법 태깅 RAG · 병렬]
    RE --> AD[adversarial_debate<br/>검사 → 변호 → 검사 3턴]
    RE -->|재검색 신규 증거 없음| SY
    AD --> JU[judge<br/>판사 + 자가 반박]
    JU -->|증거 부족| RE
    JU -->|통과| SY[synthesize<br/>최종 리포트]
    TT --> SY
    SY --> END([END])
```

- 6개 노드: `extract_claims → retrieve_evidence → adversarial_debate → judge → (루프 or) synthesize`, 그리고 `tag_techniques`는 병렬 분기.
- 멀티모달 입력: 텍스트뿐 아니라 카톡 캡처·SNS 짤 같은 이미지를 첨부하면 비전 LLM이 이미지 속 텍스트·맥락에서 주장을 직접 추출합니다(텍스트 경로는 무변경).
- 양측 전속 리서처: `retrieve_evidence`가 주장당 반박 관점·지지 관점 2개 쿼리로 검색해 스니펫에 스탠스(`prosecution`/`defense`/`both`)를 태깅합니다. 검사와 변호는 각자 자기 리서처가 모은 증거 풀만 인용합니다(기존 토론형 팩트체커는 증거를 양측 공유).
- 3턴 적대 토론: 검사 발언, 변호가 검사 논거를 읽고 반박, 검사 재반박 순서로 진행합니다. 토론 전문이 `debate_transcript`로 누적되어 웹 UI 대화창(검사·변호 채팅 버블)에 표시됩니다. 관련 코퍼스 증거가 0건인 주장(범위 밖 주제)은 일반 상식 토론으로 전환됩니다. 인용 없이 상식 수준 논거만 펴고(수치·출처 날조 금지), 모드 전환이 대화창에 안내됩니다.
- 멀티에이전트: 검사, 변호, 판사, 기법 태거, 반론 작성(코치)을 한 LLM에 역할별 시스템 프롬프트로 구현합니다.
- 자가 반박 루프: 판사가 증거 부족이라 판단하면 `retrieve_evidence`로 되돌아가며(이때 「추가 증거 수집 지시」 시스템 턴이 대화창에 표시됨), 4가지 핵심 종료 조건(최대 루프·판사 만족·신규 증거 없음·신뢰도 수렴)으로 무한루프·진동을 막습니다. 재검색에서 신규 증거가 0건이면 토론·판사를 다시 돌리지 않고 직전 판정으로 바로 합성합니다(재검색 쿼리는 주장 텍스트만의 함수라 결과가 동일하므로 호출 낭비를 차단).

## 2. 안전 설계 (환각·오판 방지)

- 검색 관련성 임계값은 코퍼스 실측으로 보정했습니다(주제 일치 0.717 이상, 무관 0.676 이하로 분리해 기본값 0.70). 코퍼스 밖 주장에는 무관 스니펫이 증거로 흘러들지 않고 「관련 증거 0건 → 일반 상식 토론 전환(인용 없음, 단정 판정 신뢰도 상한 0.85)」으로 정직하게 처리됩니다.
- 검사·변호는 실제 회수된 스니펫만 인용하도록 프롬프트로 강제하고, 코드 레벨에서 지어낸 인용 id를 제거합니다(이중 방어). 판사 판정도 같은 가드를 거치며, 인용 전부가 지어낸 id인 단정 판정은 「불충분」으로 강등됩니다.
- 각 증거에는 매칭도(주장-증거 유사도)와 작성시점이 표기되어 판사·토론자가 턱걸이 매칭과 오래된 근거를 구분합니다.
- 판사는 출처 없는·신뢰도 낮은 주장을 감점하고, 「불충분(판단 불가)」를 정식 결론으로 허용합니다(프롬프트 유도와 함께 「증거 부재는 거짓의 증거가 아니다」 규칙 적용). 코퍼스 인용 없이 일반 상식만으로 내린 단정 판정은 신뢰도 상한 0.85가 적용되고 결과에 「일반 상식 기반」으로 표기됩니다.
- 출력은 단정 라벨이 아니라 5단계 신뢰도 등급(사실, 대체로 사실, 불충분, 대체로 거짓, 거짓·오도)입니다. 주장별 판정이 참·거짓으로 엇갈리면 종합 등급은 평균으로 뭉개지 않고 「혼재(일부 사실·일부 거짓)」로 분리해 표시합니다.
- 최종 리포트의 핵심 수치(종합 등급·근거 출처)는 Python에서 결정론적으로 계산하고, LLM은 자연어 반론 카드만 작성합니다.

---

## 3. 설치 (조교/채점자 안내)

요구사항: Python 3.12 권장(3.11~3.13), 인터넷 연결, 그리고 키 2개가 필요합니다. 채팅용 외부 LLM API 키(`LLM_API_KEY`)와 임베딩용 Gemini 키(`GOOGLE_API_KEY`)입니다. 본 에이전트는 채팅은 외부 LLM, 임베딩(RAG)은 Gemini를 쓰는 하이브리드 구성입니다.

```bash
# 1) 가상환경 생성 및 활성화
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2) 의존성 설치
pip install -r requirements.txt
pip install -e .                   # factchecker 패키지 설치(개발 모드)

# 3) 환경변수 설정. .env 생성 후 키 입력
cp .env.example .env               # Windows: copy .env.example .env
#   .env 를 열어 LLM_API_KEY(채팅용 외부 LLM 키)와 LLM_MODEL(제공받은 모델 ID)을 입력하세요.
#   임베딩용 GOOGLE_API_KEY 도 채우세요.
```

제출본의 `.env.example`에는 키가 `YOUR-API-KEY-HERE`로 비워져 있습니다. 실제 키는 `.env`에만 넣으며, `.env`는 `.gitignore`로 커밋되지 않습니다. 키가 없으면 프로그램은 스택트레이스 대신 친절한 한국어 안내 후 종료합니다.

모델·비용 안내. 이 에이전트는 한 번의 검증에 LLM을 여러 번 호출합니다(주장추출·3턴 토론(주장당 3회)·판사와 자가반박·기법태깅·반론으로 대략 7~12회, 루프 시 증가). 이미지 첨부 시 비전 입력 토큰이 추가됩니다(1MP가 약 1,300토큰). 비용은 `LLM_MODEL`로 지정한 모델 단가에 비례하므로, 비용에 민감하면 저비용·고속 모델 ID를 사용하세요. `LLM_MAX_TOKENS`·`RETRIEVE_K`·`MAX_CLAIMS`를 낮추면 호출·토큰이 줄어듭니다. 레이트리밋(429/529) 시 자동 백오프 재시도하며, 필요하면 `LLM_THROTTLE_SECONDS`로 호출 간격을 둘 수 있습니다. Gemini 임베딩 무료 등급은 일일 요청 한도가 있을 수 있으니, 대량 시연은 한도가 넉넉한 키에서 실행하세요.

### (선택) 인덱스 미리 빌드
첫 실행 시 자동으로 빌드되지만, 미리 만들고 싶다면:
```bash
python -m factchecker.rag.ingest          # 변경 시에만 재빌드(멱등)
python -m factchecker.rag.ingest --force  # 강제 재빌드
```
인덱스(`data/.chroma/`)는 커밋하지 않습니다. 소스 JSON만 커밋하고 각 로컬에서 동일하게 재빌드되므로 어떤 환경에서도 같은 결과를 얻습니다.

---

## 4. 실행

기존 Render 배포 주소는 [Examiner 데모](https://factchecker-nlvz.onrender.com/)입니다. 배포가 활성 상태라면 BYOK 방식으로 사용자의 LLM 키를 입력해 실행할 수 있습니다. 브라우저는 키를 현재 탭의 `sessionStorage`에 보관하고 분석 요청과 함께 서버에 전송합니다. 공용 기기에서는 사용 후 키 입력란을 비웁니다.

```bash
# 라이브 웹 앱 (FastAPI 백엔드 + 프런트엔드). 임의 주장을 실시간으로 RAG+LangGraph 검증
python server.py          # 브라우저에서 http://127.0.0.1:8000 접속
#   입력창에 아무 루머나 입력하거나 카톡 캡처 이미지를 드래그하면 실제 에이전트가
#   증거 수집, 3턴 토론(대화창 표시), 판정, 반론 카드 생성을 수행합니다.
#   API 키는 서버 측 .env 에서만 사용(HTML/브라우저로 전달되지 않음).
```

```bash
# 단위 테스트 (LLM/네트워크 불필요. 라우팅·환각 필터·토론 턴·스탠스 태깅 검증)
pytest tests/
```

코드에서 직접 호출하려면 다음과 같이 합니다.
```python
from factchecker.runner import run_factcheck
report = run_factcheck("충격! 백신 맞으면 자석이 붙는대요. 빨리 공유하세요!")
print(report.overall_grade, report.overall_confidence)
print(report.rebuttal_card)
```

Docker와 Render Blueprint의 실행·환경변수·헬스체크는 [배포 안내](docs/deployment.md)에 정리했습니다.

---

## 5. 환경변수 (`.env`)

`.env.example` 의 변수는 `factchecker/config.py`(그래프)와 `server.py`(웹 서버)가 실제로 읽는
값과 일치합니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `LLM_API_KEY` | `YOUR-API-KEY-HERE` | 필수(BYOK 시 생략 가능). 채팅용 외부 LLM API 키 |
| `LLM_MODEL` | (빈값) | 필수. 사용할 LLM 모델 ID(제공받은 값 입력) |
| `LLM_MAX_TOKENS` | `4096` | LLM 응답 최대 토큰 |
| `ALLOW_USER_KEY` | `false` | BYOK 모드. 사용자가 요청마다 키 입력(서버 키 불필요) |
| `GOOGLE_API_KEY` | `YOUR-API-KEY-HERE` | 필수. 임베딩(Gemini)용 키 |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini 임베딩 모델 |
| `MAX_LOOPS` | `2` | 판사→검색 최대 루프 |
| `RETRIEVE_K` | `3` | 주장당 회수 스니펫 수(작을수록 토큰 절약) |
| `RETRIEVE_MIN_RELEVANCE` | `0.70` | 코사인 관련성 임계값(미만 스니펫 제외). 번들 코퍼스 실측 보정값으로, 임베딩 모델 교체 시 재보정 필요 |
| `CONFIDENCE_DELTA_THRESHOLD` | `0.05` | 신뢰도 수렴 종료 임계값 |
| `MAX_CLAIMS` | `2` | 한 입력에서 검증할 최대 주장 수(비용 상한) |
| `LLM_THROTTLE_SECONDS` | `0` | LLM 호출 간 최소 간격(초). 레이트리밋 잦으면 4~6 |
| `LLM_MAX_ATTEMPTS` | `5` | 레이트리밋(429/529) 시 지수 백오프 재시도 횟수 |
| `CHROMA_DIR` | (빈값→`data/.chroma`) | 인덱스 저장 경로 |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | 서버 바인드 주소/포트(`server.py`) |
| `MAX_INPUT_CHARS` | `2000` | 입력 길이 상한(`server.py`) |
| `MAX_IMAGE_CHARS` | `1400000` | 첨부 이미지(data URL) 길이 상한(`server.py`) |
| `CORS_ORIGINS` | (없음) | 프런트를 다른 도메인에서 서빙할 때만 콤마로 허용 출처 지정(`server.py`) |

---

## 6. 프로젝트 구조

```text
factchecker/            # 백엔드 패키지 (저장소 루트, flat layout)
  config.py             # 환경변수/키 검증
  models.py state.py    # Pydantic 스키마 / LangGraph State(리듀서)
  llm.py                # 외부 LLM·임베딩 팩토리 + 안전한 구조화 출력(멀티모달 지원)
  prompts/              # 역할별 프롬프트 템플릿(.txt 7종)
  rag/                  # 벡터스토어·인제스트·양측(스탠스) 증거/기법 회수
  nodes/                # 6개 노드 + 라우팅 (3턴 토론·트랜스크립트 포함)
  graph.py runner.py    # 그래프 조립 / 실행 API
data/                   # 증거 코퍼스(corpus.json) · 기법 라이브러리(techniques.json)
tests/                  # 단위 테스트(pytest). 라우팅·필터·토론·검색 스텁
server.py               # FastAPI 라이브 웹앱 진입점(python server.py)
web/index.html          # 프런트엔드(파이프라인 시각화 + 예시 칩, BYOK 키 입력)
render.yaml Dockerfile  # 배포(Render Blueprint / 컨테이너)
```

## 7. 범위 / 한계

- 포함(MVP+핵심): 주장 추출(텍스트·이미지), 양측 전속 리서처 RAG(스탠스 검색), 검사·변호 3턴 적대 토론과 토론 전문 대화창, 자가 반박 루프(재검색 가시화), 조작 기법 태깅(4종), 보정 신뢰도와 근거 사슬, 반론 카드, 단위 테스트(pytest), 라이브 웹앱(FastAPI).
- 제외: 라이브 웹 검색, AI 생성 콘텐츠 탐지(딥페이크 판별), 루머 계보 추적, (스트레치) 검증 메모리.
- 번들 코퍼스(증거 32 스니펫, 기법 4종)는 데모·시연용 소형 지식베이스입니다([코퍼스와 출처](docs/evidence-corpus.md) 참고). 코퍼스 밖 주제는 관련 증거 0건이면 불충분(판단 불가)으로 처리하는 것이 의도된 동작이며, 일반 상식으로 판정 가능한 주장만 예외적으로 상식 기반 판정(신뢰도 상한 적용)을 받습니다.
- 증거 최신성: 번들 코퍼스는 시점 고정 스냅숏이라 최신 날짜 기준 검색·재랭킹은 적용 대상이 아닙니다(라이브 소스를 도입할 때만 의미가 있음). 대신 증거의 작성시점을 판정 프롬프트와 결과에 노출하고, 「현재·최근」 같은 시점 의존 주장은 판사가 기준 시점의 한계를 신뢰도에 반영하도록 했습니다.

## 8. 제출(submission) 시 주의: API 키 유출 방지

`.gitignore`는 git 커밋에서만 `.env`를 제외합니다. 폴더를 통째로 zip으로 제출하면
`.gitignore`가 적용되지 않아 `.env`의 실제 키가 함께 유출될 수 있습니다. 제출 전에 다음을 수행하세요.

```bash
# .env / 가상환경 / 인덱스 / git 내부 파일을 제외하고 압축
zip -r submission.zip . -x '.env' -x '.venv/*' -x 'data/.chroma/*' -x '.git/*' -x '**/__pycache__/*'
```

- 제출 전 `.env` 의 키를 `YOUR-API-KEY-HERE` 로 비우거나 `.env` 를 삭제하세요(`.env.example` 만 남김).
- 로컬 검증에 사용한 키는 **폐기(rotate)** 후 새 키를 발급받는 것을 권장합니다.

## 개발 기록

임베딩 재시도, 벡터 저장소 동시 초기화, 근거 검증과 코퍼스 범위 밖 응답에서 확인한 문제를 [개발 기록](docs/engineering-notes.md)에 정리했습니다.

## 9. 라이선스
MIT (교육용 프로젝트)
