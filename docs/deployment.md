# Examiner 배포 안내

로컬 실행 방법과 변수 이름은 [README](../README.md)를 참고합니다. 설정 파일의 예시는 [`.env.example`](../.env.example)에 있습니다.

## 로컬 검증

```sh
python -m pytest tests/
python server.py
curl -fsS http://127.0.0.1:8000/health
```

헬스 경로는 서버 응답을 확인합니다. 외부 모델 키·색인·판정 품질은 실제 요청을 해야 확인할 수 있습니다.

## Docker

```sh
docker build -t examiner-agent .
docker run --rm --env-file .env -p 127.0.0.1:8000:8000 examiner-agent
```

`.env`는 이미지에 포함하지 않습니다. 공용 환경에서는 HTTPS와 호스팅 서비스의 Secret 설정을 사용합니다.

## Render

[`render.yaml`](../render.yaml)의 Blueprint는 `ALLOW_USER_KEY=true`로 시작하며 `/health`를 확인합니다. Gemini 임베딩 키인 `GOOGLE_API_KEY`와 채팅 모델 식별자 `LLM_MODEL`을 Render 설정에 지정합니다. 사용자가 BYOK 입력한 채팅 키와 분석 요청은 서버로 전송됩니다. 공개 환경에서 테스트할 때는 개인 대화 내역과 불필요한 개인정보를 제거한 입력을 사용합니다.
