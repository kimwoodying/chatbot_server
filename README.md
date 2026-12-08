# 🚀 chatbot_server

### Django 기반 병원 안내 챗봇 서버

> 문서를 FAISS로 검색하고, 검색한 내용을 바탕으로 자연어 답변을 만드는 RAG 챗봇입니다.

## 📌 서비스 개요

- 병원 이용 안내와 FAQ를 위한 문서 검색 및 답변 생성
- Django로 HTTP API를, Django Channels로 실시간 대화 연결을 구현
- 예약 화면과 예약 흐름을 구현한 포트폴리오용 프로젝트. 공개본은 실제 병원 시스템과 연결되지 않습니다.

## 🛠 기술 스택과 선택 이유

| 구성 | 기술 | 역할 |
| --- | --- | --- |
| 서버 | Django, Django Channels | HTTP 요청 처리와 WebSocket 대화 연결 |
| 문서 검색 | Sentence Transformers, FAISS | 질문과 문서를 임베딩하고 관련 문서 조각 검색 |
| 답변 생성 | OpenAI API | 검색 근거를 바탕으로 답변 작성 |
| 데이터베이스 | SQLite, MySQL | 로컬 개발은 SQLite, 별도 설정 시 MySQL 사용 |

## 🔄 요청 처리 흐름

```text
문서 TXT → 문서 분할 → 임베딩 → FAISS 인덱스
사용자 질문 → 임베딩 → 관련 문서 검색 → LLM 답변 생성 → API 응답
```

## 🚀 로컬 설치 및 실행

### 1. 저장소 복제

```bash
git clone https://github.com/kimwoodying/chatbot_server.git
cd chatbot_server
```

### 2. 가상환경 생성 및 활성화

공개본에는 가상환경을 포함하지 않습니다. 기존 FAISS 버전을 사용하는 프로젝트이므로 Python 3.11로 시작하는 것을 권장합니다.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

PowerShell 실행 정책으로 활성화가 막히면 설정을 바꿀 필요 없이 `.\.venv\Scripts\python.exe`를 아래 명령의 `python` 대신 사용하세요.

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. 의존성 설치

`requirements.txt`는 기존 개발 환경에서 사용하던 목록입니다. 현재 소스가 추가로 사용하는 패키지도 함께 설치합니다.

```bash
python -m pip install -r requirements.txt channels pydantic-settings sentence-transformers filelock httpx
```

운영체제별 설치 및 새 환경에서의 전체 실행은 별도 검증이 필요합니다.

### 4. 환경 변수 설정

프로젝트 루트에 `.env`를 만들고 아래 예시의 값을 본인 값으로 바꿉니다. 실제 키나 비밀번호는 저장소에 올리지 마세요.

```dotenv
DEBUG=True
USE_SQLITE=True
ALLOWED_HOSTS=localhost,127.0.0.1
SECRET_KEY=<로컬 개발용으로 생성한 키>
OPENAI_API_KEY=<본인 API 키>
```

### 5. 데이터베이스 준비

```bash
python manage.py migrate
python manage.py createcachetable
```

### 6. 문서 인덱스 생성 및 서버 실행

`chatbot/data/raw/`에 직접 작성했거나 사용 허가를 받은 UTF-8 `.txt` 예제 문서를 넣습니다. 실제 환자 자료는 넣지 마세요.

```bash
python manage.py ingest_documents
python manage.py runserver
```

- 예약 화면: `http://localhost:8000/`
- 챗봇 API: `POST /api/chat/`

## 📚 API 요청 예시

요청 본문을 JSON으로 보내면 됩니다.

```json
{"message": "예제 문서에서 방문 예약을 어떻게 안내하나요?"}
```

## 📁 프로젝트 구조

```text
chat_django/  Django 설정과 진입점
chatbot/
  pipelines/  문서 읽기·분할·임베딩
  services/   문서 검색·답변 생성·예약 흐름
  templates/  예약 화면
  management/commands/ingest_documents.py
```

## 🔒 공개본 범위

- 실제 병원 문서, 환자·예약 데이터, 인덱스, 생성 메타데이터, 로그 및 환경 설정 파일은 포함하지 않습니다.
- 인덱스 메타데이터에 입력 문서 본문 조각이 남으므로 공개 저장소에 올리지 마세요.
- 의료 판단이나 실제 예약에 사용하는 서비스가 아닙니다.

## 📄 라이선스

[MIT License](LICENSE)
