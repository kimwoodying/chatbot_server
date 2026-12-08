# Chatbot Server

Django 기반 병원 안내 챗봇의 포트폴리오용 소스입니다. 문서를 임베딩해 FAISS로 검색하고, 관련 문서를 바탕으로 답변을 만드는 구조입니다. 실제 병원과 연동된 서비스가 아니며 의료 판단용이 아닙니다.

## 구조

- \`chat_django/\`: Django·Channels 설정과 URL 진입점
- \`chatbot/pipelines/\`: 문서 읽기, 분할, 임베딩 및 인덱스 생성
- \`chatbot/services/\`: 검색, 응답 생성 및 예약 흐름의 예제 로직
- \`chatbot/management/commands/ingest_documents.py\`: 로컬 문서 인덱스 생성 명령

## 로컬 개발

1. Python 3.11 이상의 가상환경에서 \`python -m pip install -r requirements.txt\`를 실행합니다. 일부 의존성은 운영체제별 빌드 도구가 필요할 수 있습니다.
2. 프로젝트 루트에 로컬 \`.env\`를 만들고 \`SECRET_KEY\`와 본인 \`OPENAI_API_KEY\`를 지정합니다. SQLite로 실행하려면 \`USE_SQLITE=True\`를 설정합니다. \`.env\`는 커밋하지 않습니다.
3. \`python manage.py migrate\` 및 \`python manage.py createcachetable\`을 실행합니다.
4. 본인이 사용 권한을 가진 테스트용 TXT·MD 문서를 \`chatbot/data/raw/\`에 넣고 \`python manage.py ingest_documents\`를 실행합니다.
5. \`python manage.py runserver\`로 로컬에서 실행합니다.

이 저장소에는 병원 원본 문서, 환자·예약 데이터, FAISS 인덱스, 생성 메타데이터, 환경 파일, 로그가 포함되지 않습니다. 인덱스 메타데이터에는 입력 문서의 본문 조각이 저장되므로 공개 저장소에 추가하지 마세요. 외부 DB 없이 실제 예약 조회·등록을 제공하는 예제가 아닙니다.

기존 소스의 MIT 라이선스는 \`LICENSE\`를 참고하세요.
