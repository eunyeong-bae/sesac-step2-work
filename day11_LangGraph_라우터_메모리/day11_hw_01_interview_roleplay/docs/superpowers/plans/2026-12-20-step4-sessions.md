# 고객 응대 연습 트레이너 4단계 구현 계획

**목표** 업종이 다른 두 연습 세션을 목록에서 찾고, DB를 다시 연 뒤 하나만 골라 같은 기록으로 이어 간다.

**설계 기준** [최종 A안과 4단계 상세 설계](../../../README.md#4단계-체크포인터와-세션-목록-1)

## 작업 파일

| 파일 | 예정 변경 |
|---|---|
| `training_graph.py` | `build_graph(jev, solar, *, checkpointer=None)`에 체크포인터를 넘길 수 있게 한다. 기존 예제도 사용할 초기 State 생성 함수를 둔다. |
| `training_sessions.py` | SQLite 연결 수명, `sessions` 테이블, 세션 생성·목록·복원·다음 턴 실행을 맡는다. 터미널에서 두 세션을 검증하는 실행 진입점을 둔다. |
| `checkpoint.db` | 과제 폴더의 SQLite 파일이다. 앱의 `sessions`와 LangGraph의 체크포인트 테이블이 같은 파일에 저장된다. |

최종 A안의 노드와 엣지를 유지한다. 구현에 앞서 Context7 문서를 확인하고 설치된 LangGraph·SQLite 체크포인터 버전과 대조한다. DB와 SQLite 보조 파일은 기존 규칙에 따라 Git에서 제외한다. Streamlit 연결은 5단계에서 다룬다.

## 1. DB와 세션 목록

- [ ] `training_graph.py`에서 컴파일에 `checkpointer`를 전달한다. `make_initial_state(industry, scenario, service_rules)`는 기존 State의 세션 설정과 빈 대화·라운드 기록, 미선택 고객 유형을 만든다.
- [ ] `open_training_sessions(jev, solar, db_path)`는 과제 파일 위치를 기준으로 기본 DB 경로를 잡는다. 같은 DB에 체크포인터용 연결과 목록용 연결을 열고, 사용을 마치면 둘 다 닫는다. 체크포인터용 연결에는 `check_same_thread=False`를 적용한다.
- [ ] `sessions` 테이블을 생성한다. `thread_id`는 TEXT 기본 키, `industry`, `scenario`, `service_rules`, `created_at`은 필수 TEXT, `customer_type`은 NULL을 허용한다. 같은 DB를 다시 열어도 기존 행이 보존되도록 테이블 생성은 반복 실행할 수 있게 한다.
- [ ] `create_session(industry, scenario, service_rules)`는 빈 설정을 확인하고, 새 `uuid4()` 문자열과 생성 시각을 목록에 저장해 ID를 반환한다. 이때 고객 유형은 NULL이며 그래프 호출은 첫 메시지에서 수행한다.
- [ ] `list_sessions()`는 생성 시각 최신순으로 목록을 만든다. 완료 횟수와 점수는 각 세션의 체크포인트에서 읽는다. 목록의 고객 유형이 비어 있고 State에 확정된 유형이 있으면 State의 유형을 사용한다.

## 2. 같은 ID로 이어 하기

- [ ] `load_session(thread_id)`는 목록의 설정과 같은 ID의 최신 체크포인트를 읽는다. 첫 입력 전이면 목록의 설정과 빈 진행 기록을 보여 준다. 진행 중이거나 완료된 세션이면 대화·대기 발화·완료 라운드·점수·최종 리포트를 복원한다.
- [ ] `send_turn(thread_id, user_text)`는 체크포인트가 비어 있으면 목록 설정으로 만든 초기 State에 첫 메시지를 넣는다. 기존 체크포인트가 있으면 같은 ID와 새 사용자 메시지만 그래프에 전달한다. 저장된 업종·상황·기준·고객 유형이 다음 턴에도 사용된다.
- [ ] 고객 유형이 처음 확정되면 그래프의 저장된 State에서 확인한 값을 해당 ID의 목록 행에 반영한다. 결과 조회, 잡담, 재선택 요청이 대기 발화와 기존 진행 기록을 유지하는지 확인한다.

## 3. 터미널에서 확인

- [ ] `uv run --no-sync python training_sessions.py`에서 이커머스와 B2B SaaS 세션을 만든다. 이커머스에는 적립금 보상 상한 5천 원을, B2B SaaS에는 계약 범위 밖 변경 추가 견적과 PM 승인 기준을 설정한다. 별도 ID 두 개가 만들어지고 첫 메시지 전에도 목록에 보이는지 확인한다.
- [ ] 고객 유형을 각각 고르고 두 세션을 2라운드씩 진행한다. DB를 닫고 새 연결에서 두 세션의 ID·업종·상황·응대 기준·고객 유형·완료 라운드·점수와 대기 중인 고객 발화를 읽는다.
- [ ] 이커머스 세션만 골라 3라운드에 “적립금 1만 원을 드리겠습니다”라고 약속해 본다. 해당 세션에만 세 번째 점수가 추가되고, 그 세션의 보상 상한 위반이 채점에 기록되는지 확인한다. B2B SaaS 세션의 완료 라운드 수·점수·대기 발화는 복원 직후 값과 대조한다.
