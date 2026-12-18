###### <img src="https://github.com/user-attachments/assets/d5569ba5-a631-4e5a-8c9f-33a79da17fc5" height="24" align="absmiddle"> SK suniC 5th · SKT | AI 활용 현업 문제 해결 프로젝트

# 신사업 진단 AI

> 조직의 보유 역량을 분석해 신사업 진입 가능성을 정량적으로 평가하고, 부족한 역량과 보완 로드맵까지 제안하는 AI 의사결정 지원 플랫폼


<img width="1073" height="664" alt="대시보드 첫화면" src="https://github.com/user-attachments/assets/3f6fa027-9175-4f52-a368-029044f8e517" />


<br>

---
## 프로젝트 개요

신사업 담당자는 조직의 기술·인력·특허를 정리하고 시장 동향과 비교해 진입 가능성과 보완 전략을 세워야 하지만, 이 과정은 담당자의 경험과 정성적 판단에 크게 의존합니다. 객관적인 평가 기준과 가중치가 없어 후보 간 정량 비교와 판단 근거 설명도 어렵습니다.

이에 본 프로젝트는 조직소개서·인력정보·특허목록을 업로드하면 역량을 표준 역량 32개 체계로 정규화하고, 신사업 후보를 8개 항목 100점의 공통 기준으로 채점하며, 부족 역량과 Build·Buy·Partner·Hire 보완 방향까지 제안하는 대시보드를 제안한다.

<br>

---
## 주요 기능

- 조직소개서(PPTX)·인력정보(XLSX)·특허목록(XLSX) 분석 및 표준 역량 32개 프로필 생성
- **역량 기반 추천형:** 신사업 DB 50건을 자동 채점해 Top-3 추천, DB 외 LLM 후보 2건 추가 제안
- **아이디어 적합도 판단형:** 사용자가 입력한 아이디어의 요구 역량을 LLM으로 추출해 100점 만점으로 평가
- LLM 추천 후보를 재입력 없이 적합도 판단형으로 연동
- 8개 항목 점수·산출 근거·점수 분포 시각화
- 부족 역량 갭 분석 및 Build / Buy / Partner / Hire 보완 로드맵 제공
- pdf 리포트 제공

<br>

---
## 사용자 흐름

1. 조직 자료 업로드 (조직소개서·인력정보·특허목록)
2. 조직 역량 표준화 및 프로필 생성
3. 진단 방식 선택 (`역량 기반 추천형` / `아이디어 적합도 판단형`)
4. 후보별 점수·판단 근거 확인
5. 역량 갭 리포트 및 보완 로드맵 확인

<br>

---
## 파이프라인

1. 문서 파싱 및 정보 추출  
2. 조직 역량 프로필 생성 (표준 역량 32개로 통일)  
3. 후보 탐색  
   - 역량 기반 추천형: 신사업 DB 50건 탐색 + LLM 후보 제안  
   - 아이디어 적합도 판단형: 아이디어 4개 항목(진출 산업·목표 시장·해결 문제·목표 고객) 입력 → LLM 요구 역량 추출  
4. 8개 항목 100점 점수 산출 (시장 45점: DB 실측 / LLM 추정)  
5. 실행 가능성 필터 (총점·진입 장벽·부족 역량 기준 미달 후보 제외)  
6. 부족 역량 갭 분석 및 보완 방향 제안  
7. Streamlit 대시보드 시각화

<br>

---
## 평가 체계

### 8개 항목, 100점

| 구분 | 평가 항목 | 배점 | 세부 기준 (배점) |
|:---:|---|---:|---|
| 조직 | 조직 역량 적합도 | 20 | 데이터 취급 적합성(7) · AI 기술 구현력(6) · 보유 특허 연관성(4) · 기존 로드맵 연계성(3) |
| 조직 | 역량 전이 가능성 | 15 | 기반 기술 응용력(6) · 유사 기술 전환 용이성(6) · 미활용 특허 활용도(3) |
| 조직 | 부족 역량 수준 | 15 | 신규 기술 공백(5) · 특허 공백 영역(3) · 산업 전문가 부재 리스크(7) |
| 조직 | 실행 가능성 | 5 | 해당 산업 이해도(5) |
| 시장 | 시장성 | 15 | 신사업 DB 시장 데이터 기반 |
| 시장 | 경쟁 강도 | 10 | 신사업 DB 기업 사례 기반 |
| 시장 | 진입 장벽 | 10 | 신사업 DB 진입 장벽 수준 기반 |
| 시장 | 사업성 | 10 | 신사업 DB 시장 데이터 기반 |
| **합계** | | **100** | 조직 55점 + 시장 45점 |

<br>

### LLM 보완 규칙 (아이디어 적합도 판단형)

DB에 없는 사용자 아이디어는 LLM이 시장 데이터와 일부 항목을 추정하며, 추정값은 DB 실측값과 구분해서 사용한다.

- 역량 전이 가능성이 0점으로 나오면 LLM이 전이 가능한 역량을 서술로 추출하고 그 개수로 채점
- 입력 자료에 없는 세부 항목은 LLM이 값을 추정해 채움

> 점수는 프로젝트에서 정의한 상대적 적합도 지표이며, 실제 사업 성공 확률을 뜻하지 않습니다.

<br>

---
## 서비스 화면 구성

| ![자료 업로드](assets/screenshots/02_upload.webp) | ![조직 역량 프로필](assets/screenshots/04_org_profile.webp) | ![역량 기반 추천](assets/screenshots/05_recommend.webp) |
|:---:|:---:|:---:|
| **조직 자료 업로드** | **조직 역량 프로필** | **역량 기반 추천형** |

| ![점수 도출](assets/screenshots/06_score.webp) | ![LLM 추천 후보](assets/screenshots/07_llm_candidates.webp) | ![아이디어 적합도](assets/screenshots/08_idea_fit.webp) |
|:---:|:---:|:---:|
| **항목별 점수 도출** | **LLM 신규 후보 제안** | **아이디어 적합도 판단형** |

| ![아이디어 점수](assets/screenshots/09_idea_score.webp) | ![역량 갭](assets/screenshots/10_gap_report.webp) |
|:---:|:---:|
| **적합도 점수 분석** | **역량 갭 리포트·보완 로드맵** |

<br>

---
## 기술 스택

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Figma](https://img.shields.io/badge/Figma-F24E1E?style=for-the-badge&logo=figma&logoColor=white)
![Render](https://img.shields.io/badge/Render-000000?style=for-the-badge&logo=render&logoColor=white)


