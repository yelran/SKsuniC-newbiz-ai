###### <img src="https://github.com/user-attachments/assets/d5569ba5-a631-4e5a-8c9f-33a79da17fc5" height="24" align="absmiddle"> SK suniC 5th · SKT | AI 활용 현업 문제 해결 프로젝트

# 신사업 진단 AI

> 조직의 보유 역량을 분석해 신사업 진입 가능성을 정량적으로 평가하고, 부족한 역량과 보완 로드맵까지 제안하는 AI 의사결정 지원 플랫폼


<img width="1073" height="664" alt="대시보드 첫화면" src="https://github.com/user-attachments/assets/3f6fa027-9175-4f52-a368-029044f8e517" />


<br>

---
## 프로젝트 개요

신사업 담당자는 조직의 기술·인력·특허를 정리하고 시장 동향과 비교해 진입 가능성과 보완 전략을 세워야 하지만, 이 과정은 담당자의 경험과 정성적 판단에 크게 의존한다. 객관적인 평가 기준과 가중치가 없어 후보 간 정량 비교와 판단 근거 설명도 어렵다.

이에 본 프로젝트는 조직소개서·인력정보·특허목록을 업로드하면 역량을 표준 역량 32개 체계로 정규화하고, 신사업 후보를 8개 항목 100점의 공통 기준으로 채점하며, 부족 역량과 Build·Buy·Partner·Hire 보완 방향까지 제안하는 대시보드를 제안한다.

<br>

---
## 주요 기능

- **역량 기반 추천** — 신사업 DB 50건을 자동 채점해 Top-3 추천, DB 외 LLM 후보 2건 추가 제안
- **아이디어 적합도 판단** — 사용자가 입력한 아이디어의 요구 역량을 LLM으로 추출해 100점 만점으로 평가
- **추천 후보 연동** — LLM 추천 후보를 재입력 없이 아이디어 적합도 판단으로 연동
- **점수 시각화** — 8개 항목 점수, 산출 근거, 점수 분포 시각화
- **보완 로드맵** — 부족 역량 갭 분석 및 Build / Buy / Partner / Hire 보완 로드맵 제공
- **PDF 리포트** — 분석 결과를 PDF 리포트로 제공

<br>

---

## 파이프라인

<img width="2480" height="3460" alt="파이프라인 사진" src="https://github.com/user-attachments/assets/ecc303b3-7417-465d-8a13-b4af9dfe7d9b" />


<br>

---
## 평가 체계

<br>


### 1. 8개 항목

| 구분 | 평가 항목 | 배점 | 세부 기준 |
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


### 2. LLM 보완 규칙

> DB에 없는 사용자 아이디어는 LLM이 시장 데이터와 일부 항목을 추정하며, 추정값은 DB 실측값과 구분해서 사용한다.

- 역량 전이 가능성이 0점으로 나오면 LLM이 전이 가능한 역량을 서술로 추출하고 그 개수로 채점
- 입력 자료에 없는 세부 항목은 LLM이 값을 추정해 채움


<br>

---
## 서비스 화면 구성


| <img src="https://github.com/user-attachments/assets/dfbc2aa5-eda9-4915-899b-9998944bb4fd" alt="온보딩 화면" width="100%"> | <img src="https://github.com/user-attachments/assets/3db39170-9cb6-4cbb-ba2e-a2eb5824e8b3" alt="데이터 업로드 화면" width="100%"> | <img src="https://github.com/user-attachments/assets/fe61f874-fab6-43ec-98d8-c402457af261" alt="조직 역량 프로필 생성" width="100%"> |
|:---:|:---:|:---:|
| **메인 화면** | **조직 데이터 업로드** | **조직 프로필 생성** |

<br>

| <img src="https://github.com/user-attachments/assets/5368a9b2-4b2a-4625-90a9-529a225f7e43" alt="역량 기반 추천형 화면" width="100%"> | <img src="https://github.com/user-attachments/assets/19d6f84a-c18d-4a0d-8c28-f3293d2c9d5c" alt="점수 도출" width="100%"> | <img src="https://github.com/user-attachments/assets/665ce57b-8424-4cfc-a930-04d2ff1cbf1f" alt="LLM 추천 후보" width="100%"> |
|:---:|:---:|:---:|
| **역량 기반 추천형 화면** | **적합도 점수 도출** | **LLM 추천 후보** |

<br>

| <img src="https://github.com/user-attachments/assets/cc43844b-3b31-4582-8957-75f7ec526d36" alt="아이디어 적합도 화면" width="100%"> | <img src="https://github.com/user-attachments/assets/d990058e-728f-48b4-be36-3ab15017e444" alt="아이디어 적합도 점수 도출" width="100%"> | <img src="https://github.com/user-attachments/assets/0ec1f82e-42b5-49a5-8ab3-6acd5a281812" alt="역량 갭 리포트" width="100%"> |
|:---:|:---:|:---:|
| **아이디어 적합도 판단형 화면** | **아이디어 적합도 점수 도출** | **역량 갭 리포트** |


<br>

---
## 기술 스택

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

<br>

---

## 부록
[SKsuniC_신사업 진단 AI.pdf](https://github.com/user-attachments/files/36567551/SKsuniC_.AI.pdf)


