# 코퍼스와 출처

| 자료 | 구성 | 원본 |
|---|---|---|
| 증거 스니펫 | 학술 14, 기관 10, 정부·공공 6, 뉴스 1, 출처불명 1 | [corpus.json](../data/evidence_corpus/corpus.json) |
| 조작 기법 | 정의·식별 단서·예시를 가진 4종 | [techniques.json](../data/technique_library/techniques.json) |

증거에 기록된 `id`, `source`, `source_type`, `date`로 근거의 종류와 기준 시점을 확인할 수 있습니다. 현재 스냅숏의 `url` 필드에는 원문 링크가 채워져 있지 않습니다. 출처 표기와 원문 대조가 필요한 검토에는 별도 확인이 필요합니다.

작은 시연용 코퍼스라 범위 밖 주장은 근거 부족으로 표시될 수 있습니다. 새 자료가 들어오면 [인덱스 적재 안내](../README.md#선택-인덱스-미리-빌드)에 따라 로컬 Chroma 색인을 다시 구성합니다.
