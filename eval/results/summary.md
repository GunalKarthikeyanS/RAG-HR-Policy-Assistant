## Retrieval (answerable questions)

| Method | k | Hit@k | MRR@k | Fact coverage@k | Seconds/query |
|---|---|---|---|---|---|
| keyword | 4 | 92.9% | 0.833 | 94.4% | 0.00 |
| vector | 4 | 97.6% | 0.925 | 96.0% | 0.04 |
| hybrid | 4 | 95.2% | 0.917 | 96.0% | 0.03 |
| hybrid+rerank-mini | 4 | 100.0% | 0.960 | 98.4% | 0.75 |
| hybrid+rerank | 4 | 100.0% | 0.940 | 100.0% | 4.61 |
| keyword | 5 | 92.9% | 0.833 | 95.2% | 0.00 |
| vector | 5 | 100.0% | 0.929 | 98.4% | 0.05 |
| hybrid | 5 | 95.2% | 0.917 | 96.0% | 0.03 |
| hybrid+rerank-mini | 5 | 100.0% | 0.960 | 98.4% | 0.85 |
| hybrid+rerank | 5 | 100.0% | 0.940 | 100.0% | 4.40 |

## Answers (full pipeline)

| Metric | llama3.2 | llama3.2_v1 | llama3.2_v2 | llama3.2_v3 | llama3.2_v4 | llama3_v1 | llama3_v2 | llama3_v3 |
|---|---|---|---|---|---|---|---|---|
| questions | 48 | 48 | 48 | 48 | 48 | 48 | 48 | 48 |
| fact recall | 92.1% | 91.7% | 92.5% | 94.4% | 86.1% | 94.0% | 88.9% | 90.5% |
| fully correct | 88.1% | 88.1% | 90.5% | 90.5% | 83.3% | 92.9% | 85.7% | 88.1% |
| wrongly refused | 2.4% | 4.8% | 0.0% | 0.0% | 7.1% | 4.8% | 0.0% | 0.0% |
| answered without citation | 0.0% | 0.0% | 2.4% | 0.0% | 0.0% | 0.0% | 2.4% | 0.0% |
| correctly refused (unanswerable) | 83.3% | 100.0% | 83.3% | 83.3% | 66.7% | 83.3% | 100.0% | 83.3% |
| citation precision | 92.7% | 92.5% | 93.9% | 92.9% | 91.5% | 96.2% | 100.0% | 98.8% |
| faithfulness (NLI) | 82.4% | 88.1% | 96.2% | 85.2% | 79.5% | 91.5% | 100.0% | 93.5% |
| seconds per question | 16.3 | 15.7 | 11.8 | 17.1 | 19.0 | 32.0 | 26.0 | 30.3 |

### Needs review: llama3.2 (6)

- `wfh_apply`: facts 67%
- `vacation_payout`: facts 50%
- `bereavement_parent`: facts 0%
- `benefits_end`: facts 50%
- `hr_phone`: refused
- `na_remote_days`: answered an unanswerable question

### Needs review: llama3.2_v1 (5)

- `vacation_payout`: facts 50%
- `sick_payout`: refused
- `disability_accommodation`: facts 50%
- `smoking`: refused
- `benefits_end`: facts 50%

### Needs review: llama3.2_v2 (5)

- `wfh_apply`: facts 33%
- `reduced_time`: facts 0%
- `smoking`: facts 0%
- `benefits_end`: facts 50%
- `na_pets`: answered an unanswerable question

### Needs review: llama3.2_v3 (5)

- `wfh_apply`: facts 67%
- `vacation_payout`: facts 50%
- `bereavement_parent`: facts 0%
- `benefits_end`: facts 50%
- `na_remote_days`: answered an unanswerable question

### Needs review: llama3.2_v4 (9)

- `wfh_apply`: facts 67%
- `sick_payout`: refused
- `bereavement_parent`: facts 0%
- `fmla_eligibility`: refused
- `smoking`: facts 0%
- `id_card`: refused
- `benefits_end`: facts 50%
- `na_remote_days`: answered an unanswerable question
- `na_pets`: answered an unanswerable question

### Needs review: llama3_v1 (4)

- `sick_payout`: refused
- `hotline`: refused
- `benefits_end`: facts 50%
- `na_remote_days`: answered an unanswerable question

### Needs review: llama3_v2 (6)

- `wfh_apply`: facts 33%
- `reduced_time`: facts 0%
- `bereavement_parent`: facts 0%
- `childbirth_staff`: facts 50%
- `smoking`: facts 0%
- `benefits_end`: facts 50%

### Needs review: llama3_v3 (6)

- `reduced_time`: facts 0%
- `bereavement_parent`: facts 0%
- `childbirth_staff`: facts 50%
- `smoking`: facts 0%
- `benefits_end`: facts 50%
- `na_remote_days`: answered an unanswerable question
