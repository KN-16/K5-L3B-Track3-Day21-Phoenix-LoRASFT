# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.10 | 0.07 | 1.00 | 947 | 17727 | live |
| base-tool-few | tool | few | 0.28 | 0.27 | 1.00 | 1917 | 13929 | live |
| base-tool-many | tool | many | 0.33 | 0.28 | 1.00 | 4087 | 27569 | live |
| base-sql-few | sql | few | 0.29 | 0.17 | 0.66 | 471 | 1744 | live |
| adapted-tool-zero | tool | zero | 0.93 | 0.90 | 1.00 | 1053 | 3585 | live |
| adapted-sql-few | sql | few | 0.34 | 0.25 | 0.98 | 471 | 1479 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "many",
 "k": 3,
 "pass_k": {
  "base_best": 0.2833,
  "adapted": 0.9
 },
 "tokens_per_solved": {
  "base_best": 27569,
  "adapted": 3585
 },
 "regression": {
  "contract": "sql",
  "base": 0.1667,
  "adapted": 0.25,
  "delta": 0.0833
 }
}
```
