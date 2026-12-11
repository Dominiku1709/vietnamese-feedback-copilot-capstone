Split: **test**  (mean ± std over seeds; n = number of seeds)

| run | n | aspect_micro_f1 | aspect_macro_f1 | neg_f1 | routing_team_exact_match | priority_accuracy | auto_route_rate | train s |
|---|---|---|---|---|---|---|---|---|
| baseline_tfidf_lr | 1 | 0.8497 | 0.7727 | 0.8951 | 0.6434 | 0.8808 | 0.5760 | 16 |
| phobert_noseg | 1 | 0.8740 | 0.7686 | 0.9101 | 0.6920 | 0.8979 | 0.6241 | 579 |
| phobert_seg | 1 | 0.8958 | 0.7938 | 0.9169 | 0.7406 | 0.9056 | 0.6736 | 535 |
| phobert_seg_thresholds | 1 | 0.8965 | 0.8043 | 0.9197 | 0.7469 | 0.9069 | 0.6839 | nan |
