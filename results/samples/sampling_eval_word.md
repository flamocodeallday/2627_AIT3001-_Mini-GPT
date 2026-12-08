_Evaluation unit: `word`, lowercase=True, total samples=200_

| Strategy | N | Empty | Avg Units | Avg Chars | Mean Dist-1 | Mean Dist-2 | Mean Dist-3 | Corpus Dist-1 | Corpus Dist-2 | Corpus Dist-3 | Mean Rep-2 | Mean Rep-3 | Mean Rep-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt_main_greedy` | 20 | 0 | 188.6 | 767.3 | 0.1202 | 0.1429 | 0.1558 | 0.0761 | 0.1293 | 0.1498 | 0.8571 | 0.8442 | 0.8355 |
| `gpt_main_temperature` | 60 | 0 | 185.4 | 751.5 | 0.4639 | 0.7163 | 0.8180 | 0.1149 | 0.5353 | 0.7601 | 0.2837 | 0.1820 | 0.1254 |
| `gpt_main_top_k` | 60 | 0 | 187.0 | 764.1 | 0.4891 | 0.7702 | 0.8660 | 0.1194 | 0.5798 | 0.8169 | 0.2298 | 0.1340 | 0.0846 |
| `gpt_main_top_p` | 60 | 0 | 186.9 | 765.3 | 0.5724 | 0.8522 | 0.9347 | 0.1342 | 0.6471 | 0.8851 | 0.1478 | 0.0653 | 0.0321 |
