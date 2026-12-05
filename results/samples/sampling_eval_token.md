_Evaluation unit: `token`, lowercase=True, total samples=200_

| Strategy | N | Empty | Avg Units | Avg Chars | Mean Dist-1 | Mean Dist-2 | Mean Dist-3 | Corpus Dist-1 | Corpus Dist-2 | Corpus Dist-3 | Mean Rep-2 | Mean Rep-3 | Mean Rep-4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt_main_greedy` | 20 | 0 | 200.0 | 767.3 | 0.1245 | 0.1447 | 0.1573 | 0.0767 | 0.1271 | 0.1500 | 0.8553 | 0.8427 | 0.8335 |
| `gpt_main_temperature` | 60 | 0 | 200.9 | 751.5 | 0.4869 | 0.7176 | 0.8164 | 0.1466 | 0.5463 | 0.7543 | 0.2824 | 0.1836 | 0.1303 |
| `gpt_main_top_k` | 60 | 0 | 201.0 | 764.1 | 0.5134 | 0.7722 | 0.8642 | 0.1471 | 0.5902 | 0.8127 | 0.2278 | 0.1358 | 0.0877 |
| `gpt_main_top_p` | 60 | 0 | 201.3 | 765.3 | 0.6018 | 0.8555 | 0.9331 | 0.1676 | 0.6658 | 0.8836 | 0.1445 | 0.0669 | 0.0343 |
