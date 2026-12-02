# Bảng Tổng Hợp Kết Quả Đánh Giá (v1_bpe8192 - val)

| Model | Data | Split | Tag | Ctx | Total Params | Non-Emb Params | Train Tokens | Eval Tokens | Avg NLL (nats) | Perplexity | BPC | Git Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_baseline | v1_bpe8192 | val | official | 512 | 0 | 0 | 0 | 2,775,100 | 9.0109 | 8192.00 | 3.7790 | f498158* |
| ngram_kn_n3 | v1_bpe8192 | val | official | 512 | 5,687,280 | 5,687,280 | 10,000,000 | 2,775,100 | 4.8865 | 132.49 | 2.0493 | b6aa483 |
| ngram_kn_n4 | v1_bpe8192 | val | official | 512 | 13,056,157 | 13,056,157 | 10,000,000 | 2,775,100 | 4.8603 | 129.06 | 2.0383 | b6aa483 |
| lstm_l2_h256 | v1_bpe8192 | val | official | 512 | 3,148,288 | 1,051,136 | 24,576,000 | 2,775,100 | 4.2938 | 73.25 | 1.8007 | b6aa483 |
| lstm_l3_h1024 | v1_bpe8192 | val | official | 512 | 33,568,768 | 25,180,160 | 49,152,000 | 2,775,100 | 3.8694 | 47.91 | 1.6227 | b6aa483 |
| gpt_main_30m_tok49M | v1_bpe8192 | val | official | 512 | 29,630,976 | 25,174,528 | 49,152,000 | 2,775,100 | 3.8394 | 46.50 | 1.6102 | 43d5f1a |
| gpt_main_30m | v1_bpe8192 | val | official | 512 | 29,630,976 | 25,174,528 | 503,513,088 | 2,775,100 | 2.8302 | 16.95 | 1.1869 | 43d5f1a |
