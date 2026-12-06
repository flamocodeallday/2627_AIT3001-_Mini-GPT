# Bảng Tổng Hợp Kết Quả Đánh Giá (v1_bpe8192 - test)

| Model | Data | Split | Tag | Ctx | Total Params | Non-Emb Params | Train Tokens | Eval Tokens | Avg NLL (nats) | Perplexity | BPC | Git Commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_baseline | v1_bpe8192 | test | official | 512 | 0 | 0 | 0 | 2,777,878 | 9.0109 | 8192.00 | 3.7619 | de91e9a |
| ngram_kn_n3 | v1_bpe8192 | test | official | 512 | 5,687,280 | 5,687,280 | 10,000,000 | 2,777,878 | 4.8786 | 131.45 | 2.0368 | de91e9a |
| ngram_kn_n4 | v1_bpe8192 | test | official | 512 | 13,056,157 | 13,056,157 | 10,000,000 | 2,777,878 | 4.8598 | 129.00 | 2.0289 | de91e9a |
| lstm_l2_h256 | v1_bpe8192 | test | official | 512 | 3,148,288 | 1,051,136 | 24,576,000 | 2,777,878 | 4.2786 | 72.14 | 1.7863 | de91e9a |
| lstm_l3_h1024 | v1_bpe8192 | test | official | 512 | 33,568,768 | 25,180,160 | 49,152,000 | 2,777,878 | 3.8535 | 47.16 | 1.6088 | de91e9a |
| gpt_main_30m_tok49M | v1_bpe8192 | test | official | 512 | 29,630,976 | 25,174,528 | 49,152,000 | 2,777,878 | 3.8241 | 45.79 | 1.5965 | de91e9a |
| gpt_main_30m | v1_bpe8192 | test | official | 512 | 29,630,976 | 25,174,528 | 503,513,088 | 2,777,878 | 2.8115 | 16.63 | 1.1738 | de91e9a |
