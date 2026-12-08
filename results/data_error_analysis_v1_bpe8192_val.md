# Data-Grounded Error Analysis (Mini-GPT)

- **Summary:** 200 chunks × 512 ctx = `102,400` tokens | **Overall NLL:** `2.8354` | **PPL:** `17.04`
- **Metadata:** Model: `gpt_main_30m` | Data: `v1_bpe8192` (val) | Hardware: `cuda:Tesla T4`

## 1. Loss by Token Category

| Category | Count | Share (%) | Mean NLL | PPL |
|---|---:|---:|---:|---:|
| Proper noun (mid-sentence) (`proper_noun_mid`) | 10,601 | 10.35% | 3.7999 | 44.70 |
| Number / digit (`number`) | 4,338 | 4.24% | 2.9542 | 19.19 |
| Subword continuation (rare / split) (`subword_cont`) | 14,118 | 13.79% | 2.1351 | 8.46 |
| Common word / sentence start (`common_word`) | 61,454 | 60.01% | 3.0448 | 21.00 |
| Punctuation / whitespace (`punct_ws`) | 11,774 | 11.50% | 1.6703 | 5.31 |
| End of document (<|endoftext|>) (`eos`) | 115 | 0.11% | 2.8010 | 16.46 |

## 2. Loss by Training-Corpus Frequency Tier (`train.bin`)

| Frequency Tier | Train Count Range | Val Count | Share (%) | Mean NLL | PPL |
|---|---|---:|---:|---:|---:|
| Rank 1--500 (very frequent) | 110,687--8,787,553 | 62,557 | 61.09% | 2.3917 | 10.93 |
| Rank 501--2,000 (frequent) | 18,689--110,661 | 26,267 | 25.65% | 3.2116 | 24.82 |
| Rank 2,001--5,000 (medium-rare) | 4,461--18,679 | 10,849 | 10.59% | 3.9670 | 52.83 |
| Rank > 5,000 (rare / tail) | 0--4,459 | 2,727 | 2.66% | 4.8885 | 132.75 |

## 3. Top-15 Highest-Loss Tokens

| # | NLL | Token | Category | Train Rank (Count) | Context |
|---:|---:|---|---|---:|---|
| 1 | 18.9184 | ` ngự` | `common_word` | #3,599 (8,096) | ang-sa. Trong sách có tên gọi chữ quốc[** ngự**] (ngự chứ không phải là ngữ |
| 2 | 17.5302 | ` ngưng` | `common_word` | #5,094 (4,307) |  ghế. 1908 - Hội đồng giáo dục công[** ngưng**] các phiên họp trong vòng 52 năm ( |
| 3 | 16.8199 | ` Cast` | `proper_noun_mid` | #4,024 (6,774) | ica.  Sau khi hoàn thành nghiên cứu của mình[** Cast**]ellanos đã trở thành một giáo |
| 4 | 16.8144 | ` hiển` | `common_word` | #3,116 (10,037) |  ngừa chiến thắng của người La mã.Ngay sau đó[** hiển**] nhiên rằng người La mã không thể đ |
| 5 | 16.7264 | ` Mill` | `proper_noun_mid` | #3,936 (7,063) | Seeboden tọa lạc ở cuối phía tây[** Mill**]stätter See ngay bên |
| 6 | 16.5866 | ` phúc` | `common_word` | #2,762 (11,863) | hai tổ chức đều nêu lên mối lo ngại liên quan[** phúc**] lợi của cầu thủ do các trận đấu |
| 7 | 16.4959 | ` buộc` | `common_word` | #1,097 (44,309) | , Vương Nhậm Trọng từ chức Trần Vĩnh Quý[** buộc**] từ chức  Sau khi cải tổ năm |
| 8 | 16.4776 | ` chí` | `common_word` | #774 (70,732) | . Lãnh thổ rộng lớn của bang khi đó được phân[** chí**] thành tám khu: Acapulco |
| 9 | 16.1305 | ` mình` | `common_word` | #248 (198,497) |  vấn cho tờ tạp chí Worldwide, cô tiết[** mình**] đã thu âm được gần 70 bài hát |
| 10 | 16.0778 | ` tròn` | `common_word` | #2,139 (17,232) |  tự sắc của Giáo hoàng về vấn đề các giám mục[** tròn**] 75 tuổi ( “Imperare |
| 11 | 15.9721 | `oss` | `subword_cont` | #2,246 (15,993) | αλοπολη), ở As[**oss**] và Knid.  Vào thời kỳ |
| 12 | 15.8165 | ` Mú` | `proper_noun_mid` | #7,889 (347) | . Người đứng đầu bang đầu tiên là Melchor[** Mú**]zquiz. Lãnh thổ rộng lớn |
| 13 | 15.7921 | ` vần` | `common_word` | #6,535 (2,269) |  trong Tam Tiên. Sứ mạng của CBGD[** vần**] chưa tiến triển gì nhiều. Vợ |
| 14 | 15.7116 | ` tránh` | `common_word` | #1,810 (21,054) |  lệnh xử lý, Execution Trace Cache[** tránh**] tình trạng lệnh bị chậm trễ khi ch |
| 15 | 15.6872 | ` South` | `proper_noun_mid` | #3,024 (10,428) |  khỏe mạnh hơn và chi phí không cần thiết cho[** South**] Carolina.  Vào ngày 20 tháng 11 |
