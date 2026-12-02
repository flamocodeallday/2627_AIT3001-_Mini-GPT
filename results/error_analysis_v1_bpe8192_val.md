# Phân tích Lỗi So sánh 3 Mô hình (v1_bpe8192 - val, ctx=512)

- **Số đoạn phân tích:** 200 đoạn rải đều (102,400 tokens)
- **Phần cứng:** `cuda:Tesla T4` | **Git commit:** `f13fddf` (dirty=False)

## 1. Loss trung bình theo vị trí trong ngữ cảnh (Context Position Buckets)

| Model | Overall NLL | Sample PPL | 1-4 | 5-16 | 17-64 | 65-128 | 129-256 | 257-512 |
|---|---|---|---|---|---|---|---|---|
| ngram_kn_n4 | 4.8650 | 129.67 | 5.5275 | 4.7650 | 4.8732 | 4.9052 | 4.8440 | 4.8581 |
| lstm_l3_h1024 | 3.8802 | 48.43 | 4.8110 | 4.1389 | 3.9126 | 3.8841 | 3.8464 | 3.8633 |
| gpt_main_30m | 2.8354 | 17.04 | 4.4098 | 3.4979 | 3.1071 | 2.8958 | 2.7835 | 2.7396 |

## 2. Loss trung bình theo nhóm loại Token

| Token Category | Count | ngram_kn_n4 | lstm_l3_h1024 | gpt_main_30m |
|---|---|---|---|---|
| vietnamese_non_ascii | 57,555 | 4.6802 | 3.7906 | 2.8992 |
| ascii_word | 30,925 | 5.6263 | 4.5402 | 3.0276 |
| digit_punct | 13,805 | 3.9168 | 2.7798 | 2.1390 |
| eos | 115 | 6.3998 | 3.2798 | 2.8010 |

## 3. Đoạn minh họa GPT vượt LSTM nhiều nhất (ngữ cảnh dài)

1. **Chunk #100** | GPT=1.0835, LSTM=4.0480 (gap=+2.9646):
   > ), nhà thực vật học và cổ sinh vật học người Đức. Các loài Goeppertia ackermannii (Körn.) Borchs. & S.Suárez Goeppertia acuminata (Steyerm.) Borchs. & S.Suárez Goeppertia aemula (Körn.) Borchs. & S.Suárez Goeppertia affinis (Fenzl ex Regel) Borchs. & S.Suárez Goeppertia albertii (L.H.Bailey & Raffill) Borchs. & S.Suárez Goeppertia albovaginata (K.Koch & Lind...

2. **Chunk #152** | GPT=2.0066, LSTM=4.0969 (gap=+2.0903):
   > amera sau 24 MP, 16 MP / 24 MP Pin 3.700 mAh Cảm biến dấu vân tay Samsung Galaxy A7 (2018) Màn hình vô cực Super AMOLED FHD+ 6.0" (2.220 x 1.080 điểm) Android 8.0 (Oreo) (Hiện tại: Android 10 Q) Samsung Exynos 7885 Octa ROM 64 GB / RAM 4 GB Camera chính 24 MP, 8 MP góc rộng, xóa phông 5 MP Camera trước 24 MP Pin 3.300 mAh Cảm biến vân tay, Always-on-Display,...

3. **Chunk #17** | GPT=3.4079, LSTM=5.2396 (gap=+1.8318):
   > hào 1 (hào sơ) Lần 1 Trả một que vào hộp (hộp dùng để đựng các que bói), chỉ dùng 49 que bói thôi. Chia đại thành 2 mớ bất kỳ, đặt mỗi mớ vào một cái khay (Ta gọi A là mớ que bên trái, B là mớ que bên phải) Lấy một que ở mớ B kẹp vào kẽ ngón 3 và ngón 4 tay trái. Tay phải tách mớ A thành từng đợt 4 que, sao cho số que dư còn lại là ≤ 4 (ít hơn hoặc bằng 4). ...

4. **Chunk #181** | GPT=1.4339, LSTM=3.2441 (gap=+1.8102):
   > Lička muốn anh trở lại theo dạng cho mượn. Brożek đã đoạt danh hiệu Ekstraklasa mùa 2004–05 cùng Wisła Kraków. Ở mùa 2005–06 anh bắt đàu chơi thường xuyên trên đội một của Wisła Kraków. Sau đó, anh ghi được 13 bàn sau 30 trận. Ở mùa 2006–07 Brożek chơi cực hay tại Cúp UEFA, anh ghi 4 bàn trong các trận vòng bảng gặp AS Nancy, FC Basel và Feyenoord Rotterdam....

5. **Chunk #192** | GPT=2.9433, LSTM=4.6726 (gap=+1.7292):
   > ocactus – Micranthocereus – Monvillea – Praecereus – Uebelmannia – Yavia Echinocereeae (Acanthocereus thuộc Hylocereeae) –Austrocactus – Bergerocactus – Carnegiea – Castellanosia – Cephalocereus – Corryocactus – Dendrocereus – Echinocereus – Escontria – Eulychnia – Jasminocereus – Lemaireocereus – Leptocereus – Lophocereus – Mitrocereus – Myrtillocactus – Ne...

## 4. Đoạn khó nhất với GPT (tên riêng / số liệu / thuật ngữ hiếm)

1. **Chunk #70** | GPT=4.5484:
   > trần tục, khiến Hải Thượng Lãn Ông Lê Hữu Trác miêu tả đầy thán phục trong Thượng kinh ký sự: Đi tới cổng phủ, quan truyền mệnh dẫn qua hai lần cửa nữa rồi rẽ về phía trái. Tôi ngẩng đầu nhìn, thấy bốn bề tám phía chỗ nào cũng có cây cối um tùm, chim kêu ríu rít, trăm hoa đua nở, gió thoảng hương trời. Hành lang, lan can quanh co, tiếp nối song song. Người g...

2. **Chunk #47** | GPT=4.4244:
   > , một nhóm triều thần bài ngoại sợ ông về sau lên ngôi lại nhiễm văn minh Tây phương, nên lấy làm hiềm nghi và không muốn cho ông kế vị...Và giáo sư cũng đã dẫn chứng về tài văn, tài võ của Hồng Bảo như sau: Xuân nhật phòng...đắc thi nhất thủ. Dịch:(Ngày xuân đến thăm... được một bài thơ) Chầu về chẳng kể bóng chiều tàn,Thả bộ đến nhà để hỏi han. Nhớ buổi Bắ...

3. **Chunk #139** | GPT=4.3540:
   > , người đó nói rằng đã sống ở Dương Châu nhiều năm; khi hỏi về việc quân Đại Thanh phá thành, người đó nói: "Tao trốn thoát khỏi thành, vì biết đại họa sẽ đến. Lúc đầu, Dương Nhân úy Cao Kiệt cướp bóc dâm ô, người trong thôn kiêng sợ bèn vào thành ở; sau thủy thổ không thuận lợi, muốn ra khỏi thành；Giang Đô lệnh không cho, mới ở vào trong thành. Sau, Đại Tha...

4. **Chunk #135** | GPT=4.0853:
   > sư, ban thêm các thứ vàng, lụa. Trực vỗ đùi than rằng: “Việc lớn như thế này, lại bị một tên Man tù phá hoại, bọn ta thẹn chết mất!” Triều đình cho rằng Trực lớn tuổi, mệnh cho Hà Văn Uyên làm thượng thư để giúp ông; Văn Uyên rời chức, lại mệnh cho Vương Cao, thành ra bộ Lại có 2 thượng thư. Trực làm thượng thư được 14 năm, tuổi càng cao, danh càng trọng, đư...

5. **Chunk #32** | GPT=4.0739:
   > còn nửa kia (mặt xấu) là lão Ôkô Na độc ác tác oai tác quái. Hiệu trưởng N'Trang Long đã tiết lộ cho bọn trẻ biết nguyên nhân sau xa của bi kịch này chính là do cuộc gặp gỡ giữa CNNLC và Đại phù thủy Păng Sur, một nhân vật trong Tam Tiên. Sứ mạng của CBGD vần chưa tiến triển gì nhiều. Vợ chồng K'Rahlan và Ka Ming tạm thời chưa lộ mặt để còn thực hiện nhiệm v...

## 5. Mẫu văn bản sinh đối chiếu (Greedy & Top-p 0.95, T=0.8)

### Prompt: `Việt Nam là` — `greedy`
- **ngram_kn_n4** (`rep3=0.806`): Việt Nam là nước có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các
- **lstm_l3_h1024** (`rep3=0.419`): Việt Nam là một trong những nước có nguồn gốc từ Việt Nam.

Các quốc gia Việt Nam
Tại Việt Nam, Việt Nam có nhiều loại nước khác nhau, có nhiều loại nước khác nhau, có nhiều loại nước khác nhau, có nhiều loại nước khác nhau, có nhiều loại nước khác nhau.

Các loại nước này
- **gpt_main_30m** (`rep3=0.339`): Việt Nam là một trong những nước có nhiều người Việt Nam sinh sống và làm việc tại Việt Nam.

Lịch sử
Theo các tài liệu của Việt Nam, Việt Nam có khoảng 100.000 người Việt Nam sinh sống tại Việt Nam.

Theo các tài liệu của Việt Nam, Việt Nam có khoảng 100.000 người Việt

### Prompt: `Việt Nam là` — `top_p_0.95_T0.8`
- **ngram_kn_n4** (`rep3=0.000`): Việt Nam là côn đồ, phải chạy trốn khỏi kẻ đã xâm nhập vào đất liền, và phân lập đạt 8.797 ft (1,1 triệu tấn). Lực lượng công an đã phá tan quân Kim của Ngột Truật. Ngột Truật lại dẫn quân về.
Bài hát chính thức của Bắc triều, bắt đầu từ hai
- **lstm_l3_h1024** (`rep3=0.016`): Việt Nam là loại lớn nhất trong lịch sử Việt Nam và cũng là nơi cho tổ chức các cuộc thám hiểm và sinh hoạt của Việt Nam.

Một nghiên cứu sinh học đã dẫn tới kết quả của nghiên cứu hình sự - từ nguồn gốc của nghiên cứu về các sinh vật học, trong đó có khoa học gần như Trung Quốc
- **gpt_main_30m** (`rep3=0.000`): Việt Nam là một loại thủy tinh có đường kính khoảng và có độ chính xác cao. Nó cũng có thể được tìm thấy trong quang phổ hồng ngoại, nhưng có khả năng là hiếm và hiếm.<|endoftext|>Youssou - từ Hán Việt:

Thành phố Yuenoe, tỉnh Quảng Đông (Trung Quốc) từ

### Prompt: `Hà Nội là thủ đô` — `greedy`
- **ngram_kn_n4** (`rep3=0.000`): Hà Nội là thủ đô của nước Việt Nam Dân chủ Cộng hòa và Cộng hòa miền Nam Việt Nam.

Năm 2018, Microsoft đã phát hành một bộ tem về ông vào năm 1968, ông được cử làm Tư lệnh Quân đoàn II QLVNCH. Và nó cũng là một trong những người đầu tiên sử dụng thuật ngữ "kinh tế
- **lstm_l3_h1024** (`rep3=0.129`): Hà Nội là thủ đô của tỉnh Quảng Trị.

Ngày 1 tháng 1 năm 2009, Chính phủ ban hành Nghị định số 8/2007/NĐ-CP về việc thành lập thị trấn Tân Phú trên cơ sở toàn bộ diện tích và dân số của xã Tân Phú.

Ngày 1 tháng 12 năm 2009, Chính phủ ban
- **gpt_main_30m** (`rep3=0.065`): Hà Nội là thủ đô của Việt Nam.

Lịch sử
Ngày 1 tháng 1 năm 1975, Bộ trưởng Bộ Nội vụ ban hành Quyết định số 319-NV về việc thành lập thị xã Đông Hà, thị xã Đông Hà được thành lập trên cơ sở tách một phần diện tích và dân số của thị xã Đông Hà.

### Prompt: `Hà Nội là thủ đô` — `top_p_0.95_T0.8`
- **ngram_kn_n4** (`rep3=0.000`): Hà Nội là thủ đô của Quốc hội liên bang cung cấp thông tin về những ma trận nhỏ hơn.

Motets

BWV23 của Liên Xô.
1967 – Gerhard Schröter. Schrödinger, bác sĩ và nhà soạn nhạc người Việt Nam (s. 1915)
1905 – Har
- **lstm_l3_h1024** (`rep3=0.000`): Hà Nội là thủ đô của lực lượng vũ trang nhân dân Việt Nam.

Tiểu sử
Sớm sinh ngày 30 tháng 11 năm 1952 tại làng Trường Sa, huyện Kim Sơn, tỉnh Quảng Tây. Ông lớn lên ở quê nhà bà, cha con ruột hai cha ông, cậu con gái, Đỗ Thị Hương. Trong gia đình
- **gpt_main_30m** (`rep3=0.048`): Hà Nội là thủ đô của Singapore, Việt Nam.

Lịch sử

Ryan Cabin được biết đến với tên gọi Gianluca Cabin, được sinh ra ở làng cổ Gianluca, nay thuộc phường Trung Hòa, quận Hoàn Kiếm, Hà Nội, là con gái của cựu Tổng giám mục Trần Hữu Trang

### Prompt: `Chiến tranh thế giới thứ hai` — `greedy`
- **ngram_kn_n4** (`rep3=0.694`): Chiến tranh thế giới thứ hai: Quân đội Nhân dân Việt Nam, có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có thể được sử dụng để chỉ các loại bia này có
- **lstm_l3_h1024** (`rep3=0.613`): Chiến tranh thế giới thứ hai.

Chiến tranh thế giới thứ nhất
Chiến tranh thế giới thứ nhất bùng nổ, Chiến tranh thế giới thứ nhất bùng nổ. Chiến tranh thế giới thứ hai bùng nổ, và Chiến tranh thế giới thứ hai bùng nổ. Chiến tranh thế giới thứ hai bùng nổ, và Chiến tranh thế giới thứ hai bùng nổ
- **gpt_main_30m** (`rep3=0.887`): Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai, Chiến tranh thế giới thứ hai,

### Prompt: `Chiến tranh thế giới thứ hai` — `top_p_0.95_T0.8`
- **ngram_kn_n4** (`rep3=0.000`): Chiến tranh thế giới thứ hai: Quân đội Nhân dân Triều Tiên tại Nhật Bản. Hiện nay có 20.000 m³/ngày. Năng lực cạnh tranh cấp tỉnh của Việt Nam Dân chủ Cộng hòa.

Sau khi tình hình biên giới của Vân Môn Văn Yển, một trong những cuộc tấn công này đã được sử dụng để tổng hợp
- **lstm_l3_h1024** (`rep3=0.016`): Chiến tranh thế giới thứ hai, lực lượng vũ trang Mỹ đầu hàng và đại diện quân cho quân đội Liên minh Đức và quân đội Liên Xô.

Những thay đổi lực lượng

Kể từ khi chiến tranh kết thúc, chiến tranh của Hitler từ ngày 25 tháng 12 năm 1915 đến giữa ngày nay đến ngày nay vẫn có mối quan hệ từ
- **gpt_main_30m** (`rep3=0.048`): Chiến tranh thế giới thứ hai, lực lượng quân đội Ý khởi đầu và bắt đầu cuộc xung đột giữa các cường quốc chủ động và lực lượng Đồng Minh trong Chiến tranh thế giới thứ hai. Quân Ý chiếm đóng Venezia vào ngày 30 tháng 8 năm 1944.

Azra (1944–1953)

Azra (

### Prompt: `Trí tuệ nhân tạo là` — `greedy`
- **ngram_kn_n4** (`rep3=0.000`): Trí tuệ nhân tạo là một trong những người đầu tiên sử dụng thuật ngữ "kinh tế chính trị học, vật lý, giải thưởng Nobel người Mỹ (m. 2007)
1920 – Tony Blair, thủ tướng của Nhật Bản, Hàn Quốc, thành viên nhóm nhạc EXO người Hàn Quốc
1981 –
- **lstm_l3_h1024** (`rep3=0.097`): Trí tuệ nhân tạo là một trong những người có ảnh hưởng nhất trong lịch sử.

Sự nghiệp
Năm 2007, ông được bầu làm Ủy viên Ban Chấp hành Trung ương Đảng Cộng sản Việt Nam khóa XIII, Phó Chủ tịch Hội đồng nhân dân tỉnh Quảng Ninh.

Tháng 7 năm 2016, ông được bầu làm Ủy viên Ban
- **gpt_main_30m** (`rep3=0.355`): Trí tuệ nhân tạo là một trong những yếu tố quan trọng trong việc tạo ra các công nghệ mới.

Các công nghệ mới
Các công nghệ mới có thể được sử dụng để tạo ra các công nghệ mới, chẳng hạn như công nghệ sinh học, công nghệ sinh học, công nghệ sinh học, công nghệ sinh học, công nghệ

### Prompt: `Trí tuệ nhân tạo là` — `top_p_0.95_T0.8`
- **ngram_kn_n4** (`rep3=0.000`): Trí tuệ nhân tạo là thiết lập cơ sở cho tạp kịch Nguyên sau đó là lá cờ vàng ba sọc đỏ và trắng. Có thể trao đổi dữ liệu với các quốc gia Đông Âu và bằng lòng với công viên và vườn hoa Chí Linh, Hồ Hoàn Kiếm, Hà Nội, và tuyên bố rằng đối với một số người Trung Quốc có 10
- **lstm_l3_h1024** (`rep3=0.000`): Trí tuệ nhân tạo là loại hình thứ hai của bộ phim với thời đại đồ họa cho một số nhân vật khác trong bộ phim, họ thường dựa trên những câu chuyện về sinh vật học hoặc cổ điển của xã hội. Phim có lẽ trong hồi ức này đã có một chiến thắng trong việc thu hút sự chú ý của các nhân vật
- **gpt_main_30m** (`rep3=0.000`): Trí tuệ nhân tạo là loại khoa học xuất sắc nhất.
Về đại học, cho đến nay, khi biết di tích và di tích, thì bằng đại học có thể xếp hạng các chuyên ngành cao hơn (mức độ di tích từ nguồn trên xuống dưới; áp dụng cho các ngành, trường đại học và cao đẳng); hoặc bằng

### Prompt: `Sông Mekong bắt nguồn từ` — `greedy`
- **ngram_kn_n4** (`rep3=0.000`): Sông Mekong bắt nguồn từ tiếng Hán được viết bằng tiếng Pháp, tiếng Anh: The Life, xb tháng 8 năm 1945, ông được cử làm Tư lệnh Quân đoàn II QLVNCH. Và nó cũng là một trong những người đầu tiên sử dụng thuật ngữ "kinh tế chính trị học, vật lý, giải thưởng Nobel người
- **lstm_l3_h1024** (`rep3=0.742`): Sông Mekong bắt nguồn từ sông Nile.

Sông chảy qua các vùng đất thấp, sông chảy qua các vùng đất thấp, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông, sông
- **gpt_main_30m** (`rep3=0.935`): Sông Mekong bắt nguồn từ dãy núi cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên cao nguyên

### Prompt: `Sông Mekong bắt nguồn từ` — `top_p_0.95_T0.8`
- **ngram_kn_n4** (`rep3=0.000`): Sông Mekong bắt nguồn từ ngữ âm tiếng Hán của Mexico có FC ở Bắc Cực vào mùa đông.

Motets

BWV23 của Liên Xô.
1967 – Gerhard Schröter. Schrödinger, bác sĩ và nhà soạn nhạc người Việt Nam (s. 1915)
1905 – Har
- **lstm_l3_h1024** (`rep3=0.000`): Sông Mekong bắt nguồn từ một vùng vùng núi ngầm phía bắc sông và đại dương Maluki. Tại khu vực phía tây của huyện Okinawa, Ibaya có diện tích 11.831 km² (1.126 mi²) trên các đảo; hai đảo Ōodo, Tucriusa, Kalat
- **gpt_main_30m** (`rep3=0.000`): Sông Mekong bắt nguồn từ Sukarno, phía bắc thành phố Tam Điệp, tỉnh Lâm Đồng.

Khí hậu
Borneo có khí hậu cận nhiệt đới ẩm (phân loại khí hậu Köppen Cfa). Nhiệt độ trung bình hàng năm trong các tháng nóng nhất là 23,7 °C. Tháng ấm nhất
