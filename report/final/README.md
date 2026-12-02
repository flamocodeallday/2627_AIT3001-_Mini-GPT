# Báo cáo Cuối kỳ (8 trang) — Template ACL

Thư mục này chứa khung LaTeX chuẩn ACL (`acl.sty`, `acl_natbib.bst` từ `acl-org/acl-style-files`) cho báo cáo cuối kỳ của Đề tài 9 (tối đa **8 trang** nội dung chính, không tính `References`, `Giới hạn (Limitations)`, `Đóng góp của thành viên` và `Appendix`).

## Cấu trúc thư mục
- `main.tex`: File gốc cấu hình `\usepackage[final]{acl}` (A4, hai cột, 11pt), font Unicode tiếng Việt cho **XeLaTeX** và nạp từng mục từ `sections/`.
- `references.bib`: File BibTeX dùng chung cho cả nhóm (trích dẫn bằng `\citet{...}` / `\citep{...}`).
- `sections/01_introduction.tex`: **Đã hoàn chỉnh** (động lực, phát biểu bài toán đầu vào/đầu ra, tóm tắt 4 đóng góp).
- `sections/02_related_work.tex`: **Đã hoàn chỉnh** (chỉ trích dẫn các tài liệu trong danh mục nhóm đã đọc).
- `sections/03_method.tex`: **Đã hoàn chỉnh phần Dữ liệu & `CustomBPE` + bảng tự cài/thư viện**; chứa khung `[TBD]` cho phần Mini-GPT (TV2) và Baseline $n$-gram/LSTM (TV3).
- `sections/04_experiments.tex`: **Đã hoàn chỉnh phần Dữ liệu, Kiểm định chất lượng, Lựa chọn Vocab & Tập con Data Scaling** với số liệu Colab Pro thật; chứa khung `[TBD]` cho siêu tham số huấn luyện và bảng kết quả chính.
- `sections/05_analysis.tex`: Khung kết quả cho Model Scaling (TV3), Data Scaling (TV1/TV2), Ablation kiến trúc/vocab, Sampling (`distinct-n`, `rep-n`) và Phân tích lỗi.
- `sections/06_conclusion_limitations.tex`: Khung Kết luận, mục bắt buộc `Giới hạn (Limitations)` (đã điền sẵn phần giới hạn dữ liệu) và bảng bắt buộc `Đóng góp của thành viên`.

## Cách biên dịch

### Trên Overleaf
1. Nén thư mục `report/final/` thành `.zip` rồi upload lên Overleaf.
2. Chọn **Compiler = XeLaTeX** (hoặc LuaLaTeX) và **Main document = `main.tex`**.
3. Xuất PDF đặt tên đúng quy định `NhomXX_DeTai09.pdf`.

### Trên máy cá nhân (MiKTeX / TeX Live)
```bash
cd report/final
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```
