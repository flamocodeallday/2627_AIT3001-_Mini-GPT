# Báo cáo Milestone (Tuần 3) — Template ACL

Thư mục này chứa khung LaTeX chuẩn ACL (`acl.sty`, `acl_natbib.bst` từ `acl-org/acl-style-files`) dùng cho báo cáo giữa kỳ (tối đa **4 trang** nội dung, không tính References).

## Cấu trúc thư mục
- `main.tex`: File gốc cấu hình `\usepackage[final]{acl}` (không ẩn danh, A4, hai cột), font Unicode tiếng Việt cho **XeLaTeX** và ghép các mục.
- `references.bib`: File BibTeX dùng chung cho cả nhóm (trích dẫn bằng `\citet{...}` / `\citep{...}`).
- `sections/01_intro_progress.tex`: Phát biểu bài toán, các quyết định 25/11 và bảng tiến độ 3 thành viên.
- `sections/02_data.tex`: **Đã viết hoàn chỉnh (Thành viên 1)** với toàn bộ số liệu kiểm định thực tế của `v1_bpe8192`.
- `sections/03_baselines_gpt.tex`: Khung và bảng so sánh mẫu cho Thành viên 2 (GPT) & Thành viên 3 (n-gram, LSTM).
- `sections/04_challenges_plan.tex`: Khó khăn đã xử lý và kế hoạch Tuần 4–6.

## Cách biên dịch

### Trên Overleaf
1. Nén toàn bộ thư mục `report/milestone/` thành file `.zip` rồi upload lên Overleaf.
2. Vào **Menu $\to$ Compiler** chọn **XeLaTeX** (hoặc **LuaLaTeX**) và **Main document** là `main.tex`.
3. Điền đầy đủ họ tên và mã sinh viên của 3 thành viên trong `main.tex`, bổ sung phần của TV2/TV3 rồi tải PDF đặt tên theo quy định (`NhomXX_DeTai09_Milestone.pdf`).

### Trên máy cá nhân (MiKTeX / TeX Live)
```bash
cd report/milestone
xelatex -interaction=nonstopmode main.tex
bibtex main
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```
