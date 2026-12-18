# Báo cáo Cuối kỳ (8 trang) — Template ACL

Biên dịch bằng **XeLaTeX + BibTeX** tại thư mục `report/final/` (hoặc nén thư mục upload lên Overleaf, chọn **Compiler = XeLaTeX**, **Main document = `main.tex`**):

```bash
cd report/final
xelatex -interaction=nonstopmode main.tex && bibtex main && xelatex -interaction=nonstopmode main.tex && xelatex -interaction=nonstopmode main.tex
```
