# Kiến trúc

Python 3.11, CPU. numpy cho lõi; Pillow, onnxruntime (u2netp), OpenCV-headless import lazy.

```
studio/
  quality.py    điểm mờ (phương sai Laplacian), thống kê phơi sáng (đã có)
  segment.py    (sẽ có) tách nền u2netp / GrabCut
  compose.py    (sẽ có) nền trắng, căn giữa, vuông 1:1, ≥ 800 px
  listing.py    (sẽ có) tiêu đề/thuộc tính/mô tả + luật kiểm tiêu đề
  evaluate.py   (sẽ có) P/R chất lượng, IoU, độ đúng thuộc tính
app/            (sẽ có) FastAPI + HTML/JS
reports/
```
Cache ngoài repo: `STUDIO_CACHE`, mặc định `~/.cache/shop-listing-studio`.
