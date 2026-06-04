# Generalized Max/Median Filtering

Project này cài đặt lại và mở rộng bài báo **"Generalized Max/Median Filtering"** của Yuan Zou và William T. M. Dunsmuir. Bài báo định nghĩa Generalized Max/Median Filter (GMM) như một mở rộng của Max/Median Filter, dùng các bộ lọc con theo hướng để giữ chi tiết ảnh như biên và đường sáng trong khi khử nhiễu.

## Nội dung đã xây dựng

- `Median Filter`
- `Gaussian Filter` và `Bilateral Filter` để so sánh
- `Max/Median Filter`
- `Generalized Max/Median Filter`
- `Adaptive Generalized Max/Median Filter`
- `Edge-Aware Adaptive Generalized Max/Median Filter` dùng Sobel để chọn tham số `r`
- Sinh nhiễu Gaussian, salt-and-pepper, speckle
- Tính MSE, PSNR, SSIM và runtime
- Chạy thí nghiệm, lưu ảnh kết quả, bảng CSV và biểu đồ SVG

## Ý chính từ bài báo

Bài báo dùng cửa sổ vuông kích thước `(2n+1) x (2n+1)` quanh pixel `(i,j)`, lấy 4 đoạn thẳng theo các hướng ngang, dọc, chéo chính và chéo phụ. Với mỗi hướng, các giá trị được sắp xếp theo thứ tự. GMM tạo hai giá trị:

```text
S1 = max của phần tử bậc r trên 4 hướng
S2 = max của phần tử bậc (2n-r+1) trên 4 hướng
output = median(S1, S2, pixel trung tâm)
```

Khi `r = n`, GMM trở về Max/Median Filter. Bài báo chỉ ra GMM có khả năng giữ biên và đường sáng; với thí nghiệm `n = 3`, `r = 2` thường cho kết quả tốt trên mô hình biên, còn `r = 2` hoặc `r = 3` tốt trên mô hình đường sáng tùy loại nhiễu.

## Cải tiến của nhóm

Phương pháp đề xuất là **Edge-Aware Adaptive Generalized Max/Median Filter**. Thay vì dùng một `r` cố định như bài báo gốc, thuật toán dùng độ lớn gradient Sobel:

```text
G = sqrt(Gx^2 + Gy^2)
```

Quy tắc chọn:

```text
G > T2          -> r = 1
T1 < G <= T2    -> r = 2
G <= T1         -> r = 3
```

Vùng biên dùng `r` nhỏ để giữ chi tiết, vùng phẳng dùng `r` lớn hơn để khử nhiễu mạnh hơn. Đây là hướng mở rộng trực tiếp từ nhận xét của bài báo rằng giá trị `r` ảnh hưởng đến khả năng giữ biên/đường sáng.

## Cấu trúc

```text
data/
  original/
  noisy/
  results/
  charts/
src/
  filters.py
  noise.py
  metrics.py
  image_io.py
  experiment.py
  visualize.py
report/
  report.md
README.md
requirements.txt
```

## Cách chạy

```powershell
python -m src.experiment --n 3 --r 2
```

Nếu `data/original` chưa có ảnh `.pgm`, chương trình tự sinh 3 ảnh thử nghiệm tổng hợp mô phỏng cameraman, coins và barbara để có thể chạy ngay.

Kết quả chính:

- `data/noisy/*.pgm`: ảnh nhiễu
- `data/results/*.pgm`: ảnh sau lọc và contact sheet so sánh
- `data/results/*__compare.svg`: hình so sánh trực quan có nhãn để đưa vào báo cáo
- `data/results/metrics.csv`: MSE, PSNR, SSIM, runtime
- `data/results/by_noise_summary.csv`: PSNR/SSIM trung bình tách theo từng loại nhiễu
- `data/results/runtime_summary.csv`: runtime trung bình theo millisecond
- `data/results/r_survey.csv`: khảo sát tham số `r = 1, 2, 3`
- `data/results/visual_analysis.md`: gợi ý phân tích hình ảnh trực quan
- `data/charts/average_psnr.svg`: biểu đồ PSNR trung bình
- `data/charts/gmm_psnr_by_r.svg`: biểu đồ PSNR theo `r`
- `data/charts/gmm_ssim_by_r.svg`: biểu đồ SSIM theo `r`

## Bổ sung trước khi viết báo cáo

### 1. Khảo sát tham số r

Đây là phần liên quan trực tiếp nhất tới bài báo, vì GMM khác Max/Median Filter chủ yếu ở tham số `r`. Chương trình tự chạy:

```text
r = 1
r = 2
r = 3
```

và đánh giá bằng PSNR, SSIM. Kết quả nằm trong `data/results/r_survey.csv`, biểu đồ nằm trong:

```text
data/charts/gmm_psnr_by_r.svg
data/charts/gmm_ssim_by_r.svg
```

Phần này có thể viết là **đóng góp thực nghiệm chính** của nhóm: kiểm chứng ảnh hưởng của `r` trên nhiều ảnh và nhiều loại nhiễu.

### 1b. Phân tích hình ảnh trực quan

Chương trình tạo thêm các file `data/results/*__compare.svg`, mỗi file gồm ảnh gốc, ảnh nhiễu và kết quả của các bộ lọc. Khi viết báo cáo, nên chọn 2-3 hình tiêu biểu và nhận xét:

```text
Median làm mờ biên.
Max/Median giữ đường sáng tốt hơn nhưng có thể còn nhiễu.
GMM cân bằng hơn nhờ tham số r.
Adaptive GMM giữ chi tiết tốt hơn ở vùng texture.
Edge-Aware GMM giữ biên tốt hơn nhờ dùng Sobel để chọn r.
```

### 2. Runtime

Bảng runtime được xuất ra `data/results/runtime_summary.csv` với các phương pháp:

```text
Median
Max/Median
GMM
Adaptive GMM
Edge-Aware Adaptive GMM
```

Đơn vị là millisecond, lấy trung bình trên toàn bộ ảnh và loại nhiễu.

### 3. Tách kết quả theo loại nhiễu

File `data/results/by_noise_summary.csv` cho biết PSNR/SSIM trung bình của từng method trên từng loại nhiễu:

```text
Gaussian noise
Salt-and-pepper noise
Speckle noise
```

Phần này dùng để trả lời câu hỏi: phương pháp nào tốt với loại nhiễu nào.

## Hướng cải tiến để thảo luận

Các hướng dưới đây nên đưa vào chương Thảo luận, không nhất thiết phải cài đặt:

- **Adaptive r tốt hơn**: ngoài variance/gradient, có thể dùng entropy, texture hoặc gradient magnitude để chọn `r`.
- **Nhiều hướng hơn**: bài báo dùng 4 hướng, có thể mở rộng 8 hoặc 12 hướng để giữ đường cong và đường xiên tốt hơn.
- **Weighted Direction**: thay phép `max(.)` bằng weighted max hoặc weighted median dựa trên độ ổn định của từng hướng.
- **Adaptive Window**: thay cửa sổ cố định `7x7` bằng chọn tự động `3x3`, `5x5`, `7x7` theo vùng ảnh.

## Gợi ý báo cáo

Nên nhấn mạnh:

- Median Filter khử nhiễu tốt nhưng dễ làm mờ chi tiết.
- Max/Median Filter giữ các đường sáng tốt hơn Median nhờ kết hợp các hướng.
- Generalized Max/Median Filter linh hoạt hơn nhờ tham số `r`.
- Edge-Aware Adaptive GMM cân bằng tốt hơn giữa khử nhiễu và giữ biên vì chọn `r` theo gradient ảnh.
