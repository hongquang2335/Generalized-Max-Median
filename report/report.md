# Báo cáo: Generalized Max/Median Filtering

## 1. Giới thiệu

Median Filter là bộ lọc phi tuyến phổ biến trong xử lý ảnh, đặc biệt hiệu quả với nhiễu xung và có khả năng giữ biên tốt hơn lọc trung bình. Tuy nhiên, khi cửa sổ nhỏ thì khả năng khử nhiễu hạn chế, còn khi cửa sổ lớn thì chi tiết ảnh dễ bị làm mờ.

Bài báo **"Generalized Max/Median Filtering"** của Yuan Zou và William T. M. Dunsmuir đề xuất Generalized Max/Median Filter như một mở rộng của Max/Median Filter. Ý tưởng chính là kết hợp các bộ lọc con theo hướng để giữ những cấu trúc định hướng trong ảnh, ví dụ biên và đường sáng.

## 2. Cơ sở lý thuyết

### 2.1 Median Filter

Với mỗi pixel, Median Filter lấy trung vị của các pixel trong cửa sổ lân cận. Bộ lọc này làm giảm nhiễu nhưng có thể làm mất chi tiết nhỏ khi kích thước cửa sổ tăng.

### 2.2 Max/Median Filter

Max/Median Filter dùng nhiều cửa sổ con theo hướng. Mỗi hướng có khả năng bảo toàn một dạng chi tiết cụ thể. Bài báo nhấn mạnh Max/Median Filter có lợi thế khi giữ các đường sáng.

### 2.3 Generalized Max/Median Filter

Với cửa sổ `(2n+1) x (2n+1)`, lấy 4 hướng:

```text
0 độ: ngang
90 độ: dọc
45 độ: chéo chính
135 độ: chéo phụ
```

Trên mỗi hướng, bỏ pixel trung tâm, sắp xếp các giá trị và tính:

```text
S1 = max của phần tử bậc r trên 4 hướng
S2 = max của phần tử bậc (2n-r+1) trên 4 hướng
y(i,j) = median(S1, S2, x(i,j))
```

Tham số `r` thỏa `1 <= r <= n`. Khi `r = n`, GMM trở thành Max/Median Filter. Theo bài báo, với `n = 3`, `r = 2` thường tốt cho mô hình biên; với mô hình đường sáng, `r = 3` tốt cho nhiễu Gaussian và `r = 2` tốt cho nhiễu Laplacian.

## 3. Phương pháp đề xuất

Nhóm đề xuất **Edge-Aware Adaptive Generalized Max/Median Filter**. Phương pháp này giữ công thức GMM nhưng không dùng `r` cố định. Thay vào đó, `r` được chọn theo độ lớn gradient Sobel:

```text
G = sqrt(Gx^2 + Gy^2)
```

Quy tắc:

```text
G > T2          -> r = 1
T1 < G <= T2    -> r = 2
G <= T1         -> r = 3
```

Ý nghĩa:

- Vùng biên hoặc nhiều chi tiết dùng `r` nhỏ để tránh làm mờ.
- Vùng phẳng dùng `r` lớn hơn để khử nhiễu mạnh hơn.
- Vùng trung gian dùng `r = 2`, phù hợp với kết quả bài báo trên mô hình biên.

## 4. Cài đặt

Các file chính:

```text
src/filters.py      Median, Gaussian, Bilateral, Max/Median, GMM, Adaptive GMM, Edge-Aware GMM
src/noise.py        Gaussian, salt-and-pepper, speckle noise
src/metrics.py      MSE, PSNR, SSIM
src/experiment.py   Chạy thí nghiệm và lưu kết quả
src/visualize.py    Tạo contact sheet và biểu đồ SVG
```

## 5. Thực nghiệm

Ảnh thử nghiệm:

```text
synthetic_cameraman
synthetic_coins
synthetic_barbara
```

Nếu muốn dùng ảnh chuẩn như Lena, Cameraman, Barbara, Peppers hoặc Coins, đặt ảnh dạng `.pgm` vào `data/original`.

Loại nhiễu:

```text
Gaussian: sigma = 20
Salt-and-pepper: density = 0.03
Speckle: variance = 0.03
```

Bộ lọc so sánh:

```text
Noisy
Median
Gaussian
Bilateral
Max/Median
Generalized Max/Median
Adaptive GMM
Edge-Aware Adaptive GMM
```

Metric:

```text
MSE
PSNR
SSIM
Runtime
```

### 5.1 Phân tích hình ảnh trực quan

Ngoài PSNR, SSIM và runtime, báo cáo cần có hình so sánh trực quan. Mỗi hình nên gồm:

```text
Ảnh gốc
Ảnh nhiễu
Median
Max/Median
GMM
Adaptive GMM
Edge-Aware GMM
```

Các hình so sánh có nhãn được lưu tại:

```text
data/results/*__compare.svg
```

Gợi ý phân tích:

- Median làm giảm nhiễu rõ, đặc biệt với salt-and-pepper noise, nhưng biên và texture nhỏ thường bị làm mờ.
- Max/Median giữ được các đường sáng và cấu trúc theo hướng tốt hơn Median, nhưng có thể còn nhiễu hạt vì phép max ưu tiên các giá trị sáng.
- GMM cân bằng hơn nhờ tham số `r`, giúp điều chỉnh giữa giữ chi tiết và khử nhiễu.
- Adaptive GMM giữ chi tiết tốt hơn ở vùng texture vì `r` thay đổi theo đặc trưng cục bộ.
- Edge-Aware GMM dùng Sobel để nhận biết biên, nhờ đó vùng biên dùng `r` nhỏ để giữ chi tiết, vùng phẳng dùng `r` lớn hơn để khử nhiễu.

Phần này rất quan trọng vì giảng viên thường nhìn hình kết quả trước khi xem metric. Khi viết báo cáo, nên chọn 2 đến 3 hình tiêu biểu, ví dụ một hình với Gaussian noise, một hình với salt-and-pepper noise và một hình với speckle noise.

### 5.2 Ảnh hưởng của tham số r

Đây là phần liên hệ mạnh nhất với bài báo gốc. Generalized Max/Median Filter khác Max/Median Filter ở việc đưa vào tham số `r`, nên nhóm khảo sát:

```text
r = 1
r = 2
r = 3
```

Kết quả được lưu tại:

```text
data/results/r_survey.csv
data/charts/gmm_psnr_by_r.svg
data/charts/gmm_ssim_by_r.svg
```

Phân tích lý thuyết:

```text
r nhỏ:
    giữ biên và chi tiết tốt hơn
    nhưng khả năng khử nhiễu yếu hơn

r lớn:
    khử nhiễu mạnh hơn
    nhưng dễ làm mờ biên và mất texture

r = 2:
    thường cân bằng tốt nhất giữa khử nhiễu và giữ chi tiết
```

Với kết quả thí nghiệm hiện tại, `r = 2` cho PSNR và SSIM trung bình tốt nhất. Điều này phù hợp với nhận xét của bài báo rằng khi `n = 3`, lựa chọn `r = 2` thường cho kết quả tốt trên mô hình biên.

## 6. Kết luận kỳ vọng

Median Filter khử nhiễu tốt nhưng có xu hướng làm mờ chi tiết. Max/Median Filter giữ đường sáng tốt hơn nhờ cấu trúc theo hướng. Generalized Max/Median Filter linh hoạt hơn vì có tham số `r`. Phương pháp đề xuất Edge-Aware Adaptive GMM tận dụng thông tin biên để chọn `r`, nhờ đó kỳ vọng cân bằng tốt hơn giữa khử nhiễu và bảo toàn chi tiết ảnh.

## 7. Bổ sung thực nghiệm trước khi viết báo cáo

### 7.1 Khảo sát tham số r

Đây là phần thực nghiệm liên quan trực tiếp nhất tới bài báo. Vì bài báo chỉ ra tham số `r` ảnh hưởng đến khả năng giữ biên và đường sáng, nhóm khảo sát:

```text
r = 1
r = 2
r = 3
```

Metric đánh giá:

```text
PSNR
SSIM
```

Kết quả được lưu tại:

```text
data/results/r_survey.csv
data/charts/gmm_psnr_by_r.svg
data/charts/gmm_ssim_by_r.svg
```

Cách viết trong báo cáo: phần này là **đóng góp thực nghiệm chính** của nhóm, vì nhóm không chỉ cài lại thuật toán mà còn kiểm chứng tác động của tham số `r` trên nhiều ảnh và nhiều loại nhiễu.

### 7.2 Runtime

Bảng runtime nên trình bày như sau:

| Method | Runtime (ms) |
|---|---:|
| Median | |
| Max/Median | |
| GMM | |
| Adaptive GMM | |
| Edge-aware GMM | |

Số liệu lấy từ:

```text
data/results/runtime_summary.csv
```

### 7.3 Tách kết quả theo loại nhiễu

Thay vì chỉ báo cáo trung bình toàn bộ, nên tách riêng từng loại nhiễu để trả lời câu hỏi phương pháp phù hợp với loại nhiễu nào.

Gaussian Noise:

| Method | PSNR | SSIM |
|---|---:|---:|
| Median | | |
| Max/Median | | |
| GMM | | |
| Adaptive GMM | | |
| Edge-aware GMM | | |

Salt-and-pepper Noise:

| Method | PSNR | SSIM |
|---|---:|---:|
| Median | | |
| Max/Median | | |
| GMM | | |
| Adaptive GMM | | |
| Edge-aware GMM | | |

Speckle Noise:

| Method | PSNR | SSIM |
|---|---:|---:|
| Median | | |
| Max/Median | | |
| GMM | | |
| Adaptive GMM | | |
| Edge-aware GMM | | |

Số liệu lấy từ:

```text
data/results/by_noise_summary.csv
```

## 8. Thảo luận và hướng cải tiến

Các hướng dưới đây không nhất thiết phải cài đặt trong phạm vi bài tập, nhưng nên đưa vào chương Thảo luận.

### 8.1 Adaptive r tốt hơn

Hiện tại có thể chọn `r` bằng variance hoặc gradient. Trong các nghiên cứu tiếp theo, có thể dùng thêm:

```text
entropy
texture
gradient magnitude
```

Các đặc trưng này giúp phân biệt vùng phẳng, vùng texture và vùng biên tốt hơn.

### 8.2 Mở rộng số hướng

Bài báo dùng 4 hướng:

```text
0 độ, 45 độ, 90 độ, 135 độ
```

Có thể mở rộng lên 8 hoặc 12 hướng để bảo toàn đường cong, đường xiên và cấu trúc mảnh tốt hơn. Nhược điểm là runtime tăng.

### 8.3 Weighted Direction

Thay vì lấy `max(.)` trực tiếp giữa các hướng, có thể gán trọng số cho từng hướng dựa trên độ ổn định:

```text
w_k = 1 / (var_k + epsilon)
```

Sau đó dùng weighted max hoặc weighted median. Hướng có variance thấp thường ổn định hơn và ít nhiễu hơn.

### 8.4 Adaptive Window

Hiện GMM thường dùng cửa sổ cố định, ví dụ `7x7` khi `n = 3`. Có thể cho thuật toán tự chọn:

```text
3x3
5x5
7x7
```

Vùng nhiều chi tiết dùng cửa sổ nhỏ, vùng phẳng hoặc nhiều nhiễu dùng cửa sổ lớn.

## 9. Phân công nhóm 4 người

```text
Người 1: Lý thuyết Median Filter, Max/Median Filter, order statistics.
Người 2: Thuật toán GMM, giải thích S1, S2, r và pseudocode.
Người 3: Cải tiến adaptive/edge-aware, công thức Sobel và lý do chọn r.
Người 4: Code, thực nghiệm, metric, hình ảnh kết quả.
```
