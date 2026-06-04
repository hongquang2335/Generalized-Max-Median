# Phan tich hinh anh truc quan

Nen chon 1 den 3 file `*_compare.svg` trong thu muc `data/results` de dua vao bao cao. Moi hinh gom:

```text
Original
Noisy
Median
Gaussian
Bilateral
Max/Median
GMM
Adaptive GMM
Edge-aware GMM
```

Goi y nhan xet:

- Median lam giam nhieu ro, dac biet voi salt-and-pepper noise, nhung bien va texture nho co xu huong bi lam mem.
- Max/Median giu duoc cac cau truc sang theo huong tot hon Median, nhung co the con nhieu hat nhieu vi phep max de uu tien duong sang.
- GMM can bang hon Max/Median nho tham so r, giup dieu chinh muc do bao toan chi tiet va khu nhieu.
- Adaptive GMM chon r theo dac trung cuc bo, nen co kha nang giu texture tot hon o vung co bien thien.
- Edge-aware GMM dung Sobel de nhan dien bien: vung bien dung r nho de giu chi tiet, vung phang dung r lon hon de khu nhieu.

Nen tranh ket luan chi dua tren PSNR/SSIM. Mot phuong phap co PSNR cao hon chua chac nhin tu nhien hon neu lam mat bien, mat texture hoac tao artifact.
