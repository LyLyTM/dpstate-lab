# dpstate-lab

Mô phỏng chính xác quy mô nhỏ của **rò rỉ trạng thái số học xuyên bước
trong huấn luyện DP-SGD mixed-precision**, dựa trên abstract của
arXiv:2612.32043 (Daniel Commey, nộp 19/12/2026): DP-SGD giới hạn ảnh
hưởng của một bản ghi bằng clipping gradient từng ví dụ ở ngưỡng `C` cộng
nhiễu Gaussian, nhưng các công thức FP8/NVFP4/FP16 có thể giữ thống kê
chưa clip, chưa thêm nhiễu ngoài transcript đã hạch toán — ring buffer
amax trễ, loss scale động, hoặc một scale per-tensor dùng chung cả
minibatch. Một bản ghi ở bước 0 đổi scaling trên các batch lành tính tới
`H_buf` bước sau, phá clipping và khuếch đại subsampling; tác giả chứng
minh hồ sơ riêng tư Gaussian chính xác cho transcript đóng băng và cận
dưới `Omega(sqrt(H_buf))`, đo trên GPU `R_hidden/C = 2,773` (FP8 trễ,
`H_buf=128`; `7,842` ở 1024) và `6,416` (NVFP4 trễ, 128), epsilon
subsampled `q=0,01` phình `602,5×`, AUC kiểm toán LLR `0,744`/`0,820`,
`0,922` với `theta_1` dùng chung so `0,477` null, còn FP8 per-row không
trạng thái (RowWise) rò rỉ `0,000`.

Lab này chỉ đọc abstract nên phần dưới là **tái dựng tường minh**, không
tuyên bố tái lập chứng minh/số liệu GPU của tác giả:

- **Lưới lượng tử hoá hữu tỉ**: scale `s`, `levels` bậc mantissa, giá trị
  biểu diễn được `k·s/levels`, làm tròn gần nhất (hoà ra xa 0), bão hoà
  tại `±s`. Mọi độ tách (separation) là `Fraction` chính xác; số thực
  chỉ ở hồ sơ Gaussian/AUC/entropy.
- **Amax trễ**: scale của một bước là amax lớn nhất trong ring buffer
  `H` bước trước; bản ghi bước 0 cố định lưới thô cho `H` bước lành tính
  tiếp theo. Biến thể: amax suy giảm mũ, cap amax trước khi vào buffer,
  flush buffer định kỳ.
- **Scale dùng chung**: một scale per-tensor cho cả minibatch — một bản
  ghi làm thô lưới của mọi hàng lành tính trong cùng bước.
- **Loss scale động**: overflow giảm nửa loss scale (bước lưới hiệu dụng
  gấp đôi), nhân đôi lại sau `K` bước sạch liên tiếp kiểu GradScaler.
- **RowWise không trạng thái**: scale từng hàng lấy từ chính hàng đó.
- **Hồ sơ riêng tư**: transcript đóng băng là cơ chế Gaussian với
  `mu = R/sigma`; một lần kích hoạt duy nhất với xác suất `q` là mixture
  `(1-q)·N(0,1) + q·N(mu,1)` có hockey-stick divergence dạng đóng.

## Phát hiện chính

1. **Xoá sạch có ngưỡng sắc, và ít bậc mantissa thì xoá sớm hơn.**
   Gradient lành tính `g` lượng tử hoá thành đúng 0 khi scale
   `A > 2·levels·|g|` (tại đẳng thức, hoà làm tròn ra xa 0 nên `g` sống
   sót và bị phóng đại gấp đôi). Với `g = C/4`: ngưỡng `A > 1` ở
   `levels=2`, `> 2` ở 4, `> 4` ở 8, `> 128` ở 256 — cơ chế định tính
   vì sao định dạng ít mantissa (NVFP4) rò rỉ mạnh hơn FP8/FP16 trong
   abstract. Dưới ngưỡng, hiệu ứng **không đơn điệu theo A**: `A=1,2`
   không đổi, `A=3` cho diff `-1/8`, `A=4` cho `-1/4` (lưới thô phóng
   đại gradient lành tính, dấu đảo), `A>=5` mới xoá sạch với diff
   `+1/4`. Kiểm toán chỉ nhìn độ lớn sẽ thấy rò rỉ tăng rồi giảm rồi
   tăng theo độ lớn bản ghi.
2. **Độ tách tăng đúng `sqrt(H)`, phá cận `2C` tại `H > 64`.** Khi bị
   xoá sạch, mỗi bước lành tính lệch đúng `g = C/4`, nên
   `R = (C/4)·sqrt(H)` chính xác: `H=128` cho `R/C = 2,828`,
   `H=256` cho `4`, `H=1024` cho `8` — cùng thang `sqrt(H)` và cùng cỡ
   hệ số với số đo abstract (`2,773`/`7,842`, hệ số `≈0,245·sqrt(H)`;
   mô hình đồ chơi cho `0,25·sqrt(H)`, không tuyên bố khớp thực nghiệm).
   Ảnh hưởng kết thúc đúng tại bước `H` của ring buffer thuần; amax suy
   giảm mũ `rho=9/10` còn chạm tới bước 46, `rho=99/100` tới bước 482 —
   trạng thái suy giảm chậm kéo dài hơn nhiều so với cửa sổ danh nghĩa.
3. **Scale dùng chung phá cận ngay trong một bước, và batch lớn không
   cứu được.** Với `n` hàng, tổng gradient lệch đúng `n/4` (mọi hàng
   lành tính bị xoá), nên cận replace-one `2C` cho tổng bị phá từ
   `n >= 9`; độ lệch trung bình giữ nguyên `1/4` không giảm theo `n`,
   trong khi cận danh nghĩa cho trung bình là `2C/n` — tỉ lệ phình tăng
   tuyến tính theo batch (`n=1024`: lệch `1/4` so cận `1/512`, gấp
   128 lần). Toàn bộ hàng lành tính bị xoá nghĩa là độ tách bằng đúng
   chuẩn của hàng lành tính, ở mọi chiều.
4. **Subsampling bị vô hiệu theo hai cách đo được.** Một bước bị chạm
   nếu bản ghi được lấy mẫu trong `H` bước trước: tỉ lệ bước bị chạm là
   `1-(1-q)^H` chính xác — `q=0,01, H=256` cho `0,9237` (gấp 92,4 lần
   `q`), `H=32` đã gấp 27,5 lần. Ở mức epsilon (sigma `=4C`,
   delta `=1e-5`): một lần kích hoạt duy nhất so với một bước
   subsampled đơn lẻ cùng `q=0,01` cho epsilon `0,199` so `0,028` ở
   `H=256` (gấp 7,1 lần) và `3,025` so `0,028` ở `H=1024` (gấp 107
   lần); epsilon có điều kiện khi đã kích hoạt là `4,377`/`9,997`.
   Lưu ý trung thực: nếu bản ghi ở lại trong pool suốt `H` bước,
   accountant thành phần vốn đã tính tiền lấy mẫu lặp lại — rò rỉ nằm ở
   chỗ ảnh hưởng tồn tại trên các bước bản ghi *không* được lấy mẫu,
   phá giả thiết khuếch đại từng bước.
5. **Loss scale động là cùng một kênh với cửa sổ `K`.** Overflow ở bước
   0 nhân đôi bước lưới trong đúng `K` bước sạch tiếp theo; gradient
   lành tính `3/16` trên lưới `1/4` lệch `1/4` mỗi bước, `R = sqrt(K)/4`
   (`K=256` cho `R/C=4`). Nhưng một số gradient miễn nhiễm hoàn toàn
   (`7/16` nằm trên cả hai lưới, diff 0) — kênh này chọn lọc theo vị trí
   gradient trên lưới, không đồng đều như amax trễ.
6. **Phòng thủ: chỉ không-trạng-thái mới xoá hẳn kênh.** RowWise cho
   `R = 0` chính xác. Flush buffer mỗi `F` bước chặn `R <= sqrt(F)/4`.
   Cap amax ở `C` trước khi vào buffer chỉ chặn hệ số: diff mỗi bước
   đúng `cap/(2·levels) = 1/16` nhưng vẫn tăng `sqrt(H)` (`R=1` ở
   `H=256`), và cap không đơn điệu (`g=3/16`: cap `1/2` và `3/2` cho
   diff 0, cap `1` và `2` cho `-1/16`, cap `3` xoá sạch) — chọn cap
   "vừa đủ" theo một gradient mẫu là mong manh. Về tiện ích, MSE lượng
   tử hoá của một hàng mẫu: scale riêng `1/1280`, scale cũ quá nhỏ
   (bão hoà khi gradient lớn lên) `1/8`, scale dùng chung bị đầu độc
   `341/1280` — scale trễ thua cả hai phía.
7. **Bản thân scale là kênh không nhiễu.** Nếu scale được log/phát hành,
   bucket luỹ thừa hai của amax bản ghi lộ nguyên vẹn: prior đều trên
   `A = 2^0..2^10` cho `log2(11) ≈ 3,459` bit thông tin tương hỗ, không
   nhiễu DP nào chạm tới. AUC kiểm toán của abstract quy về độ tách
   `mu = 0,927` (`0,744`), `1,295` (`0,820`), `2,006` (`0,922`) — trong
   mô hình đồ chơi, `H=64` với sigma `=C` đã cho AUC `0,921`.

## Chạy

```bash
python3 -m unittest discover -s tests   # 32 test
python3 benchmarks/benchmark.py         # 10 bảng số liệu
```

Thư viện chuẩn thuần, Python >= 3.10.

## Giới hạn

Chỉ đọc abstract (toàn văn không mở được khi dựng lab) nên định nghĩa
lưới lượng tử hoá, ring buffer, loss scale và mixture kích hoạt là tái
dựng tường minh; không tái lập chứng minh hồ sơ Gaussian, cận dưới, hay
số đo GPU/LLM của tác giả. Gradient lành tính cố định, một toạ độ (trừ
mục hàng nhiều chiều), transcript đóng băng không thích ứng; chưa mô
hình hoá amax theo block, stochastic rounding, hay nhiễu cộng trước
lượng tử hoá. Hướng v0.2: đọc toàn văn đối chiếu định nghĩa
`R_hidden`/điều kiện cô lập, amax theo block + scale hai tầng, gradient
lành tính ngẫu nhiên trên lưới (kỳ vọng diff chính xác), accountant PRV
cho mixture kích hoạt lặp lại, và tối ưu cap/flush theo ràng buộc MSE.

---

## English summary

Exact small-scale simulation of cross-step numerical state leakage in
mixed-precision DP-SGD, reconstructed from the abstract of
arXiv:2612.32043. A rational quantisation grid (scale `s`, `levels`
mantissa steps) makes every separation an exact `Fraction`: a benign
gradient `g` is erased iff the record-driven scale exceeds
`2·levels·|g|` (fewer mantissa levels erase sooner), with a non-monotone
overshoot regime below the threshold. A delayed amax ring buffer gives
separation `R = (C/4)·sqrt(H)` exactly, breaking the replace-one `2C`
bound for `H > 64`; a shared per-tensor scale breaks it in one step for
batch `n >= 9` and the mean shift never vanishes with `n`; dynamic loss
scale is the same channel with window `K`. Subsampling is defeated
measurably: the affected-step fraction is `1-(1-q)^H` (92.4x `q` at
`q=0.01, H=256`) and single-trigger epsilon inflates 7.1x/107x over a
single subsampled step at `H=256/1024`. Only stateless per-row scaling
removes the channel (`R = 0` exactly); flushing caps `R` by `sqrt(F)`,
capping amax only shrinks the coefficient and is non-monotone. A logged
scale is itself a noiseless channel (3.459 bits for a uniform
power-of-two prior). Standard library only; 32 tests, 10 benchmark
tables.

Tác giả: Ly Ly.
