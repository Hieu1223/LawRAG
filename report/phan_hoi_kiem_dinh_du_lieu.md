# Kiểm định dữ liệu bản án và quyết định

## Quy mô dữ liệu

Kho HTML có **9.327 trang ghi “Bản án số”** và **2.558 trang ghi “Quyết định số”**, tổng cộng 11.885 trang có tên tệp riêng. Số này đo theo nhãn trên trang công bố. Danh sách tải có 11.889 URL PDF và thư mục tải có **11.399 tệp PDF**. Trình tải lưu theo tên tệp cuối URL, nên cần đối chiếu mã hồ sơ, loại văn bản và URL trước khi báo số bản án riêng trong kho PDF.

| Trạng thái theo kết quả trích xuất đã lưu | Số PDF | Tình trạng OCR |
| --- | ---: | --- |
| Trích xuất có nội dung từ lớp chữ | 6.106 | 113 có thêm đầu ra OCR có nội dung |
| Trích xuất rỗng ở cấp tài liệu | 5.292 | 5.227 có đầu ra OCR có nội dung, 65 có tệp OCR nhưng không có nội dung sau khi bỏ siêu dữ liệu và dòng báo lỗi |
| Thiếu tệp trích xuất | 1 | Chưa có tệp OCR |
| **Tổng** | **11.399** | **5.405 tệp kết quả OCR, trong đó 5.340 có nội dung** |

Nhóm 5.292 PDF trích xuất rỗng là nhóm cần OCR theo tiêu chí hiện tại. PDF đã trích xuất được chữ vẫn có thể có trang ảnh hoặc lớp chữ lỗi, nên cần kiểm tra cấp trang để xác định đầy đủ khối lượng OCR. Tệp thiếu đầu ra trích xuất là `QDDC Thục - Lực 04-11-2026 07-59-28.pdf`.

Mã OCR gọi **NVIDIA Nemotron-3.5-Parse** trên ảnh từng trang ở **300 DPI**. Mã trích xuất lớp chữ dùng **PyMuPDF**, với **pypdf** làm phương án dự phòng khi thiếu PyMuPDF. Đầu ra OCR có thể thiếu trang, nên “có nội dung” chỉ xác nhận có văn bản trong tệp.

## Tỉ lệ ngoài từ điển

| Nhóm văn bản được đo | Tài liệu | Lượt token chữ | Lượt ngoài từ điển | Tỉ lệ |
| --- | ---: | ---: | ---: | ---: |
| Trích xuất trực tiếp từ PDF có nội dung lớp chữ | 6.106 | 28.240.023 | 303.472 | **1,0746%** |
| OCR trên PDF trích xuất rỗng | 5.227 | 12.454.991 | 114.099 | **0,9161%** |
| OCR trên PDF có cả đầu ra trích xuất trực tiếp | 113 | 276.828 | 2.014 | **0,7275%** |

Đối chiếu PDF và đầu ra theo tên tệp. Bỏ thẻ bố cục và dòng báo lỗi do OCR sinh ra, xử lý ký tự điều khiển, chuẩn hóa Unicode NFC, chuyển chữ thường rồi đếm các chuỗi chữ. Dùng bộ từ điển hiện có trong `filter_vocab.py` và danh sách viết tắt pháp lý, với phép khớp chính xác. Mẫu số đếm số lần xuất hiện, bao gồm các lần lặp. Tên riêng, từ viết tắt và từ bị tách có thể làm tăng tỉ lệ này. Hai nhóm chính có tập tài liệu khác nhau. Muốn đo chất lượng OCR cần đối chiếu cùng ảnh gốc với văn bản chép chuẩn và tính CER/WER.

Chạy lại từ thư mục gốc của dự án bằng `python -m src.analysis.audit_pdf_quality`.

## Ví dụ từ dữ liệu

| Nguồn và vị trí | Chuỗi quan sát | Dạng đối chiếu | Nguyên nhân |
| --- | --- | --- | --- |
| `022021_X__PT_VN.txt`, dòng 42 | `ly\u0301` | `lý` | Dấu kết hợp, NFC |
| `04_04_6_18_LD_PT_BA_Trong_Cty_cap_nuoc.txt`, dòng 79 | `cô\u0309` | `cổ` | Dấu kết hợp, NFC |
| Cùng tệp, dòng 79 | `phâ\u0300n` | `phần` | Dấu kết hợp, NFC |
| Cùng tệp, dòng 79 | `hoa\u0301` | `hoá` | Dấu kết hợp, NFC |
| `1003_LDPT_2019_KhongAnLe_08112019_Ho_Tuan_Loc___Cty_Lubico.txt`, dòng 15 | `\u00AD Thành phần` | `Thành phần` | Dấu gạch nối mềm, lọc ký tự định dạng |
| `QDDCXXPT_Hue__Duc.txt`, dòng 3 | `Toµ ¸n nh©n d©n` | `Toà án nhân dân` | TCVN3, PDF có font `.VnTime` |
| Cùng tệp, dòng 3 | `céng hoµ x· héi` | `cộng hoà xã hội` | TCVN3 |
| Cùng tệp, dòng 3 | `chñ nghÜa viÖt nam` | `chủ nghĩa việt nam` | TCVN3 |
| `1127_DSPT_KhongAnLe_HL_12122017_Tram___CT_Bao_Thach.txt`, dòng 23 | `Thö kyù phieân toaø` | `Thư ký phiên toà` | VNI, PDF có font `VNI-Times` |
| Cùng tệp, dòng 23 | `Toøa aùn` | `Tòa án` | VNI |
| `An_Dung__Mao.txt`, OCR trang 1 | `XĂ HỘI` | `XÃ HỘI` | OCR, đã xem ảnh gốc |
| `BAHSST H 31-10-2026 23-03-32.txt`, OCR trang 1 | `CHỦ NGHỄA` | `CHỦ NGHĨA` | OCR, đã xem ảnh gốc |
| `BAPT_HD__TOAN_THINH_PHAT.txt`, OCR trang 1 | `XÃ HỌI` | `XÃ HỘI` | OCR, đã xem ảnh gốc |
| `032020LD_PT.txt`, OCR trang 2 | `NỘI DUNG VỤ ẤN` | `NỘI DUNG VỤ ÁN` | OCR chạy trên PDF có lớp chữ, đã xem ảnh gốc |
| `CBBA_BIDV_Dong_Duong.txt`, OCR trang 1 | `VỤ ẤN KINH DOANH` | `VỤ ÁN KINH DOANH` | OCR, đã xem ảnh gốc |

Các dòng trước nhóm OCR lấy từ `work_dir/pdf_text`. Nhóm OCR lấy từ `work_dir/ocr_res`. Đây là mẫu minh họa chọn thủ công. Ký hiệu `\uXXXX` hiển thị mã Unicode của ký tự khó nhìn.

## Phạm vi và thứ tự thực hiện

1. **Kiểm kê ở cấp trang.** Xác định PDF thuần ảnh, thuần chữ và PDF hỗn hợp. Rà 65 đầu ra OCR rỗng, kiểm tra số trang có kết quả, rồi đối chiếu URL với mã hồ sơ để chốt số bản án đã tải.
2. **Sửa theo nguyên nhân.** Dùng NFC cho dấu tổ hợp và quy tắc riêng cho ký tự điều khiển. Giải mã TCVN3/VNI ở cấp đoạn chữ hoặc font đã xác nhận, vì một PDF có thể trộn font Unicode và font cũ. Chuyển các trang thực sự cần nhận dạng sang OCR.
3. **So sánh OCR trước khi dùng LLM.** Lấy mẫu phân tầng theo chất lượng ảnh và bố cục, chép chuẩn từ ảnh gốc, rồi chạy Nemotron và một cấu hình OCR tiếng Việt thay thế, ví dụ Tesseract với `vie` hoặc PaddleOCR có cấu hình phù hợp. So sánh CER/WER trên đúng các trang đó và đo tỉ lệ khớp chính xác cho trường số. Hiện chưa có kết quả thử đối chứng.
4. **Đặt điều kiện nghiệm thu đối với LLM.** Nếu còn cần hậu xử lý, khóa chuỗi số và các span ngày tháng, điều/khoản, mức án, tiền phạt và đơn vị. So sánh danh sách theo thứ tự và giá trị trước/sau, kể cả số viết bằng chữ tại các span đã gán nhãn. Nếu thêm, xóa, đổi hoặc đảo các trường này, trả lại đầu vào và đánh dấu duyệt. Kiểm tra độc lập với ảnh gốc để phát hiện số mà OCR đã đọc sai. Trên tập kiểm thử gán nhãn, yêu cầu **0 trường số bị thay đổi sai** và báo cả mẫu số, số bản sửa bị từ chối và độ chính xác từng trường. Chưa có bằng chứng để áp dụng LLM lên kho dữ liệu.
5. **Chuyển mục tiêu sang dữ liệu có nhãn kiểm chứng.** Ưu tiên trích xuất mức án, điều/khoản, ngày tháng và các trường quyết định có thể đối chiếu với nguồn. Bỏ mục tiêu dự đoán có tội. Hoãn gom mệnh đề và RAG cho đến khi có tập nhãn và giao thức đánh giá.
