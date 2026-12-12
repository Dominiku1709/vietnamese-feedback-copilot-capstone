# Kịch bản video: Vietnamese Feedback Copilot

**Người nghe:** thầy (xưng hô em – thầy). **Thời lượng:** khoảng 11 phút (đề: 8–12 phút).
**Hình thức:** quay màn hình `docs/slides/index.html` (hoặc `capstone.pptx`), sau đó demo trực tiếp; thuyết minh suốt video.
Mọi con số dưới đây đều có trên slide và lấy từ `runs/` (nguồn ghi trong `docs/report.md`). Khi nói, không thêm số ngoài kịch bản.

## Trước khi quay (checklist)

1. Bật Ollama, rồi chạy hệ thống: `docker compose up -d` (hoặc `uvicorn src.api:app --port 8000` + `python -m src.demo`).
2. **Khởi động trước.** Gửi một yêu cầu soạn trả lời trước khi quay. Lần gọi đầu phải nạp PhoBERT, mô hình embedding và
   LLM: khoảng 47 giây trong lần thử Docker; các lần sau khoảng 6–10 giây.
3. Mở `http://localhost:7860` (hộp thư CSKH) ở một tab và `docs/slides/index.html` (toàn màn hình, `F11`) ở tab khác.
4. Tập demo một lần (nạp mẫu, phân loại, bấm dòng 1 và dòng 2, bình luận khen) để các câu trả lời đã có sẵn trong cache.
5. Tắt các ứng dụng khác; GPU bận thì LLM trả lời chậm hơn.
6. Slide 7 và 11 đã có kết quả chấm tay độ trung thực (10 trên 20 bản nháp đúng hoàn toàn); lời thoại bên dưới có nói.

---

## Lời thoại

### Slide 1: Mở đầu (0:00–0:20)
> "Em chào thầy, em là Phúc. Đây là Vietnamese Feedback Copilot: hệ thống chuyển phản hồi của khách hàng tới đúng
> bộ phận, đánh dấu việc gấp và soạn sẵn câu trả lời dựa trên chính sách cửa hàng, trong khi luôn để con người quyết
> định những trường hợp không chắc chắn. Dự án này là bản mở rộng của dự án NLP em đã làm ở module trước: cùng hệ thống đó, nay em phát triển thành một đề xuất sản phẩm."

### Slide 2: Vấn đề (0:20–1:20)
> "Hiện nay, mọi bình luận của khách đều được xử lý thủ công. Nhân viên đọc từng bình luận, quyết định bộ phận nào nhận
> (kỹ thuật, giao vận, kinh doanh hay sản phẩm), đánh giá mức độ gấp, rồi gõ câu trả lời sao cho khớp với chính sách.
> Lỗi đắt nhất là bỏ sót một khách hàng đang bực.
> Em không có dữ liệu thật của công ty, nên con số này là giả định, và slide ghi rõ điều đó: với 10.000 bình luận
> mỗi tháng, mỗi bình luận một phút rưỡi, tức khoảng 250 giờ công mỗi tháng chỉ để phân loại."

### Slide 3: Cách hoạt động (1:20–2:20)
> "Một bình luận đi vào. Hệ thống làm sạch và tách thành các từ tiếng Việt. Một mô hình ngôn ngữ tiếng Việt đã được
> fine-tune, PhoBERT, tìm xem bình luận nhắc tới chủ đề nào trong 10 chủ đề và có ý tiêu cực hay không.
> Các luật nghiệp vụ đơn giản chuyển kết quả đó thành bộ phận nhận việc và mức ưu tiên. Doanh nghiệp có thể đổi luật mà
> không cần train lại.
> Sau đó một cổng kiểm soát quyết định: nếu mô hình tự tin, ticket được xử lý tự động; nếu không, hoặc có rủi ro, ticket
> chuyển cho nhân viên kèm lý do. Cuối cùng, hệ thống che thông tin cá nhân, tìm đoạn chính sách phù hợp, và một mô hình
> ngôn ngữ chạy ngay trên máy soạn câu trả lời bắt buộc phải trích dẫn chính sách đó.
> Mô hình được huấn luyện trên 11.122 đánh giá điện thoại thật bằng tiếng Việt của bộ dữ liệu công khai UIT-ViSFD, chia sẵn thành ba tập: train để học, dev để chỉnh ngưỡng, test để báo cáo. 
> Dữ liệu lệch mạnh: chủ đề bộ nhớ chỉ chiếm khoảng 1%. Hệ thống chạy được trên CPU thông thường."

### Slide 4: Kết quả chính (2:20–3:35)
> "Đây là kết quả trung thực. Trên dữ liệu hệ thống chưa từng thấy khi phát triển, hệ thống tự xử lý **19,3%** bình luận
> mà không cần người, và trong số đó, bộ phận và mức ưu tiên đúng hoàn toàn **92,1%**. Trong 2.224 bình luận, chỉ có
> **một** bình luận tiêu cực lọt qua mà không ai đọc.
> Vì sao không tự động hết? Vì nếu không có cổng kiểm soát, mô hình chỉ đúng hoàn toàn 68% bình luận, và không ai nên để
> nó chạy một mình. Nên 81% còn lại chuyển cho nhân viên, nhưng đã được phân loại sẵn, kèm lý do và bản nháp.
> Ngưỡng của cổng được chọn trên một tập dữ liệu phát triển riêng, rồi áp dụng một lần duy nhất lên tập test, nên con số
> này không bị chỉnh cho đẹp."

### Slide 5: Chọn mô hình (3:35–4:25)
> "Em bắt đầu từ một mô hình cổ điển dựa trên từ khóa: đúng hoàn toàn 58%. Mô hình ngôn ngữ tiếng Việt đạt 62% khi
> không tách từ và 67% khi có tách từ. Đó là một thí nghiệm có kiểm soát: chỉ thay đổi bước tách từ, và kết quả xứng đáng
> với việc phải thêm Java.
> Một lưu ý trung thực: chủ đề hiếm nhất là bộ nhớ, chỉ chiếm 1% dữ liệu, mô hình lớn không học được. Ở chủ đề này,
> baseline đơn giản lại làm tốt hơn."

### Slide 6: Cải tiến (4:25–5:05)
> "Cải tiến này không tốn chi phí: thay vì một ngưỡng 50% chung cho mọi chủ đề, em chỉnh một ngưỡng riêng cho từng
> chủ đề trên dữ liệu phát triển. Không cần train lại. Cái lợi chính là bắt được nhiều thứ quan trọng hơn: tỉ lệ bắt được
> bình luận tiêu cực tăng từ 93 lên 95%, và phàn nàn về dịch vụ từ 74 lên 84%."

### Slide 7: Soạn nháp trả lời (5:05–5:55)
> "Để soạn trả lời, em viết tám tài liệu chính sách cho một cửa hàng hư cấu, PhoneHub VN. Bộ tìm kiếm lấy được 95%
> các đoạn chính sách liên quan trong năm kết quả đầu. Mô hình ngôn ngữ bị cấm hứa hoàn tiền, bồi thường hay hẹn ngày,
> và bản nháp nào không trích dẫn gì, hoặc trích đoạn không được cung cấp, sẽ chuyển cho người.
> Trên 20 bình luận test, 95% qua được bước kiểm tra đó, tất cả đều xưng hô lịch sự đúng mẫu, và không bản nào làm lộ
> dữ liệu cá nhân đã che. Mỗi bản nháp mất khoảng sáu giây.
> Nhưng qua bước kiểm tra trích dẫn không có nghĩa là bản nháp đúng. Khi chấm tay từng câu, chỉ 10 trên 20 bản nháp hoàn
> toàn khớp với chính sách. Lỗi nặng nhất là đảo điều kiện, ví dụ nói 'sau 12 tháng' thay vì 'trong 12 tháng'.
> Vì vậy nhân viên phải đọc mọi bản nháp trước khi gửi."

### Slide 8: AI có trách nhiệm (5:55–6:40)
> "Hệ thống được thiết kế để chuyển giao cho người, không phải để thay người. Độ tin cậy thấp, phàn nàn dịch vụ, dọa kiện
> hay dọa báo chí, và bình luận lạc đề luôn được chuyển cho người, và nhân viên thấy được lý do.
> Số điện thoại, email và số giấy tờ tùy thân được che trước khi ghi log hoặc gửi cho mô hình ngôn ngữ. Tên người thì
> chưa che. Về công bằng: bình luận một sao và bình luận dài bị phân loại sai nhiều hơn, 40% so với 29% ở bình luận năm
> sao. Những khách hàng bực nhất lại chính là những người cần được con người xử lý."

### Slide 9: Vận hành (6:40–7:20)
> "Hệ thống nhanh và rẻ. Phân loại một bình luận mất dưới 140 mili giây trên hai luồng CPU, thấp hơn nhiều so với mục tiêu
> 300 mili giây. Không tốn phí API vì mô hình soạn trả lời chạy ngay trên máy. Một lệnh là khởi động toàn bộ.
> Lại là giả định: với 10.000 bình luận mỗi tháng, tự xử lý 19% giúp tiết kiệm khoảng 48 giờ công phân loại mỗi tháng,
> chưa tính thời gian tiết kiệm nhờ bản nháp, phần mà em chưa đo."

### Slide 10: Ý tưởng riêng, cảnh báo sớm (7:20–8:00)
> "Phần em tự đề xuất thêm là cảnh báo sớm. Mỗi tuần, hệ thống đếm số lần khách chê từng chủ đề, và báo động khi một tuần
> cao bất thường so với hai tháng trước đó. Chạy trên dự đoán của mô hình, cảnh báo khớp với cảnh báo tính từ nhãn thật
> khoảng hai trên ba lần. Mục đích: phát hiện những chuyện như lỗi pin sau một bản cập nhật phần mềm trước khi nó thành
> một làn sóng đổi trả."

### Slide 11: Giới hạn và rủi ro (8:00–9:00)
> "Những điều hệ thống này chưa chứng minh được. Thứ nhất, đây là đánh giá sản phẩm, không phải ticket hỗ trợ: ticket thật
> có yêu cầu hoàn tiền, mã đơn hàng và đe dọa pháp lý, những thứ mà dữ liệu này gần như không có. Thứ hai, phần lớn công
> việc vẫn do người làm. Giá trị nằm ở phân loại sẵn và soạn nháp, không phải thay thế nhân viên. Thứ ba, nhãn dữ liệu có
> nhiễu: khi em đọc tay 25 lỗi, phần lớn là do nhãn, chỉ 4 là lỗi rõ ràng của mô hình.
> Em dùng LIME để xem vì sao mô hình sai: ví dụ câu 'ổn trong tầm giá' bị gán nhãn nhận xét chung, vì mô hình dựa vào chữ 'ổn' và 'nói chung'.
> Chỉ một nửa số bản nháp đúng hoàn toàn, tên và địa chỉ chưa được che, và mọi kết quả đều từ một lần huấn luyện duy nhất."

### Slide 12 và demo trực tiếp (9:00–11:30)
> "Bây giờ em xin chạy thử để thầy xem."

Chuyển sang tab demo: **hộp thư CSKH**, `http://localhost:7860`, tab "Hộp thư CSKH".

**Bước 1: hộp thư buổi sáng.** Bấm **"Nạp bình luận mẫu"**. Hệ thống nạp 22 bình luận: 2 ticket tự viết ở dưới và 20 đánh
giá thật trong tập test. Sau đó bấm **"Phân loại cả lô"**.
- Kết quả mong đợi: một dòng tổng kết (bao nhiêu tự động, bao nhiêu chuyển nhân viên, bao nhiêu ưu tiên High) và một hàng
  đợi xếp **High lên đầu**, có cột bộ phận, tự động hay nhân viên, và lý do.
> "Đây là những gì nhân viên thấy vào buổi sáng. Hai mươi hai bình luận được phân loại trong chưa tới một giây. Việc gấp
> nằm trên cùng, bình luận nào cũng đã có bộ phận nhận, và nhân viên thấy vì sao từng bình luận được chuyển cho người. Một
> vài bình luận được xử lý tự động. Trên mẫu nhỏ này tỉ lệ hơi khác con số 19% đo trên toàn bộ tập test, và con số đáng
> tin là con số đo trên tập test."

**Bước 2: khách đòi hoàn tiền** (dòng 1 của hàng đợi):
`Mua máy được 3 ngày pin tụt nhanh, nhân viên không cho đổi máy. Shop hoàn tiền cho tôi đi!`
Bấm vào dòng đó. Bản nháp hiện ra bên dưới bảng (mất vài giây).
- Kết quả mong đợi: **Chuyển nhân viên xử lý**, **High**, bộ phận CS/Logistics + Tech support, bốn lý do:
  `low_confidence`, `service_complaint`, `risk_keyword:hoàn tiền`, `llm_requested_human`. Chính sách được trích: `pin-va-sac#1`.
- Chỉ vào: các lý do, bản nháp, rồi mở đoạn chính sách được trích bên dưới.
> "Một khách đang bực và đòi hoàn tiền. Ticket chuyển cho người, và nhân viên thấy bốn lý do. Một trong số đó là chính mô
> hình ngôn ngữ yêu cầu người xử lý. Bản nháp không hứa hoàn tiền. Nó dẫn tới đoạn chính sách, nhân viên mở ra xem được
> ngay tại đây, và phải duyệt trước khi gửi."

**Bước 3: giao hàng trễ** (dòng 2): `Đặt hàng online 1 tuần rồi vẫn chưa giao, gọi tổng đài không ai nghe máy`
- Kết quả mong đợi: **High**, chỉ CS/Logistics, chuyển người (`low_confidence`, `service_complaint`). Chính sách được
  trích: `giao-hang#3`.
> "Phàn nàn giao hàng đi thẳng tới bộ phận giao vận, ưu tiên cao, kèm bản nháp dựa trên chính sách giao hàng."

**Bước 4: khách hài lòng** (tab **"Một ticket"**, gõ vào):
`Máy đẹp, pin trâu, chụp ảnh rất nét, giao hàng nhanh. Rất hài lòng!`
- Kết quả mong đợi: **Tự động xử lý**, ưu tiên Normal, độ tin cậy định tuyến khoảng 0,66 (vừa trên ngưỡng).
> "Khen và mô hình tự tin: tự động chuyển đúng bộ phận, kèm bản nháp lời cảm ơn chờ nhân viên duyệt."

Tùy chọn, nếu còn thời gian: mở `http://localhost:8000/docs` để cho thấy toàn bộ là một API mà hệ thống khác gọi được.

Quay lại slide 12:
> "Để đưa vào dùng thật: gán nhãn một mẫu ticket thật, chạy song song với nhân viên ở chế độ bóng trước, thêm che tên và
> rà soát pháp lý về xử lý dữ liệu, theo dõi trôi dữ liệu và những lần nhân viên sửa kết quả, và train lại hằng tháng."

### Kết thúc (11:30–11:50)
> "Tóm lại: khoảng một phần năm bình luận được xử lý tự động với độ chính xác 92%, phần còn lại được phân loại và soạn nháp
> sẵn cho nhân viên, và luôn có người quyết định những trường hợp không chắc chắn hoặc rủi ro. Toàn bộ mã nguồn và mọi con
> số đều nằm trong repository. Em cảm ơn thầy đã lắng nghe."

---

## Nếu có sự cố khi quay
- **Ô trả lời trống, lý do `reply_unavailable`:** Ollama chưa chạy. Phần phân loại vẫn hoạt động; nói "mô hình soạn trả
  lời đang tắt nên hệ thống tự lui về chỉ phân loại", đây là tính năng thật.
- **Câu trả lời đầu tiên rất chậm:** bạn bỏ qua bước khởi động trước; cắt đoạn chờ khi dựng video.
- **Bấm vào dòng mà không thấy gì:** chờ phân loại xong đã; bản nháp hiện ở dưới bảng.
- **Bình luận khen không được tự động xử lý:** kiểm tra gõ đúng nguyên văn; độ tin cậy của nó (0,66) rất sát ngưỡng (0,645).
