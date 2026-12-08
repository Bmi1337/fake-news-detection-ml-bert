# Hệ thống Phát hiện Tin giả (Fake News Detection) bằng Machine Learning & BERT

## 1. Cấu trúc thư mục
- `notebooks/`: Mã nguồn huấn luyện và đánh giá mô hình trên Google Colab.
- `models/`: Các mô hình đã huấn luyện (SVM, Random Forest, Naive Bayes, Logistic Regression) và bộ vector hóa TF-IDF.
- `app.py` & `templates/`: Ứng dụng web kiểm thử dự đoán theo thời gian thực.
- `data/`: Dữ liệu kiểm thử thực nghiệm.

## 2. Dữ liệu & Trọng số mô hình lớn
- **Dataset & Trọng số BERT (Deep Learning):** [Tải tại Google Drive]([DÁN_LINK_GOOGLE_DRIVE_CỦA_BẠN_VÀO_ĐÂY](https://drive.google.com/drive/folders/1tFpTojyNLaMhYJH0JKjRFAv7BBPd0SLV?usp=drive_link))

## 3. Hướng dẫn cài đặt và chạy Web Demo
```bash
pip install -r requirements.txt
python app.py
