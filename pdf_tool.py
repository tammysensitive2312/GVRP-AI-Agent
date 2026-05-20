import fitz


def read_pdf(file_path: str) -> str:
    """
    Đọc toàn bộ nội dung text từ một file PDF.

    Args:
        file_path: Đường dẫn tuyệt đối hoặc tương đối tới file PDF.

    Returns:
        Toàn bộ nội dung text của PDF dưới dạng string.

    Raises:
        FileNotFoundError: Nếu file không tồn tại.
        ValueError: Nếu file không phải PDF hợp lệ hoặc không đọc được.
    """
    try:
        doc = fitz.open(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")
    except Exception as e:
        raise ValueError(f"Không thể mở file PDF '{file_path}': {e}")

    if doc.page_count == 0:
        raise ValueError(f"File PDF rỗng: {file_path}")

    pages_text = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")  # mode "text" = plain text, giữ layout đơn giản
        if text.strip():
            pages_text.append(f"--- Page {page_num} ---\n{text.strip()}")

    doc.close()

    if not pages_text:
        raise ValueError(f"PDF không có text có thể đọc (có thể là PDF scan): {file_path}")

    return "\n\n".join(pages_text)