import os
import cv2
import numpy as np
import face_recognition

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(SCRIPT_DIR, "known_faces")
UNKNOWN_FACES_DIR = os.path.join(SCRIPT_DIR, "unknown_faces")
TOLERANCE = 0.45
FRAME_THICKNESS = 3
FONT_THICKNESS = 2
MODEL = "hog"  # chọn hog để nhanh hơn. Dùng cnn chỉ khi cần độ chính xác cao hơn và có GPU.
MAX_DISPLAY_WIDTH = 960
MAX_DISPLAY_HEIGHT = 720
DETECTION_WIDTH = 640


def is_image_file(path):
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in valid_extensions 


def load_image_rgb(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không thể đọc ảnh '{path}'")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Chuyển đổi từ BGR (OpenCV) sang RGB (face_recognition)


def resize_image(image, max_width=MAX_DISPLAY_WIDTH, max_height=MAX_DISPLAY_HEIGHT):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale < 1.0:
        return cv2.resize(image, (int(width * scale), int(height * scale))) # Chỉ resize nếu ảnh lớn hơn kích thước tối đa
    return image


def scale_down_image(rgb_image, target_width=DETECTION_WIDTH):
    height, width = rgb_image.shape[:2]
    if width <= target_width:
        return rgb_image, 1.0
    scale = target_width / width
    small = cv2.resize(rgb_image, (target_width, int(height * scale)))
    return small, scale


def load_known_faces(directory):
    known_faces = []
    known_names = []

    if not os.path.isdir(directory):
        print(f"Lỗi: thư mục known faces không tồn tại: {directory}")
        return known_faces, known_names

    for name in sorted(os.listdir(directory)):
        full_path = os.path.join(directory, name)
        if os.path.isdir(full_path):
            person_name = name
            image_files = sorted(
                f for f in os.listdir(full_path) if is_image_file(os.path.join(full_path, f)) # Lọc chỉ các file ảnh trong thư mục con
            )
            for filename in image_files:
                file_path = os.path.join(full_path, filename) 
                try:
                    image = load_image_rgb(file_path)
                except Exception as exc:
                    print(f"Không thể đọc ảnh '{file_path}': {exc}")
                    continue
                encodings = face_recognition.face_encodings(image, num_jitters=1) # Thêm num_jitters để tăng độ chính xác khi có nhiều ảnh chất lượng thấp
                if not encodings:                                                   # Nếu không tìm thấy khuôn mặt nào trong ảnh, bỏ qua và in cảnh báo
                    print(f"Không tìm thấy khuôn mặt trong ảnh known face: {file_path}")
                    continue
                known_faces.append(encodings[0])
                known_names.append(person_name)
        elif os.path.isfile(full_path) and is_image_file(full_path):
            person_name = os.path.splitext(name)[0]
            try:
                image = load_image_rgb(full_path)
            except Exception as exc:
                print(f"Không thể đọc ảnh '{full_path}': {exc}")
                continue
            encodings = face_recognition.face_encodings(image, num_jitters=1)
            if not encodings:
                print(f"Không tìm thấy khuôn mặt trong ảnh known face: {full_path}")
                continue
            known_faces.append(encodings[0])
            known_names.append(person_name)

    return known_faces, known_names


def find_best_match(face_encoding, known_faces, known_names):
    if not known_faces:
        return None
    distances = face_recognition.face_distance(known_faces, face_encoding)
    best_index = np.argmin(distances)
    if distances[best_index] <= TOLERANCE:
        return known_names[best_index]
    return None


def process_unknown_faces(directory, known_faces, known_names):
    if not os.path.isdir(directory):
        print(f"Lỗi: thư mục unknown faces không tồn tại: {directory}")
        return

    file_list = sorted(os.listdir(directory))
    if not file_list:
        print(f"Không có file nào trong thư mục unknown faces: {directory}")
        return

    window_name = "Unknown Faces"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    for filename in file_list:
        file_path = os.path.join(directory, filename)
        if not is_image_file(file_path):
            print(f"Bỏ qua file không phải ảnh: {filename}")
            continue

        try:
            rgb_image = load_image_rgb(file_path)
        except Exception as exc:
            print(f"Không thể đọc ảnh '{file_path}': {exc}")
            continue

        small_image, scale = scale_down_image(rgb_image)
        locations_small = face_recognition.face_locations(small_image, model=MODEL)
        locations = [
            (
                int(top / scale),
                int(right / scale),
                int(bottom / scale),
                int(left / scale),
            )
            for top, right, bottom, left in locations_small
        ]

        encodings = face_recognition.face_encodings(rgb_image, locations, num_jitters=1) if locations else []
        display_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        matched_any = False
        for face_encoding, face_location in zip(encodings, locations):
            match_name = find_best_match(face_encoding, known_faces, known_names)
            if match_name:
                matched_any = True
                top_left = (face_location[3], face_location[0])
                bottom_right = (face_location[1], face_location[2])
                cv2.rectangle(display_image, top_left, bottom_right, (0, 255, 0), FRAME_THICKNESS)
                cv2.rectangle(
                    display_image,
                    (face_location[3], face_location[2]),
                    (face_location[1], face_location[2] + 22),
                    (0, 255, 0),
                    cv2.FILLED,
                )
                cv2.putText(
                    display_image,
                    match_name,
                    (face_location[3] + 10, face_location[2] + 15),
                    cv2.FONT_HERSHEY_COMPLEX,
                    0.5,
                    (200, 200, 200),
                    FONT_THICKNESS,
                )
                print(f"Match found in '{filename}': {match_name}")

        if not locations:
            cv2.putText(
                display_image,
                "No faces found",
                (10, 30),
                cv2.FONT_HERSHEY_COMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        elif not matched_any:
            cv2.putText(
                display_image,
                "No matching faces found",
                (10, 30),
                cv2.FONT_HERSHEY_COMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        display_image = resize_image(display_image)
        cv2.imshow(window_name, display_image)
        cv2.waitKey(1)
        print("Hiển thị ảnh", filename, "-- nhấn ESC để thoát hoặc phím bất kỳ để sang ảnh tiếp theo.")
        key = cv2.waitKey(0)
        if key == 27:
            #print("Đã nhận ESC, thoát chương trình.")
            break
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("Cửa sổ đã đóng, thoát chương trình.")
            break

    cv2.destroyWindow(window_name)


if __name__ == "__main__":
    print("Loading known faces...")
    known_faces, known_names = load_known_faces(KNOWN_FACES_DIR)

    if not known_faces:
        print("Không có khuôn mặt đã biết để so sánh. Vui lòng kiểm tra thư mục known_faces.")
    else:
        print("Processing unknown faces...")
        process_unknown_faces(UNKNOWN_FACES_DIR, known_faces, known_names)

    cv2.destroyAllWindows()

