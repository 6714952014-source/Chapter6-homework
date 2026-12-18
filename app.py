import argparse
import os
import cv2
import numpy as np
import mediapipe as mp

# ---------- ตั้งค่า ----------
PINCH_THRESHOLD = 0.06   # ระยะนิ้วโป้ง-นิ้วชี้ (สัดส่วนของภาพ) ที่ถือว่า "จีบ" = วาด
CLEAR_FRAMES = 20        # แบมือค้างกี่เฟรมถึงจะล้างภาพ
BRUSH_SIZE = 8           # ขนาดเส้น
COLORS = {               # สีพู่กัน (BGR) กดปุ่ม 1-4 เพื่อเปลี่ยน
    ord("1"): (0, 0, 255),    # แดง
    ord("2"): (0, 255, 0),    # เขียว
    ord("3"): (255, 128, 0),  # ฟ้า
    ord("4"): (0, 255, 255),  # เหลือง
}


def is_pinching(lm):
    """จีบนิ้วหรือไม่: วัดระยะปลายนิ้วโป้ง (4) กับปลายนิ้วชี้ (8)"""
    dx, dy = lm[4].x - lm[8].x, lm[4].y - lm[8].y
    return (dx * dx + dy * dy) ** 0.5 < PINCH_THRESHOLD


def is_open_palm(lm):
    """แบมือหรือไม่: ปลายนิ้วชี้/กลาง/นาง/ก้อย อยู่สูงกว่าข้อกลางนิ้วทุกนิ้ว"""
    tips, pips = [8, 12, 16, 20], [6, 10, 14, 18]
    return all(lm[t].y < lm[p].y for t, p in zip(tips, pips))


def process_frame(frame, hands, canvas, state):
    """ประมวลผล 1 เฟรม: ตรวจจับมือ -> วาด/ล้าง -> คืนภาพที่รวมแล้ว"""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe ต้องการ RGB
    result = hands.process(rgb)                   # ตรวจจับมือ 21 จุด

    status = "No hand"
    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark
        # ตำแหน่งปลายนิ้วชี้ (พิกเซล)
        x, y = int(lm[8].x * w), int(lm[8].y * h)

        if is_pinching(lm):
            status = "Drawing"
            state["clear_count"] = 0
            if state["prev"] is not None:   # ต่อเส้นจากจุดก่อนหน้า
                cv2.line(canvas, state["prev"], (x, y), state["color"], BRUSH_SIZE)
            state["prev"] = (x, y)
        elif is_open_palm(lm):
            status = "Open palm - hold to clear"
            state["prev"] = None
            state["clear_count"] += 1
            if state["clear_count"] >= CLEAR_FRAMES:   # แบมือค้างพอ -> ล้างภาพ
                canvas[:] = 0
                state["clear_count"] = 0
        else:
            status = "Hover"
            state["prev"] = None
            state["clear_count"] = 0

        # ตัวชี้ตำแหน่งปลายนิ้ว
        cv2.circle(frame, (x, y), 10, state["color"], 2)
    else:
        state["prev"] = None
        state["clear_count"] = 0

    # รวมภาพวาดลงบนภาพกล้อง (เฉพาะพิกเซลที่มีการวาด)
    mask = canvas.any(axis=2)
    out = frame.copy()
    out[mask] = canvas[mask]
    cv2.putText(out, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(out, "1-4 color | c clear | s save | q quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return out


def run_image(path):
    """โหมดภาพนิ่ง: ตรวจจับมือในรูป วาดโครงกระดูกมือ แล้วบันทึกผล (ไม่ต้องใช้กล้อง)"""
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"เปิดรูปไม่ได้: {path}")
    # รูปจากมือถือใหญ่มาก (เช่น 3060x4080) ย่อให้ด้านยาวไม่เกิน 960 พิกเซล
    scale = 960 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                  min_detection_confidence=0.5) as hands:
        res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    n = 0
    if res.multi_hand_landmarks:
        n = len(res.multi_hand_landmarks)
        for hl in res.multi_hand_landmarks:  # วาดจุด 21 จุดและเส้นเชื่อม
            mp.solutions.drawing_utils.draw_landmarks(
                img, hl, mp.solutions.hands.HAND_CONNECTIONS)
    cv2.putText(img, f"Hands found: {n}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.imwrite("result.png", img)
    print(f"พบมือ {n} ข้าง -> บันทึกที่ result.png")
    cv2.imshow("Hand Landmarks", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    # เลือกแหล่งภาพ: เลขกล้อง / ไฟล์วิดีโอ / URL กล้องมือถือ / ไฟล์รูป
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0",
                        help="0 = เว็บแคม, path วิดีโอ, URL กล้องมือถือ, หรือไฟล์รูป")
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source

    # ถ้าเป็นไฟล์รูป ใช้โหมดภาพนิ่ง
    if isinstance(src, str) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return run_image(src)

    cap = cv2.VideoCapture(src)  # เปิดกล้อง / วิดีโอ / สตรีม
    if not cap.isOpened():
        raise SystemExit("เปิดแหล่งภาพไม่ได้ (ไม่มีเว็บแคม?) ลอง --source <ไฟล์วิดีโอ> "
                         "หรือ --source <URL กล้องมือถือ> ดู README")
    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        model_complexity=0,            # 0 = เบาที่สุด รันบน CPU ได้ลื่น
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    is_live = isinstance(src, int) or str(src).startswith(("http", "rtsp"))
    canvas = None
    state = {"prev": None, "clear_count": 0, "color": (0, 0, 255)}
    shot_id = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))  # ขนาดคงที่ ไม่ว่าแหล่งภาพจะเป็นอะไร
        if is_live:
            frame = cv2.flip(frame, 1)  # กลับซ้าย-ขวาเฉพาะกล้องสด ให้เหมือนกระจก
        if canvas is None:
            canvas = np.zeros_like(frame)

        out = process_frame(frame, hands, canvas, state)
        cv2.imshow("Air Draw - MediaPipe Hands", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas[:] = 0
        elif key == ord("s"):
            cv2.imwrite(f"screenshot_{shot_id}.png", out)
            shot_id += 1
        elif key in COLORS:
            state["color"] = COLORS[key]

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()