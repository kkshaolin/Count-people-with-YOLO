import cv2
from ultralytics import YOLO

# 1. ตั้งชื่อ Window ให้ชัดเจน
name = "YOLO Count"
# line_y = 0

# 2. โหลดโมเดล
model = YOLO('yolov8n.pt')
class_list = model.names

# 3. เปิดกล้อง (อ่าน video ใส่ไฟล์ได้)
cap = cv2.VideoCapture(0)
cv2.namedWindow(name)

# ตัวแปรสำหรับเก็บข้อมูลการนับ
count = {}              # เก็บจำนวนแยกตาม class
crossed_ids = set()     # เก็บ ID ที่นับไปแล้ว เพื่อไม่ให้นับซ้ำ


while cap.isOpened():
    ret , frame = cap.read()
    if not ret:
        break
    
    # คำนวณเส้นแบ่งกลางจอ (Vertical Line)
    height, width = frame.shape[:2]
    mid_x = width // 2

    # วาดเส้นแบ่งเขต (สีแดง)
    cv2.line(frame, (mid_x, 0), (mid_x, height), (0, 0, 255), 3)

    # Label เข้าร้าน
    cv2.putText(frame,"IN",(mid_x - 100, 50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    # Label ออกร้าน
    cv2.putText(frame,"OUT",(mid_x + 20, 50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

    # 4. Predict และ Track
    result = model.track(frame, persist=True, classes=[0], verbose=False)

    # 5. ตรวจสอบว่ามีวัตถุเจอไหม (ป้องกัน Crash)
    if result[0].boxes.id is not None:
        boxes = result[0].boxes.xyxy.cpu()
        track_id = result[0].boxes.id.int().cpu().tolist()
        class_ind = result[0].boxes.cls.int().cpu().tolist()
        confidences = result[0].boxes.conf.cpu() 

        # วนลูปวัตถุทีละชิ้น
        for box, track_id, class_idx, conf in zip(boxes,track_id,class_ind,confidences):
            x1,y1,x2,y2 = map(int,box)
            cx = (x1+x2)//2
            cy = (y1+y2)//2
            class_name = class_list[class_idx]

            # วาดกรอบและจุดศูนย์กลาง
            cv2.putText(frame,f"ID:{track_id} {class_name}",(x1,y1 -10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2,-1)
            cv2.circle(frame,(cx,cy),4,(0,0,255))

            # Logic การนับ
            if cx > mid_x and track_id not in crossed_ids:
                crossed_ids.add(track_id)

                # เพิ่มจำนวนใน Dictionary
                if class_name not in count:
                    count[class_name] = 1
                else:
                    count[class_name] += 1
                
                # Effect: เปลี่ยนสีวงกลมชั่วคราวเมื่อนับแล้ว
                cv2.circle(frame, (cx, cy), 10, (0, 255, 255), -1)
                    
    # 6. แสดงผลรวมมุมจอ (แปลง dict เป็นข้อความสวยๆ)
    display_text = f"Count: {sum(count.values())}" # นับรวมทั้งหมด
    cv2.putText(frame, display_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)    
    cv2.imshow(name,frame)
    
    if cv2.waitKey(1) & 0xff == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
