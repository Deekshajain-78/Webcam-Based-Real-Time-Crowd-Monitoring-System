from ultralytics import YOLO
import cv2,os
from datetime import datetime
import firebase_admin
from firebase_admin import credentials, db
from telegram_bot import send_telegram_alert

# Initialize Firebase
try:
    # Use absolute path for the service account key
    base_dir = os.path.dirname(os.path.abspath(__file__))
    key_path = os.path.join(base_dir, "serviceAccountKey.json")
    
    if not os.path.exists(key_path):
        raise FileNotFoundError(f"Missing file: {key_path}")

    cred = credentials.Certificate(key_path)
    firebase_admin.initialize_app(cred, {
        'databaseURL': 'https://personcount-3bfa0-default-rtdb.firebaseio.com/'
    })
    ref = db.reference('person_count')
except Exception as e:
    print("\n[ERROR] Firebase Key Missing!")
    print("Please download your 'serviceAccountKey.json' from Firebase Console and place it in this folder.")
    print(f"Project Folder: {os.path.dirname(os.path.abspath(__file__))}")
    print(f"Error detail: {e}")
    exit()

model,cap = YOLO("yolov8n.pt"),cv2.VideoCapture(0)
os.makedirs("snapshots",exist_ok=True)
last_save=0
last_telegram_alert=0

while True:
    ret,frame=cap.read()
    if not ret:break

    r=model(frame)[0]
    person_count=int(sum(int(b.cls[0]) ==0 and b.conf[0]>0.5 for b in r.boxes))
    
    # Save person count to Firebase
    ref.set(person_count)

    # Send Telegram alert if person count is 1 or more (for testing)
    if person_count >= 1:
        current_time = datetime.now().timestamp()
        if current_time - last_telegram_alert > 60:
            send_telegram_alert(person_count)
            last_telegram_alert = current_time

    frame=r.plot()
    cv2.putText(frame,f"Persons:{person_count}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    if person_count>0 and(datetime.now().timestamp()-last_save)>=3:
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.rectangle(frame,(0,0),(450,60),(0,0,0),-1)
        cv2.putText(frame,f"{timestamp} | Persons: {person_count}",(10,35),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
        cv2.imwrite(f"snapshots/{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",frame)
        print(f" Saved snapshot")
        last_save=datetime.now().timestamp()

    cv2.imshow("Person Detection",frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
