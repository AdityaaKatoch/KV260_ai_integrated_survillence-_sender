import socket
import struct
import cv2
import sounddevice as sd
import threading
import time
import numpy as np
import json
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from ultralytics import YOLO

# ---------------- CONFIG ----------------
VIDEO_HOST = "192.168.134.119"   # <-- receiver IP or Tailscale IP
VIDEO_PORT = 5003
AUDIO_HOST = "192.168.134.119"
AUDIO_PORT = 5004

API_KEY = b"Abhilash22"
NONCE = b"0123456789ab"        # 12 bytes demo nonce

SAMPLE_RATE = 44100
CHANNELS = 1
AUDIO_CHUNK = 2048
# ----------------------------------------

key = API_KEY.ljust(32, b"0")[:32]
aesgcm = AESGCM(key)

# ---------- AUDIO THREAD ----------
def audio_sender(sock):
    def callback(indata, frames, time, status):
        try:
            enc = aesgcm.encrypt(NONCE, indata.tobytes(), None)
            sock.sendall(struct.pack("!I", len(enc)) + enc)
        except Exception as e:
            print("[Audio] send error:", e)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                        dtype='float32', blocksize=AUDIO_CHUNK, callback=callback):
        print("[SENDER] Audio streaming ...")
        sd.sleep(10**9)

# ---------- VIDEO + DETECTION ----------
def video_sender(sock):
    # Load models once
    print("[*] Loading YOLOv8 person model...")
    person_model = YOLO("yolov8n.pt")
    weapon_model_path = os.path.join("weights", "weapon_model.pt")
    weapon_model = YOLO(weapon_model_path) if os.path.exists(weapon_model_path) else None

    # Load face, age, and gender models
    print("[*] Loading face, age & gender models...")
    face_net = cv2.dnn.readNetFromCaffe("weights/deploy.prototxt.txt", "weights/res10_300x300_ssd_iter_140000_fp16.caffemodel")
    age_net = cv2.dnn.readNetFromCaffe("weights/deploy_age.prototxt", "weights/age_net.caffemodel")
    gender_net = cv2.dnn.readNetFromCaffe("weights/deploy_gender.prototxt", "weights/gender_net.caffemodel")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam"); return

    print("[SENDER] Streaming with detection... Press 'q' to stop.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]

        # --- Person detection ---
        pres = person_model(frame, conf=0.35, classes=[0], verbose=False)[0]
        people = pres.boxes.xyxy.cpu().numpy() if pres.boxes else np.empty((0,4))
        for (x1,y1,x2,y2) in people.astype(int):
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame,"Person",(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

        # --- Weapon detection (if model exists) ---
        if weapon_model:
            wres = weapon_model(frame, conf=0.25, verbose=False)[0]
            for b,cls,conf in zip(wres.boxes.xyxy.cpu().numpy(),
                                   wres.boxes.cls.cpu().numpy(),
                                   wres.boxes.conf.cpu().numpy()):
                x1,y1,x2,y2 = b.astype(int)
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(frame,f"Weapon {conf:.2f}",(x1,y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        # --- Face, Age, and Gender detection ---
        for (x1, y1, x2, y2) in people.astype(int):  # Iterate through detected people
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0: continue

            # Prepare input for DNN models (age and gender)
            blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), (78.4263377603, 87.7689143744, 114.895847746), swapRB=False, crop=False)

            # Gender detection
            gender_net.setInput(blob)
            gender_pred = gender_net.forward()
            gender = "Male" if gender_pred[0][0] > gender_pred[0][1] else "Female"
            gender_conf = max(gender_pred[0])

            # Age detection
            age_net.setInput(blob)
            age_pred = age_net.forward()
            age_bucket = age_pred.argmax()
            age = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"][age_bucket]
            age_conf = age_pred[0][age_bucket]

            # Display age and gender on the frame
            cv2.putText(frame, f"{gender} ({age})", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        # --- Encrypt & send frame ---
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok: continue
        enc = aesgcm.encrypt(NONCE, buf.tobytes(), None)
        try:
            sock.sendall(struct.pack("!I", len(enc)) + enc)
        except Exception as e:
            print("[Video] send error:", e)
            break

        # local preview (optional)
        cv2.imshow("Sender preview (detected)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release(); cv2.destroyAllWindows()

# ---------- MAIN ----------
def main():
    # Connect sockets
    vsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    vsock.connect((VIDEO_HOST, VIDEO_PORT))
    print("[SENDER] Connected to video receiver.")

    asock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    asock.connect((AUDIO_HOST, AUDIO_PORT))
    print("[SENDER] Connected to audio receiver.")

    # Start audio thread
    threading.Thread(target=audio_sender, args=(asock,), daemon=True).start()
    # Start video+detect
    video_sender(vsock)

    vsock.close(); asock.close()
    print("[SENDER] Closed.")

if __name__ == "__main__":
    main()
