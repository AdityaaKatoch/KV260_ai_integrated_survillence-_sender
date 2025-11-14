"""
Encrypted live stream sender that runs person + weapon detection first,
then sends the annotated frame + microphone audio to receiver.
"""

import socket, struct, cv2, sounddevice as sd, threading, time, numpy as np, json, os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from ultralytics import YOLO

# ---------------- CONFIG ----------------
VIDEO_HOST = "192.168.134.119"   # <-- receiver IP or Tailscale IP
VIDEO_PORT = 5000
AUDIO_HOST = "192.168.134.119"
AUDIO_PORT = 5001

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
