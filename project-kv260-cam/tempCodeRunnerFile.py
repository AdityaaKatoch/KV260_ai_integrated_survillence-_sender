# people_age_gender_viz.py
# Original people + age/gender pipeline kept intact.
# Added a separate weapon-detection window (optional) that draws weapon boxes & labels.

import argparse, time, os
from collections import defaultdict
import numpy as np
import cv2
from ultralytics import YOLO

# ---------------- utils ----------------
def to_numpy(x):
    try:
        return x.detach().cpu().numpy()
    except Exception:
        try:
            return np.array(x)
        except:
            return np.array([])

def iou(a,b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    inter_x1 = max(ax1,bx1); inter_y1 = max(ay1,by1)
    inter_x2 = min(ax2,bx2); inter_y2 = min(ay2,by2)
    iw = max(0, inter_x2-inter_x1); ih = max(0, inter_y2-inter_y1)
    inter = iw*ih
    area_a = max(0, ax2-ax1)*max(0, ay2-ay1)
    area_b = max(0, bx2-bx1)*max(0, by2-by1)
    union = area_a + area_b - inter + 1e-9
    return inter/union

def age_bucket_to_mid(bucket_str):
    # bucket_str like "(25-32)" or "(60-100)"
    try:
        nums = [int(s) for s in bucket_str.strip("()").split("-")]
        return sum(nums)/len(nums)
    except:
        return None

def mid_to_10yr_bin(mid):
    if mid is None: return None
    if mid < 0: return None
    idx = int(mid // 10)
    if idx >= 6:
        return 6  # 60+
    return idx  # 0..5 -> 0-9,10-19,...50-59

# 10-year bin labels
AGE_BIN_LABELS = ['0-9','10-19','20-29','30-39','40-49','50-59','60+']

# colors (BGR)
COLOR_BG = (24,24,24)
COLOR_PANEL = (30,30,30)
COLOR_TEXT = (230,230,230)
COLOR_MALE = (204, 102, 0)    # orange-ish (BGR)
COLOR_FEMALE = (180, 0, 180)  # purple-ish
COLOR_UNKNOWN = (128,128,128)
COLOR_WEAPON_BOX = (0,0,255)
COLOR_WEAPON_TEXT = (255,255,255)

# ---------------- Model filenames (resolved relative to script) ----------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(SCRIPT_DIR, "weights")

FACE_PROTO = os.path.join(WEIGHTS_DIR, "deploy.prototxt.txt")
FACE_MODEL = os.path.join(WEIGHTS_DIR, "res10_300x300_ssd_iter_140000_fp16.caffemodel")
AGE_PROTO = os.path.join(WEIGHTS_DIR, "deploy_age.prototxt")
AGE_MODEL = os.path.join(WEIGHTS_DIR, "age_net.caffemodel")
GENDER_PROTO = os.path.join(WEIGHTS_DIR, "deploy_gender.prototxt")
GENDER_MODEL = os.path.join(WEIGHTS_DIR, "gender_net.caffemodel")

# basic checks
for p in [FACE_PROTO, FACE_MODEL, AGE_PROTO, AGE_MODEL, GENDER_PROTO, GENDER_MODEL]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing model file: {p}\nPut required files in {WEIGHTS_DIR}")

# age/gender meta
AGE_INTERVALS = ['(0-2)','(4-6)','(8-12)','(15-20)','(25-32)','(38-43)','(48-53)','(60-100)']
GENDER_LIST = ['Male','Female']
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# ---------------- Main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="0 for webcam or path/URL or RTSP")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--use_tracker", action="store_true")
    ap.add_argument("--face_every", type=int, default=12, help="frames between face checks")
    ap.add_argument("--weapon_every", type=int, default=1, help="run weapon detector every N frames (1 = every frame)")
    ap.add_argument("--weapon_conf", type=float, default=0.25, help="confidence for weapon detector (visual only)")
    args = ap.parse_args()

    try:
        src = int(args.source)
    except:
        src = args.source

    print("[*] Loading YOLOv8n (person detector)...")
    yolo = YOLO("yolov8n.pt")

    # optional weapon model (put weights/weapon_model.pt)
    weapon_model = None
    weapon_names = {}
    weapon_path = os.path.join(WEIGHTS_DIR, "weapon_model.pt")
    if os.path.exists(weapon_path):
        print("[*] Loading weapon model:", weapon_path)
        weapon_model = YOLO(weapon_path)
        try:
            weapon_names = weapon_model.names
        except:
            weapon_names = {}
        print("[*] Weapon model classes:", weapon_names)
    else:
        print("[*] No weapon_model.pt in weights/. Weapon window disabled unless you add it.")

    print("[*] Loading face, age & gender models from:", WEIGHTS_DIR)
    face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)
    age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
    gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)

    # stream: tracking if requested (people pipeline unchanged)
    if args.use_tracker:
        stream = yolo.track(source=src, conf=args.conf, tracker="bytetrack.yaml",
                            classes=[0], persist=True, stream=True, verbose=False, show=False)
    else:
        stream = yolo.predict(source=src, conf=args.conf, classes=[0], stream=True, verbose=False, show=False)

    cache = {}  # id -> {gender, age_mid, age_bin_idx, last_frame}
    frame_idx = 0
    start = time.time()
    total_frames = 0

    print("[*] Starting. Press q or ESC to quit.")
    for res in stream:
        frame_idx += 1
        total_frames += 1
        frame = res.plot()  # annotated frame from YOLO (people)
        h, w = frame.shape[:2]

        # ---- people pipeline (unchanged) ----
        boxes = getattr(res, "boxes", None)
        person_count = 0
        tracked_ids = set()
        xyxy = to_numpy(getattr(boxes, "xyxy", []))
        cls_np = to_numpy(getattr(boxes, "cls", []))
        ids_np = to_numpy(getattr(boxes, "id", [])) if getattr(boxes, "id", None) is not None else None

        if cls_np.size:
            mask = (cls_np == 0)
            person_count = int(mask.sum())
        else:
            person_count = len(xyxy)

        persons = []
        for idx, box in enumerate(xyxy):
            try:
                if cls_np.size and int(cls_np[idx]) != 0:
                    continue
            except:
                pass
            x1,y1,x2,y2 = [int(v) for v in box]
            pid = int(ids_np[idx]) if ids_np is not None and len(ids_np)>idx else idx
            persons.append((pid,(x1,y1,x2,y2)))
            tracked_ids.add(pid)

        # every face_every frames: detect faces and map to persons (unchanged)
        if frame_idx % args.face_every == 0 and len(persons)>0:
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300,300), (104.0,177.0,123.0))
            face_net.setInput(blob)
            dets = face_net.forward()
            faces = []
            for i in range(dets.shape[2]):
                conf = float(dets[0,0,i,2])
                if conf > 0.5:
                    box = dets[0,0,i,3:7] * np.array([w,h,w,h])
                    fx1,fy1,fx2,fy2 = box.astype(int)
                    fx1,fy1 = max(0,fx1-5), max(0,fy1-5)
                    fx2,fy2 = min(w-1,fx2+5), min(h-1,fy2+5)
                    faces.append((fx1,fy1,fx2,fy2,conf))

            # match faces to person boxes by IoU or center inside
            for pid,pbox in persons:
                best = None; best_score = 0.0
                for (fx1,fy1,fx2,fy2,conf) in faces:
                    cur_iou = iou(pbox, (fx1,fy1,fx2,fy2))
                    cx,cy = (fx1+fx2)//2, (fy1+fy2)//2
                    inside = (cx>=pbox[0] and cx<=pbox[2] and cy>=pbox[1] and cy<=pbox[3])
                    score = cur_iou + (0.25 if inside else 0.0)
                    if score > best_score:
                        best_score = score
                        best = (fx1,fy1,fx2,fy2,conf)
                if best is not None and best_score > 0.01:
                    fx1,fy1,fx2,fy2,_ = best
                    face_img = frame[fy1:fy2, fx1:fx2].copy()
                    if face_img.size == 0:
                        continue
                    blob2 = cv2.dnn.blobFromImage(face_img, 1.0, (227,227), MODEL_MEAN_VALUES, swapRB=False, crop=False)

                    # gender
                    gender_net.setInput(blob2)
                    gpred = gender_net.forward()
                    gidx = int(np.argmax(gpred[0]))
                    gender = GENDER_LIST[gidx]
                    gconf = float(gpred[0][gidx])

                    # age
                    age_net.setInput(blob2)
                    apred = age_net.forward()
                    aidx = int(np.argmax(apred[0]))
                    age_bucket = AGE_INTERVALS[aidx]
                    aconf = float(apred[0][aidx])
                    mid = age_bucket_to_mid(age_bucket)
                    bin_idx = mid_to_10yr_bin(mid)

                    cache[pid] = {
                        "gender": gender,
                        "gender_conf": gconf,
                        "age_bucket": age_bucket,
                        "age_conf": aconf,
                        "age_mid": mid,
                        "age_bin": bin_idx,
                        "last_update": frame_idx
                    }

        # compute aggregated stats from cache (use cached values for tracked IDs)
        totals = {"Male":0, "Female":0, "Unknown":0}
        bins_gender = {i:{"Male":0,"Female":0,"Unknown":0} for i in range(len(AGE_BIN_LABELS))}
        for pid in tracked_ids:
            info = cache.get(pid)
            if info:
                g = info.get("gender","Unknown")
                if g not in ("Male","Female"):
                    g = "Unknown"
                totals[g] = totals.get(g,0) + 1
                b = info.get("age_bin")
                if b is None:
                    bins_gender[len(AGE_BIN_LABELS)-1]["Unknown"] += 1
                else:
                    bins_gender[b][g] += 1
            else:
                totals["Unknown"] += 1
                bins_gender[len(AGE_BIN_LABELS)-1]["Unknown"] += 1

        # Draw right-side panel (unchanged)
        panel_w = 360
        pad = 12
        panel = np.full((h, panel_w, 3), COLOR_PANEL, dtype=np.uint8)

        # Title
        cv2.putText(panel, "LIVE SUMMARY", (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_TEXT, 2)
        cv2.putText(panel, f"Total persons: {person_count}", (pad, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)
        cv2.putText(panel, f"Male: {totals['Male']}", (pad, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_MALE, 2)
        cv2.putText(panel, f"Female: {totals['Female']}", (pad, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_FEMALE, 2)
        cv2.putText(panel, f"Unknown: {totals['Unknown']}", (pad, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_UNKNOWN, 2)

        # Bars: compute max count for scaling
        max_count = max(1, max((bins_gender[i]["Male"] + bins_gender[i]["Female"] + bins_gender[i]["Unknown"]) for i in bins_gender))
        bar_x = pad
        y0 = 190
        bar_h = 26
        gap = 12
        for i,label in enumerate(AGE_BIN_LABELS):
            male_c = bins_gender[i]["Male"]
            female_c = bins_gender[i]["Female"]
            unk_c = bins_gender[i]["Unknown"]
            total_bin = male_c + female_c + unk_c
            # left label
            cv2.putText(panel, f"{label}", (bar_x, y0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
            # bar area
            bar_len = panel_w - 2*pad - 100
            if max_count > 0:
                male_len = int((male_c / max_count) * bar_len)
                female_len = int((female_c / max_count) * bar_len)
                unk_len = int((unk_c / max_count) * bar_len)
            else:
                male_len = female_len = unk_len = 0
            bx = pad + 70
            by = y0
            # male portion
            if male_len > 0:
                cv2.rectangle(panel, (bx,by), (bx+male_len, by+bar_h), COLOR_MALE, -1)
            bx2 = bx + male_len
            if female_len > 0:
                cv2.rectangle(panel, (bx2,by), (bx2+female_len, by+bar_h), COLOR_FEMALE, -1)
            bx3 = bx2 + female_len
            if unk_len > 0:
                cv2.rectangle(panel, (bx3,by), (bx3+unk_len, by+bar_h), COLOR_UNKNOWN, -1)
            # numeric count
            cv2.putText(panel, f"{total_bin}", (pad+bar_len+80, y0+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
            y0 += bar_h + gap

        # stack panel to the right of frame
        out = np.full((h, w + panel_w, 3), 0, dtype=np.uint8)
        out[:, :w] = frame
        out[:, w:] = panel

        # show people visualization
        fps = total_frames / (time.time() - start + 1e-9)
        cv2.putText(out, f"FPS: {fps:.1f}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.imshow("Smart Surveillance - People + Age/Gender (viz)", out)

        # ---- NEW: weapon detection window (separate) ----
        if weapon_model is not None and (frame_idx % args.weapon_every == 0):
            # run weapon detection on the raw frame (visual-only)
            try:
                wres_list = weapon_model.predict(source=frame, conf=args.weapon_conf, stream=False, verbose=False)
                wres = wres_list[0]
                w_xyxy = to_numpy(getattr(wres.boxes, "xyxy", []))
                w_cls = to_numpy(getattr(wres.boxes, "cls", []))
                w_conf = to_numpy(getattr(wres.boxes, "conf", []))
            except Exception as e:
                # robust fallback: skip weapon detection this frame
                w_xyxy = np.empty((0,4)); w_cls = np.array([]); w_conf = np.array([])
                # print once
                # print("[!] weapon detect error:", e)

            weapons_vis = frame.copy()
            for i,box in enumerate(w_xyxy):
                x1,y1,x2,y2 = [int(v) for v in box]
                cid = int(w_cls[i]) if w_cls.size else -1
                confv = float(w_conf[i]) if w_conf.size else 0.0
                # label from model if available otherwise class id
                label = weapon_names.get(cid, str(cid)) if weapon_model is not None else str(cid)
                text = f"{label} {confv:.2f}"
                cv2.rectangle(weapons_vis, (x1,y1), (x2,y2), COLOR_WEAPON_BOX, 2)
                cv2.putText(weapons_vis, text, (x1, max(12,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WEAPON_TEXT, 1)
            # show weapon window
            cv2.putText(weapons_vis, f"Weapon FPS: {fps:.1f}", (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.imshow("Weapon Detection", weapons_vis)

        # handle key
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
