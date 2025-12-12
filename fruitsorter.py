import cv2
import time
import threading
from pathlib import Path
from typing import List, Optional

import tkinter as tk
from tkinter import Label, Button, filedialog, StringVar, IntVar, messagebox
from PIL import Image, ImageTk

from ultralytics import YOLO
from Arm_Lib import Arm_Device



# Configurations

IMG_SIZE = 320
CONF_THRESH = 0.78
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480
CAM_INDEX = 1           
DETECTION_COOLDOWN = 0.2  # seconds to wait after a move before accepting detections



# Arm controller

class ArmController:
    def __init__(self):
        self.arm = Arm_Device()
        time.sleep(0.1)

    def write(self, sid, pos, t):
        self.arm.Arm_serial_servo_write(sid, pos, t)

    def clamp(self, closed: bool):
        # gripper values when clamping
        self.write(6, 123 if closed else 10, 400)
        time.sleep(0.4)

    def move(self, positions, t=500):
        for i, pos in enumerate(positions, start=1):
            self.write(i, pos, t)
            time.sleep(0.01)
        time.sleep(t / 1000)

    def cleanup(self):
        try:
            del self.arm
        except Exception:
            pass


# Preset poses
P_FRONT = [90, 75, 0, 30, 90]
P_RIGHT = [0, 75, 0, 30, 90]
P_RIGHT_TOP = [0, 75, 0, 60, 90]
P_LEFT_TOP = [180, 75, 0, 60, 90]
P_LEFT = [180, 75, 0, 30, 90]
P_TOP = [90, 80, 50, 50, 90]
P_REST = [90, 90, 0, 5, 90]


def move_object(arm: ArmController, side: str):
    """Blocking move sequence for the arm."""
    arm.clamp(False)
    arm.move(P_FRONT, 1000)
    arm.clamp(True)
    arm.move(P_TOP, 1000)

    if side == "left":
        arm.move(P_LEFT, 1000)
        arm.clamp(False)
        arm.move(P_LEFT_TOP, 500)
    else:
        arm.move(P_RIGHT, 1000)
        arm.clamp(False)
        arm.move(P_RIGHT_TOP, 500)

    arm.move(P_TOP, 1000)
    arm.move(P_REST, 1000)


# YOLO detector

class Vision:
    def __init__(self, model_path: str = "sort.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        """Run YOLO on the given frame and return a list of detections.

        Each detection is a dict: {"label", "confidence", "bbox"}
        bbox is (x1, y1, x2, y2) in original frame coordinates.
        """
        h, w = frame.shape[:2]
        scale = IMG_SIZE / max(h, w)
        if scale < 1:
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(frame, (new_w, new_h))
        else:
            img = frame.copy()
            scale = 1

        # Run the model
        result = self.model(img, conf=CONF_THRESH, verbose=False)[0]
        if not hasattr(result, "boxes") or len(result.boxes) == 0:
            return []

        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            if scale != 1:
                x1, y1, x2, y2 = (int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale))
            else:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])
            detections.append({"label": label, "confidence": conf, "bbox": (x1, y1, x2, y2)})
        return detections


def is_edible(label: str) -> bool:
    bad = ["rotten", "bad", "mold", "decay", "spoiled", "bruise"]
    l = label.lower()
    return not any(k in l for k in bad)

# Main GUI app

class FruitSorter:
    def __init__(self, root):
        self.root = root
        self.root.title("Fruit Sorter")

        # state
        self.mode = "idle"               # "idle", "camera"
        self.cap: Optional[cv2.VideoCapture] = None
        self.image_list: List[Path] = []
        self.img_i = 0

        # hardware
        self.vision = Vision()
        self.arm = ArmController()

        # shared frame and detection state
        self.latest_frame = None          # most recent raw BGR frame from camera
        self.latest_frame_lock = threading.Lock()

        self.last_detections = None       # last detection results (list)
        self.detections_lock = threading.Lock()

        # control flags
        self.running = False
        self.pause_detection = threading.Event()   # set when detection pauses during arm movement
        self.pause_detection.clear()

        self.moving = threading.Event()  # indicates the arm is moving

        # GUI variables
        self.good = IntVar(value=0)
        self.bad = IntVar(value=0)
        self.status = StringVar(value="Idle")

        self._build_gui()

        # For display
        self.display_frame = None
        self.display_imgtk = None
        self.root.after(30, self.update_display)  # ~33 FPS GUI refresh

        # Threads
        self.capture_thread = None
        self.detect_thread = None

    # GUI ----------------------
    def _build_gui(self):
        left = tk.Frame(self.root, width=240, padx=10, pady=10)
        left.pack(side="left", fill="y")

        tk.Label(left, text="Fruit Sorter", font=("Arial", 18, "bold")).pack(pady=5)
        tk.Label(left, textvariable=self.status).pack(pady=5)

      
        Button(left, text="Start Camera", command=self.start_cam).pack(fill="x", pady=4)
        Button(left, text="Start", bg="#4caf50", fg="white", command=self.start).pack(fill="x", pady=4)
        Button(left, text="Stop", bg="#f44336", fg="white", command=self.stop).pack(fill="x", pady=4)

        tk.Label(left, text="Edible → RIGHT").pack(pady=(10, 0))
        tk.Label(left, textvariable=self.good, fg="green", font=("Arial", 20)).pack()

        tk.Label(left, text="Rotten → LEFT").pack(pady=(10, 0))
        tk.Label(left, textvariable=self.bad, fg="red", font=("Arial", 20)).pack()

        Button(left, text="Quit", command=self.quit).pack(fill="x", pady=10)

        # video preview
        right = tk.Frame(self.root, bg="black")
        right.pack(side="right", fill="both", expand=True)

        self.video_label = Label(right, bg="black")
        self.video_label.pack(expand=True)

    # GUI event handlers -------
  
    def start_cam(self):
        if self.cap and self.cap.isOpened():
            return self.status.set("Camera already running")

        cap = cv2.VideoCapture(CAM_INDEX)
        # try some camera properties to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            cap.release()
            self.cap = None
            messagebox.showerror("Camera", f"Cannot open camera index {CAM_INDEX}.")
            return self.status.set("Camera failed")

        self.cap = cap
        self.mode = "camera"
        self.status.set("Camera ready")

    def start(self):
        if self.running:
            return

    

        self.running = True
        self.pause_detection.clear()
        self.moving.clear()

        # start capture thread
        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.capture_thread.start()

        # start detection thread
        self.detect_thread = threading.Thread(target=self.detect_loop, daemon=True)
        self.detect_thread.start()

        self.status.set("Processing...")

    def stop(self):
        self.running = False
        self.pause_detection.clear()
        self.moving.clear()
        self.status.set("Stopped")

    def quit(self):
        self.stop()
        time.sleep(0.1)
        if self.cap and self.cap.isOpened():
            try:
                self.cap.release()
            except Exception:
                pass
        try:
            self.arm.cleanup()
        except Exception:
            pass
        self.root.quit()
        self.root.destroy()

    # --------------------------
    # Capture thread: continuously update latest_frame (for GUI) and provide freshest frame to detection when requested
    # --------------------------
    def capture_loop(self):
        while self.running:
            if self.mode == "camera":
                if not self.cap or not self.cap.isOpened():
                    # Try to reopen camera once
                    try:
                        self.cap = cv2.VideoCapture(CAM_INDEX)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        self.cap = None

                if not self.cap or not self.cap.isOpened():
                    self.status.set("Camera disconnected")
                    time.sleep(0.5)
                    continue

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

                with self.latest_frame_lock:
                    self.latest_frame = frame

                # small sleep to avoid tight loop; camera capture rate will be the limiter
                time.sleep(0.005)

            else:
                # files mode: cycle through list but still set latest_frame
                if not self.image_list:
                    time.sleep(0.2)
                    continue
                frame = cv2.imread(str(self.image_list[self.img_i]))
                self.img_i = (self.img_i + 1) % len(self.image_list)
                with self.latest_frame_lock:
                    self.latest_frame = frame
                time.sleep(0.05)

    # Detection thread: always picks the freshest available frame and runs YOLO on it.
    # When a target is found, spawn a separate thread to perform the arm movement so the capture/display stays live.
    def detect_loop(self):
        while self.running:
            if self.pause_detection.is_set() or self.moving.is_set():
                # detection paused during arm movement
                time.sleep(0.01)
                continue

            # copy the freshest frame
            with self.latest_frame_lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is None:
                time.sleep(0.01)
                continue

            # run detection on the freshest frame
            try:
                detections = self.vision.detect(frame)
            except Exception as e:
                # if model crashes, report and continue
                print("Detection error:", e)
                detections = []

            # update latest detections (used for overlay)
            with self.detections_lock:
                self.last_detections = (detections, frame.shape[:2])  # store frame size too

            # If we found a detection, pick best and act
            if detections:
                detections.sort(key=lambda d: d["confidence"], reverse=True)
                best = detections[0]
                label = best["label"]
                target = "right" if is_edible(label) else "left"

                # update counters in GUI thread-safe way
                if target == "right":
                    self.root.after(0, lambda: self.good.set(self.good.get() + 1))
                else:
                    self.root.after(0, lambda: self.bad.set(self.bad.get() + 1))

                # pause detection and perform move in separate thread
                if not self.moving.is_set():
                    # set flags and spawn move thread
                    self.moving.set()
                    self.pause_detection.set()
                    t = threading.Thread(target=self._move_and_resume, args=(target,), daemon=True)
                    t.start()

            # small throttle — YOLO processing time is dominant; this avoids busy waiting
            time.sleep(0.005)

    def _move_and_resume(self, target: str):
        """Perform the arm move (blocking) but keep capture and GUI responsive. After move, clear stale detections.

        This runs in its own thread so the detect_loop can remain alive (but paused).
        """
        try:
            move_object(self.arm, target)
        except Exception as e:
            print("Arm move error:", e)

        # cooldown: discard stale detection results and wait for fresh frames
        with self.detections_lock:
            self.last_detections = None

        # small wait to allow camera/latest_frame to refresh (avoid reprocessing the same object)
        time.sleep(DETECTION_COOLDOWN)

        # resume detection
        self.pause_detection.clear()
        self.moving.clear()

    # --------------------------
    # GUI display update
    # --------------------------
    def update_display(self):
        # Grab the latest frame for display
        with self.latest_frame_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()

        if frame is not None:
            display = frame.copy()

            # overlay the latest detection boxes (if any)
            with self.detections_lock:
                detections_info = self.last_detections

            if detections_info:
                detections, (h, w) = detections_info
                # draw on the display frame (coordinates already in original frame space)
                if detections:
                    # draw only the highest-confidence detection to avoid clutter
                    best = max(detections, key=lambda d: d["confidence"])
                    x1, y1, x2, y2 = best["bbox"]
                    txt = f"{best['label']} {best['confidence']:.2f}"
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display, txt, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # convert color and resize for Tkinter
            try:
                display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            except Exception:
                display_rgb = display

            img = Image.fromarray(display_rgb).resize((DISPLAY_WIDTH, DISPLAY_HEIGHT))
            self.display_imgtk = ImageTk.PhotoImage(img)
            self.video_label.imgtk = self.display_imgtk
            self.video_label.configure(image=self.display_imgtk)
        else:
            # show blank
            blank = Image.new("RGB", (DISPLAY_WIDTH, DISPLAY_HEIGHT), (30, 30, 30))
            self.display_imgtk = ImageTk.PhotoImage(blank)
            self.video_label.imgtk = self.display_imgtk
            self.video_label.configure(image=self.display_imgtk)

        # schedule next update
        self.root.after(30, self.update_display)


# --------------------------
# Main
# --------------------------

def main():
    root = tk.Tk()
    app = FruitSorter(root)
    root.protocol("WM_DELETE_WINDOW", app.quit)
    root.mainloop()


if __name__ == "__main__":
    main()