"""
Fire & Smoke Detection -- Desktop Application (Tkinter)
=========================================================
A multi-camera monitoring GUI built on top of the YOLO fire/smoke
detector. Lets you:

  - Load a YOLO .pt model trained/fine-tuned on fire/smoke classes
  - Add any number of cameras via an "Add Camera" dialog (webcam index,
    video file, or RTSP/HTTP stream URL)
  - View live annotated feeds in a grid, each with its own status
  - See a running, timestamped alert log for fire/smoke events
  - Remove a camera at any time; each camera runs in its own thread so
    one bad/slow source never blocks the others

Usage
-----
    python fire_smoke_gui_app.py

Then in the app:
    1. Click "Load YOLO Weights..." and select your trained best.pt
       (see train_yolo.py for how to produce one -- stock COCO weights
       have no fire/smoke classes and will warn you on load).
    2. Click "+ Add Camera", give it a name, and enter a source:
         - "0", "1", ...        webcam index
         - a file path          via the Browse button
         - "rtsp://..."         network camera stream
    3. Repeat for as many cameras as you want to monitor.

Dependencies
------------
    pip install ultralytics opencv-python pillow numpy
"""

import os
import threading
import queue
import time
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

try:
    from ultralytics import YOLO
except ImportError as e:
    raise SystemExit(
        "The 'ultralytics' package is required.\n"
        "Install it with: pip install ultralytics\n"
        f"Original error: {e}"
    )


FIRE_KEYWORDS = ("fire", "flame")
SMOKE_KEYWORDS = ("smoke",)


# ----------------------------------------------------------------------
# Model wrapper -- shared (thread-safe) across all camera workers so the
# weights only load once, no matter how many cameras are added.
# ----------------------------------------------------------------------
class SharedYoloModel:
    def __init__(self, weights_path, conf=0.35, iou=0.45):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.lock = threading.Lock()

        self.class_names = self.model.names
        self.fire_ids = {i for i, n in self.class_names.items()
                          if any(k in n.lower() for k in FIRE_KEYWORDS)}
        self.smoke_ids = {i for i, n in self.class_names.items()
                           if any(k in n.lower() for k in SMOKE_KEYWORDS)}

    def infer(self, frame):
        with self.lock:  # ultralytics inference is not guaranteed thread-safe
            results = self.model.predict(frame, conf=self.conf, iou=self.iou, verbose=False)[0]

        fire_dets, smoke_dets = [], []
        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if cls_id in self.fire_ids:
                    fire_dets.append((x1, y1, x2, y2, confidence))
                elif cls_id in self.smoke_ids:
                    smoke_dets.append((x1, y1, x2, y2, confidence))
        return fire_dets, smoke_dets


def annotate_frame(frame, fire_dets, smoke_dets):
    for (x1, y1, x2, y2, conf) in fire_dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"FIRE {conf:.2f}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    for (x1, y1, x2, y2, conf) in smoke_dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(frame, f"SMOKE {conf:.2f}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
    return frame


# ----------------------------------------------------------------------
# Background capture + inference thread, one per camera.
# ----------------------------------------------------------------------
class CameraWorker(threading.Thread):
    """Captures frames from one source, runs detection, and hands the
    latest annotated frame + any alerts to the GUI thread via queues.
    Tkinter widgets must only be touched from the main thread, so this
    thread never touches the GUI directly."""

    def __init__(self, cam_name, source, shared_model, alert_cooldown=3.0):
        super().__init__(daemon=True)
        self.cam_name = cam_name
        self.source = source
        self.shared_model = shared_model
        self.alert_cooldown = alert_cooldown

        self.frame_queue = queue.Queue(maxsize=1)
        self.alert_queue = queue.Queue()
        self.stop_event = threading.Event()

        self._last_fire_alert = 0.0
        self._last_smoke_alert = 0.0
        self.status = "starting"

    def run(self):
        cap_source = int(self.source) if str(self.source).isdigit() else self.source
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            self.status = "error: could not open source"
            self.alert_queue.put(("ERROR", f"{self.cam_name}: could not open source '{self.source}'"))
            return

        self.status = "running"
        while not self.stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                self.status = "ended"
                break

            fire_dets, smoke_dets = self.shared_model.infer(frame)
            annotated = annotate_frame(frame.copy(), fire_dets, smoke_dets)

            now = time.time()
            if fire_dets and now - self._last_fire_alert > self.alert_cooldown:
                self._last_fire_alert = now
                self.alert_queue.put(("FIRE", f"{self.cam_name}: FIRE DETECTED ({len(fire_dets)} region(s))"))
            if smoke_dets and now - self._last_smoke_alert > self.alert_cooldown:
                self._last_smoke_alert = now
                self.alert_queue.put(("SMOKE", f"{self.cam_name}: SMOKE DETECTED ({len(smoke_dets)} region(s))"))

            # Keep only the newest frame -- drop stale ones so the GUI
            # never lags behind if inference is slower than capture.
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(annotated)

        cap.release()
        if self.status == "running":
            self.status = "stopped"

    def stop(self):
        self.stop_event.set()


# ----------------------------------------------------------------------
# "Add Camera" dialog
# ----------------------------------------------------------------------
class AddCameraDialog(tk.Toplevel):
    def __init__(self, parent, on_add):
        super().__init__(parent)
        self.title("Add Camera")
        self.resizable(False, False)
        self.on_add = on_add

        ttk.Label(self, text="Camera name:").grid(row=0, column=0, sticky="w", padx=8, pady=(10, 2))
        self.name_entry = ttk.Entry(self, width=36)
        self.name_entry.grid(row=1, column=0, padx=8)
        self.name_entry.insert(0, "Camera")

        ttk.Label(self, text="Source (webcam index, file path, or RTSP/HTTP URL):").grid(
            row=2, column=0, sticky="w", padx=8, pady=(10, 2))
        self.source_entry = ttk.Entry(self, width=36)
        self.source_entry.grid(row=3, column=0, padx=8)
        self.source_entry.insert(0, "0")

        btn_frame = ttk.Frame(self)
        btn_frame.grid(row=4, column=0, pady=12)
        ttk.Button(btn_frame, text="Browse file...", command=self._browse).grid(row=0, column=0, padx=4)
        ttk.Button(btn_frame, text="Add", command=self._submit).grid(row=0, column=1, padx=4)
        ttk.Button(btn_frame, text="Cancel", command=self.destroy).grid(row=0, column=2, padx=4)

        self.grab_set()
        self.name_entry.focus_set()

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if path:
            self.source_entry.delete(0, tk.END)
            self.source_entry.insert(0, path)

    def _submit(self):
        name = self.name_entry.get().strip() or "Camera"
        source = self.source_entry.get().strip()
        if not source:
            messagebox.showerror("Missing source", "Please enter a camera source.")
            return
        self.on_add(name, source)
        self.destroy()


# ----------------------------------------------------------------------
# One video tile in the grid
# ----------------------------------------------------------------------
class CameraPanel(ttk.Frame):
    def __init__(self, parent, worker, on_remove, thumb_size=(320, 240)):
        super().__init__(parent, borderwidth=2, relief="groove")
        self.worker = worker
        self.on_remove = on_remove
        self.thumb_size = thumb_size

        header = ttk.Frame(self)
        header.pack(fill="x", padx=4, pady=2)
        ttk.Label(header, text=worker.cam_name, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(header, text="Remove", command=self._remove).pack(side="right")

        self.video_label = ttk.Label(self)
        self.video_label.pack(padx=4, pady=4)

        self.status_label = ttk.Label(self, text="starting...", foreground="gray")
        self.status_label.pack(padx=4, pady=(0, 4))

        self._imgtk = None  # keep a reference alive -- Tkinter drops GC'd images

    def update_frame(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb).resize(self.thumb_size)
        self._imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self._imgtk)
        self.status_label.configure(text=self.worker.status)

    def _remove(self):
        self.on_remove(self.worker.cam_name)


# ----------------------------------------------------------------------
# Main application window
# ----------------------------------------------------------------------
class FireSmokeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Fire & Smoke Detection - Multi-Camera Monitor")
        self.geometry("1100x780")

        self.shared_model = None
        self.workers = {}   # cam_name -> CameraWorker
        self.panels = {}    # cam_name -> CameraPanel

        self._build_toolbar()
        self._build_camera_grid()
        self._build_alert_log()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._poll_workers)

    # ---------------- UI construction ----------------
    def _build_toolbar(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)

        ttk.Button(bar, text="Load YOLO Weights...", command=self._load_weights).pack(side="left", padx=4)
        self.weights_label = ttk.Label(bar, text="No model loaded", foreground="red")
        self.weights_label.pack(side="left", padx=8)

        self.add_cam_btn = ttk.Button(bar, text="+ Add Camera", command=self._open_add_camera, state="disabled")
        self.add_cam_btn.pack(side="right", padx=4)

    def _build_camera_grid(self):
        self.grid_frame = ttk.Frame(self)
        self.grid_frame.pack(fill="both", expand=True, padx=8, pady=4)

    def _build_alert_log(self):
        log_frame = ttk.LabelFrame(self, text="Alert Log")
        log_frame.pack(fill="x", padx=8, pady=6)

        self.alert_listbox = tk.Listbox(log_frame, height=8)
        self.alert_listbox.pack(fill="x", padx=4, pady=4, side="left", expand=True)

        scroll = ttk.Scrollbar(log_frame, command=self.alert_listbox.yview)
        scroll.pack(side="right", fill="y")
        self.alert_listbox.config(yscrollcommand=scroll.set)

    # ---------------- Model ----------------
    def _load_weights(self):
        path = filedialog.askopenfilename(
            title="Select YOLO weights (.pt)",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.shared_model = SharedYoloModel(path)
        except Exception as e:
            messagebox.showerror("Failed to load model", str(e))
            return

        names = list(self.shared_model.class_names.values())
        if not self.shared_model.fire_ids and not self.shared_model.smoke_ids:
            messagebox.showwarning(
                "No fire/smoke classes found",
                f"This model's classes are: {names}\n\n"
                "It does not include 'fire' or 'smoke' classes, so "
                "detections will likely be empty. Use a model fine-tuned "
                "on a fire/smoke dataset (see train_yolo.py).",
            )

        self.weights_label.configure(text=f"Model: {os.path.basename(path)}", foreground="green")
        self.add_cam_btn.configure(state="normal")

    # ---------------- Cameras ----------------
    def _open_add_camera(self):
        if self.shared_model is None:
            messagebox.showerror("No model loaded", "Load YOLO weights first.")
            return
        AddCameraDialog(self, self._add_camera)

    def _add_camera(self, name, source):
        if name in self.workers:
            messagebox.showerror("Duplicate name", f"A camera named '{name}' already exists.")
            return

        worker = CameraWorker(name, source, self.shared_model)
        worker.start()
        self.workers[name] = worker

        panel = CameraPanel(self.grid_frame, worker, self._remove_camera)
        self.panels[name] = panel
        self._relayout_grid()

    def _remove_camera(self, name):
        worker = self.workers.pop(name, None)
        if worker:
            worker.stop()
        panel = self.panels.pop(name, None)
        if panel:
            panel.destroy()
        self._relayout_grid()

    def _relayout_grid(self, columns=3):
        for i, panel in enumerate(self.panels.values()):
            row, col = divmod(i, columns)
            panel.grid(row=row, column=col, padx=6, pady=6, sticky="n")

    # ---------------- Poll loop (runs on the main/GUI thread) ----------------
    def _poll_workers(self):
        for name, worker in list(self.workers.items()):
            panel = self.panels.get(name)
            if panel is None:
                continue
            try:
                frame = worker.frame_queue.get_nowait()
                panel.update_frame(frame)
            except queue.Empty:
                pass

            while True:
                try:
                    kind, message = worker.alert_queue.get_nowait()
                except queue.Empty:
                    break
                self._log_alert(kind, message)

        self.after(30, self._poll_workers)

    def _log_alert(self, kind, message):
        ts = datetime.now().strftime("%H:%M:%S")
        self.alert_listbox.insert(tk.END, f"[{ts}] {message}")
        self.alert_listbox.see(tk.END)
        if kind in ("FIRE", "SMOKE"):
            self.bell()  # lightweight desktop alert sound

    def _on_close(self):
        for worker in self.workers.values():
            worker.stop()
        self.destroy()


if __name__ == "__main__":
    app = FireSmokeApp()
    app.mainloop()
