"""
Fire & Smoke Monitor - deployable Tkinter desktop application.

Features
--------
- Persistent JSON configuration
- Automatic YOLO model loading from saved path or models/best.pt
- Manual model selection, copied into application data
- Automatic USB camera discovery
- Manual webcam / video file / RTSP / HTTP camera sources
- Saved camera configuration restored on next launch
- Multiple camera capture workers running independently
- Central batched YOLO inference worker for multi-camera detection
- Separate fire/smoke confidence thresholds
- Alert cooldown and consecutive-frame confirmation
- Settings dialog
- Optional Windows "run at login" startup entry
- Rotating application log
"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import platform
import queue
import shutil
import sys
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "The 'ultralytics' package is required.\n"
        "Install dependencies with:\n"
        "pip install ultralytics opencv-python pillow"
    ) from exc


APP_NAME = "FireSmokeMonitor"
FIRE_KEYWORDS = ("fire", "flame")
SMOKE_KEYWORDS = ("smoke",)


def app_data_dir() -> Path:
    """Return a writable per-user application data directory."""
    if platform.system() == "Windows":
        root = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        path = root / APP_NAME
    elif platform.system() == "Darwin":
        path = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        path = Path.home() / ".local" / "share" / APP_NAME

    path.mkdir(parents=True, exist_ok=True)
    (path / "models").mkdir(exist_ok=True)
    (path / "logs").mkdir(exist_ok=True)
    return path


DATA_DIR = app_data_dir()
CONFIG_PATH = DATA_DIR / "config.json"
LOG_PATH = DATA_DIR / "logs" / "app.log"


def setup_logging():
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = RotatingFileHandler(
            LOG_PATH,
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(threadName)s | %(message)s"
            )
        )
        logger.addHandler(handler)

    return logger


LOGGER = setup_logging()


@dataclass
class CameraConfig:
    id: str
    name: str
    source: str
    enabled: bool = True
    auto_discovered: bool = False

    @classmethod
    def create(cls, name: str, source: str, auto_discovered: bool = False):
        return cls(
            id=str(uuid.uuid4()),
            name=name,
            source=str(source),
            enabled=True,
            auto_discovered=auto_discovered,
        )


DEFAULT_SETTINGS = {
    "model_path": "",
    "fire_conf_threshold": 0.70,
    "smoke_conf_threshold": 0.80,
    "yolo_conf_threshold": 0.25,
    "iou_threshold": 0.45,
    "alert_cooldown": 3.0,
    "confirmation_frames": 3,
    "auto_detect_usb_cameras": True,
    "usb_scan_max_index": 8,
    "start_with_system": False,
    "window_geometry": "1180x820",
    "cameras": [],
}


class ConfigManager:
    def __init__(self, path: Path):
        self.path = path
        self.data = dict(DEFAULT_SETTINGS)
        self.load()

    def load(self):
        if not self.path.exists():
            self.save()
            return

        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except Exception:
            LOGGER.exception("Failed to load config; using defaults")

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def cameras(self):
        result = []
        for item in self.data.get("cameras", []):
            try:
                result.append(CameraConfig(**item))
            except TypeError:
                LOGGER.warning("Skipping invalid camera config: %r", item)
        return result

    def set_cameras(self, cameras):
        self.data["cameras"] = [asdict(c) for c in cameras]
        self.save()


def executable_command() -> str:
    """Command used for Windows startup registration."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}"'
    script = Path(sys.argv[0]).resolve()
    return f'"{sys.executable}" "{script}"'


def set_windows_startup(enabled: bool):
    """Enable/disable launch at Windows user login through HKCU Run."""
    if platform.system() != "Windows":
        return

    import winreg

    key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
    with winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        key_path,
        0,
        winreg.KEY_SET_VALUE,
    ) as key:
        if enabled:
            winreg.SetValueEx(
                key,
                APP_NAME,
                0,
                winreg.REG_SZ,
                executable_command(),
            )
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
            except FileNotFoundError:
                pass


def source_for_cv2(source: str):
    source = str(source).strip()
    return int(source) if source.isdigit() else source


def probe_camera(index: int) -> bool:
    """Quickly check whether a local camera index can be opened."""
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    try:
        if not cap.isOpened():
            return False
        ok, _ = cap.read()
        return bool(ok)
    finally:
        cap.release()


class ModelManager:
    def __init__(self, config: ConfigManager):
        self.config = config
        self.model = None
        self.model_path = ""
        self.class_names = {}
        self.fire_ids = set()
        self.smoke_ids = set()
        self.lock = threading.RLock()

    def discover_model(self) -> str | None:
        candidates = []

        saved = self.config.data.get("model_path", "")
        if saved:
            candidates.append(Path(saved))

        app_dir = Path(sys.argv[0]).resolve().parent
        candidates.extend(
            [
                DATA_DIR / "models" / "selected_model.pt",
                app_dir / "models" / "best.pt",
                app_dir / "best.pt",
            ]
        )

        for path in candidates:
            if path.exists() and path.is_file():
                return str(path)
        return None

    def load(self, path: str):
        path = str(Path(path).resolve())
        LOGGER.info("Loading YOLO model: %s", path)

        model = YOLO(path)
        names = model.names

        fire_ids = {
            i for i, name in names.items()
            if any(k in name.lower() for k in FIRE_KEYWORDS)
        }
        smoke_ids = {
            i for i, name in names.items()
            if any(k in name.lower() for k in SMOKE_KEYWORDS)
        }

        if not fire_ids and not smoke_ids:
            raise ValueError(
                f"Model classes are {list(names.values())}. "
                "No class name contains fire/flame/smoke."
            )

        with self.lock:
            self.model = model
            self.model_path = path
            self.class_names = names
            self.fire_ids = fire_ids
            self.smoke_ids = smoke_ids

        self.config.data["model_path"] = path
        self.config.save()

    def infer_batch(self, frames):
        with self.lock:
            if self.model is None:
                return [([], []) for _ in frames]

            results = self.model.predict(
                frames,
                conf=float(self.config.data["yolo_conf_threshold"]),
                iou=float(self.config.data["iou_threshold"]),
                verbose=False,
            )

            output = []
            fire_threshold = float(self.config.data["fire_conf_threshold"])
            smoke_threshold = float(self.config.data["smoke_conf_threshold"])

            for result in results:
                fire_dets = []
                smoke_dets = []

                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        if cls_id in self.fire_ids and confidence >= fire_threshold:
                            fire_dets.append((x1, y1, x2, y2, confidence))
                        elif cls_id in self.smoke_ids and confidence >= smoke_threshold:
                            smoke_dets.append((x1, y1, x2, y2, confidence))

                output.append((fire_dets, smoke_dets))

            return output


def annotate_frame(frame, fire_dets, smoke_dets):
    for x1, y1, x2, y2, conf in fire_dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            frame,
            f"FIRE {conf:.0%}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )

    for x1, y1, x2, y2, conf in smoke_dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(
            frame,
            f"SMOKE {conf:.0%}",
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 0),
            2,
        )

    return frame


class CameraCaptureWorker(threading.Thread):
    """One independent capture thread per camera."""

    def __init__(self, camera: CameraConfig):
        super().__init__(daemon=True, name=f"Capture-{camera.name}")
        self.camera = camera
        self.latest_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.status = "starting"

    def _put_latest(self, item):
        if self.latest_queue.full():
            try:
                self.latest_queue.get_nowait()
            except queue.Empty:
                pass
        self.latest_queue.put_nowait(item)

    def run(self):
        source = source_for_cv2(self.camera.source)
        backend = (
            cv2.CAP_DSHOW
            if platform.system() == "Windows" and isinstance(source, int)
            else cv2.CAP_ANY
        )

        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            self.status = "error: cannot open source"
            LOGGER.error("Could not open camera %s (%s)", self.camera.name, source)
            return

        # Keep live streams responsive where backend supports it.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.status = "running"

        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.status = "disconnected"
                    time.sleep(0.5)
                    continue

                self.status = "running"
                self._put_latest((time.time(), frame))
        except Exception:
            self.status = "error"
            LOGGER.exception("Capture worker failed: %s", self.camera.name)
        finally:
            cap.release()
            if self.status == "running":
                self.status = "stopped"

    def stop(self):
        self.stop_event.set()


class InferenceCoordinator(threading.Thread):
    """
    Collects the newest frame from every camera and performs one batched YOLO
    call. This lets multiple cameras be processed together instead of blocking
    one camera behind another.
    """

    def __init__(self, app, model_manager: ModelManager):
        super().__init__(daemon=True, name="InferenceCoordinator")
        self.app = app
        self.model_manager = model_manager
        self.stop_event = threading.Event()

    def run(self):
        while not self.stop_event.is_set():
            if self.model_manager.model is None:
                time.sleep(0.2)
                continue

            workers = self.app.snapshot_workers()
            camera_ids = []
            frames = []

            for camera_id, worker in workers:
                try:
                    _, frame = worker.latest_queue.get_nowait()
                except queue.Empty:
                    continue

                camera_ids.append(camera_id)
                frames.append(frame)

            if not frames:
                time.sleep(0.01)
                continue

            try:
                detections = self.model_manager.infer_batch(frames)

                for camera_id, frame, (fire_dets, smoke_dets) in zip(
                    camera_ids, frames, detections
                ):
                    annotated = annotate_frame(frame.copy(), fire_dets, smoke_dets)
                    self.app.publish_result(
                        camera_id,
                        annotated,
                        fire_dets,
                        smoke_dets,
                    )
            except Exception:
                LOGGER.exception("Inference batch failed")
                time.sleep(0.1)

    def stop(self):
        self.stop_event.set()


class CameraPanel(ttk.Frame):
    def __init__(self, parent, camera: CameraConfig, on_remove, thumb_size=(360, 270)):
        super().__init__(parent, borderwidth=2, relief="groove")
        self.camera = camera
        self.on_remove = on_remove
        self.thumb_size = thumb_size
        self._imgtk = None

        header = ttk.Frame(self)
        header.pack(fill="x", padx=5, pady=3)

        self.name_label = ttk.Label(
            header,
            text=camera.name,
            font=("Segoe UI", 10, "bold"),
        )
        self.name_label.pack(side="left")

        ttk.Button(
            header,
            text="Remove",
            command=lambda: on_remove(camera.id),
        ).pack(side="right")

        self.video_label = ttk.Label(self)
        self.video_label.pack(padx=5, pady=5)

        self.status_label = ttk.Label(self, text="starting...", foreground="gray")
        self.status_label.pack(fill="x", padx=5, pady=(0, 5))

    def update_frame(self, frame_bgr, status):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        image.thumbnail(self.thumb_size)

        canvas = Image.new("RGB", self.thumb_size, "black")
        x = (self.thumb_size[0] - image.width) // 2
        y = (self.thumb_size[1] - image.height) // 2
        canvas.paste(image, (x, y))

        self._imgtk = ImageTk.PhotoImage(canvas)
        self.video_label.configure(image=self._imgtk)
        self.status_label.configure(text=status)


class AddCameraDialog(tk.Toplevel):
    def __init__(self, parent, on_add):
        super().__init__(parent)
        self.title("Add Camera")
        self.resizable(False, False)
        self.on_add = on_add

        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Camera name").grid(row=0, column=0, sticky="w")
        self.name_var = tk.StringVar(value="Camera")
        ttk.Entry(frame, textvariable=self.name_var, width=48).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(2, 10)
        )

        ttk.Label(
            frame,
            text="Source: webcam index (0, 1...), RTSP/HTTP URL, or video file",
        ).grid(row=2, column=0, columnspan=3, sticky="w")

        self.source_var = tk.StringVar(value="0")
        ttk.Entry(frame, textvariable=self.source_var, width=48).grid(
            row=3, column=0, columnspan=3, sticky="ew", pady=(2, 10)
        )

        ttk.Button(frame, text="Browse file...", command=self._browse).grid(
            row=4, column=0, padx=(0, 6)
        )
        ttk.Button(frame, text="Add", command=self._submit).grid(
            row=4, column=1, padx=6
        )
        ttk.Button(frame, text="Cancel", command=self.destroy).grid(
            row=4, column=2, padx=(6, 0)
        )

        self.transient(parent)
        self.grab_set()
        self.name_entry_focus = self.after(50, lambda: self.focus_force())

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.source_var.set(path)

    def _submit(self):
        name = self.name_var.get().strip() or "Camera"
        source = self.source_var.get().strip()

        if not source:
            messagebox.showerror("Missing source", "Please enter a camera source.")
            return

        self.on_add(name, source)
        self.destroy()


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, config: ConfigManager, on_saved):
        super().__init__(parent)
        self.title("Settings")
        self.resizable(False, False)
        self.config_manager = config
        self.on_saved = on_saved

        cfg = config.data
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)

        self.fire_var = tk.DoubleVar(value=cfg["fire_conf_threshold"])
        self.smoke_var = tk.DoubleVar(value=cfg["smoke_conf_threshold"])
        self.yolo_var = tk.DoubleVar(value=cfg["yolo_conf_threshold"])
        self.iou_var = tk.DoubleVar(value=cfg["iou_threshold"])
        self.cooldown_var = tk.DoubleVar(value=cfg["alert_cooldown"])
        self.confirm_var = tk.IntVar(value=cfg["confirmation_frames"])
        self.autodetect_var = tk.BooleanVar(value=cfg["auto_detect_usb_cameras"])
        self.scan_var = tk.IntVar(value=cfg["usb_scan_max_index"])
        self.startup_var = tk.BooleanVar(value=cfg["start_with_system"])

        rows = [
            ("Fire confidence threshold", self.fire_var),
            ("Smoke confidence threshold", self.smoke_var),
            ("YOLO base confidence", self.yolo_var),
            ("IoU threshold", self.iou_var),
            ("Alert cooldown (seconds)", self.cooldown_var),
            ("Consecutive frames for alert", self.confirm_var),
            ("USB scan max index", self.scan_var),
        ]

        for row, (label, var) in enumerate(rows):
            ttk.Label(frame, text=label).grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=4
            )
            ttk.Entry(frame, textvariable=var, width=12).grid(
                row=row, column=1, sticky="e", pady=4
            )

        r = len(rows)
        ttk.Checkbutton(
            frame,
            text="Automatically detect local USB cameras on launch",
            variable=self.autodetect_var,
        ).grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 4))

        startup_state = "normal" if platform.system() == "Windows" else "disabled"
        ttk.Checkbutton(
            frame,
            text="Start automatically when I sign in to Windows",
            variable=self.startup_var,
            state=startup_state,
        ).grid(row=r + 1, column=0, columnspan=2, sticky="w", pady=4)

        buttons = ttk.Frame(frame)
        buttons.grid(row=r + 2, column=0, columnspan=2, pady=(14, 0))
        ttk.Button(buttons, text="Save", command=self._save).pack(
            side="left", padx=5
        )
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(
            side="left", padx=5
        )

        self.transient(parent)
        self.grab_set()

    def _save(self):
        try:
            fire = float(self.fire_var.get())
            smoke = float(self.smoke_var.get())
            yolo = float(self.yolo_var.get())
            iou = float(self.iou_var.get())
            cooldown = float(self.cooldown_var.get())
            confirm = int(self.confirm_var.get())
            scan_max = int(self.scan_var.get())

            for label, value in [
                ("Fire threshold", fire),
                ("Smoke threshold", smoke),
                ("YOLO threshold", yolo),
                ("IoU threshold", iou),
            ]:
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{label} must be between 0 and 1.")

            if cooldown < 0:
                raise ValueError("Alert cooldown cannot be negative.")
            if confirm < 1:
                raise ValueError("Confirmation frames must be at least 1.")
            if not 0 <= scan_max <= 32:
                raise ValueError("USB scan max index must be between 0 and 32.")

        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self)
            return

        cfg = self.config_manager.data
        old_startup = bool(cfg.get("start_with_system"))

        cfg.update(
            {
                "fire_conf_threshold": fire,
                "smoke_conf_threshold": smoke,
                "yolo_conf_threshold": yolo,
                "iou_threshold": iou,
                "alert_cooldown": cooldown,
                "confirmation_frames": confirm,
                "auto_detect_usb_cameras": bool(self.autodetect_var.get()),
                "usb_scan_max_index": scan_max,
                "start_with_system": bool(self.startup_var.get()),
            }
        )

        try:
            if platform.system() == "Windows" and (
                old_startup != cfg["start_with_system"]
            ):
                set_windows_startup(cfg["start_with_system"])
        except Exception as exc:
            LOGGER.exception("Failed to update Windows startup")
            messagebox.showerror(
                "Startup setting failed",
                f"Settings were saved, but Windows startup could not be updated:\n{exc}",
                parent=self,
            )

        self.config_manager.save()
        self.on_saved()
        self.destroy()


class FireSmokeApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.config_manager = ConfigManager(CONFIG_PATH)
        self.model_manager = ModelManager(self.config_manager)

        self.title("Fire & Smoke Monitor")
        self.geometry(self.config_manager.data.get("window_geometry", "1180x820"))
        self.minsize(900, 620)

        self.workers = {}
        self.panels = {}
        self.cameras = {camera.id: camera for camera in self.config_manager.cameras}

        self.result_queue = queue.Queue(maxsize=100)
        self.alert_states = {}
        self.worker_lock = threading.RLock()

        self._build_menu()
        self._build_toolbar()
        self._build_camera_area()
        self._build_alert_log()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.inference_coordinator = InferenceCoordinator(self, self.model_manager)
        self.inference_coordinator.start()

        self.after(100, self._poll_results)
        self.after(500, self._startup_sequence)

    # ---------------- UI ----------------

    def _build_menu(self):
        menu = tk.Menu(self)

        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Select YOLO model...", command=self._select_model)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menu.add_cascade(label="File", menu=file_menu)

        camera_menu = tk.Menu(menu, tearoff=False)
        camera_menu.add_command(label="Add camera...", command=self._open_add_camera)
        camera_menu.add_command(label="Scan USB cameras", command=self._scan_usb_async)
        menu.add_cascade(label="Cameras", menu=camera_menu)

        menu.add_command(label="Settings", command=self._open_settings)
        self.config(menu=menu)

    def _build_toolbar(self):
        bar = ttk.Frame(self, padding=(8, 6))
        bar.pack(fill="x")

        ttk.Button(
            bar,
            text="Model...",
            command=self._select_model,
        ).pack(side="left", padx=3)

        self.model_label = ttk.Label(bar, text="Model: not loaded", foreground="red")
        self.model_label.pack(side="left", padx=8)

        self.threshold_label = ttk.Label(bar)
        self.threshold_label.pack(side="left", padx=8)
        self._refresh_threshold_label()

        ttk.Button(
            bar,
            text="Settings",
            command=self._open_settings,
        ).pack(side="right", padx=3)

        ttk.Button(
            bar,
            text="+ Add Camera",
            command=self._open_add_camera,
        ).pack(side="right", padx=3)

        ttk.Button(
            bar,
            text="Scan Cameras",
            command=self._scan_usb_async,
        ).pack(side="right", padx=3)

    def _build_camera_area(self):
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True, padx=8, pady=4)

        self.canvas = tk.Canvas(outer, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        self.camera_frame = ttk.Frame(self.canvas)

        self.camera_frame.bind(
            "<Configure>",
            lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.camera_frame, anchor="nw"
        )
        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfigure(self.canvas_window, width=e.width),
        )

        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _build_alert_log(self):
        frame = ttk.LabelFrame(self, text="Alert Log")
        frame.pack(fill="x", padx=8, pady=(4, 8))

        self.alert_listbox = tk.Listbox(frame, height=7)
        self.alert_listbox.pack(side="left", fill="both", expand=True, padx=4, pady=4)

        scrollbar = ttk.Scrollbar(frame, command=self.alert_listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.alert_listbox.configure(yscrollcommand=scrollbar.set)

    # ---------------- startup ----------------

    def _startup_sequence(self):
        self._autoload_model()

        for camera in list(self.cameras.values()):
            if camera.enabled:
                self._start_camera(camera, save=False)

        if self.config_manager.data.get("auto_detect_usb_cameras", True):
            self._scan_usb_async()

    def _autoload_model(self):
        path = self.model_manager.discover_model()
        if not path:
            self.model_label.configure(
                text="Model: not found - select a .pt model",
                foreground="red",
            )
            return

        try:
            self.model_manager.load(path)
            self.model_label.configure(
                text=f"Model: {Path(path).name}",
                foreground="green",
            )
            self._log_ui("SYSTEM", f"Loaded model: {Path(path).name}")
        except Exception as exc:
            LOGGER.exception("Automatic model load failed")
            self.model_label.configure(text="Model: load failed", foreground="red")
            messagebox.showerror("Model load failed", str(exc))

    def _select_model(self):
        path = filedialog.askopenfilename(
            title="Select YOLO model",
            filetypes=[("YOLO/PyTorch model", "*.pt"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            # Copy the selected model into application data so deployment does
            # not depend on the user's original Downloads/Desktop path.
            destination = DATA_DIR / "models" / "selected_model.pt"
            source_path = Path(path).resolve()

            if source_path != destination.resolve():
                shutil.copy2(source_path, destination)

            self.model_manager.load(str(destination))
            self.model_label.configure(
                text=f"Model: {destination.name}",
                foreground="green",
            )
            self._log_ui("SYSTEM", f"Model installed: {destination}")
        except Exception as exc:
            LOGGER.exception("Manual model load failed")
            messagebox.showerror("Model load failed", str(exc))

    # ---------------- camera management ----------------

    def _open_add_camera(self):
        AddCameraDialog(self, self._add_manual_camera)

    def _add_manual_camera(self, name, source):
        # Avoid duplicate source.
        for camera in self.cameras.values():
            if camera.source == str(source):
                messagebox.showinfo(
                    "Camera already exists",
                    f"Source {source!r} is already saved as {camera.name}.",
                )
                return

        camera = CameraConfig.create(name=name, source=str(source))
        self.cameras[camera.id] = camera
        self._start_camera(camera)
        self._save_cameras()

    def _start_camera(self, camera: CameraConfig, save=True):
        with self.worker_lock:
            if camera.id in self.workers:
                return

            worker = CameraCaptureWorker(camera)
            self.workers[camera.id] = worker

            panel = CameraPanel(
                self.camera_frame,
                camera,
                self._remove_camera,
            )
            self.panels[camera.id] = panel

            worker.start()
            self._relayout_panels()

        if save:
            self._save_cameras()

    def _remove_camera(self, camera_id):
        with self.worker_lock:
            worker = self.workers.pop(camera_id, None)
            if worker:
                worker.stop()

            panel = self.panels.pop(camera_id, None)
            if panel:
                panel.destroy()

            self.cameras.pop(camera_id, None)
            self.alert_states.pop(camera_id, None)

        self._save_cameras()
        self._relayout_panels()

    def _save_cameras(self):
        self.config_manager.set_cameras(list(self.cameras.values()))

    def _relayout_panels(self):
        width = max(self.winfo_width(), 900)
        columns = 3 if width >= 1200 else 2 if width >= 800 else 1

        for panel in self.panels.values():
            panel.grid_forget()

        for index, panel in enumerate(self.panels.values()):
            row, column = divmod(index, columns)
            panel.grid(row=row, column=column, padx=6, pady=6, sticky="n")

        for column in range(columns):
            self.camera_frame.grid_columnconfigure(column, weight=1)

    def _scan_usb_async(self):
        threading.Thread(
            target=self._scan_usb_worker,
            daemon=True,
            name="CameraScanner",
        ).start()

    def _scan_usb_worker(self):
        scan_max = int(self.config_manager.data.get("usb_scan_max_index", 8))
        existing_sources = {camera.source for camera in self.cameras.values()}

        found = []
        for index in range(scan_max + 1):
            if str(index) in existing_sources:
                continue

            if probe_camera(index):
                found.append(index)

        if found:
            self.after(0, lambda: self._add_scanned_cameras(found))
        else:
            self.after(0, lambda: self._log_ui("SYSTEM", "USB camera scan complete."))

    def _add_scanned_cameras(self, indices):
        changed = False

        for index in indices:
            source = str(index)
            if any(camera.source == source for camera in self.cameras.values()):
                continue

            camera = CameraConfig.create(
                name=f"Camera {index}",
                source=source,
                auto_discovered=True,
            )
            self.cameras[camera.id] = camera
            self._start_camera(camera, save=False)
            changed = True

        if changed:
            self._save_cameras()
            self._log_ui(
                "SYSTEM",
                "Detected cameras: " + ", ".join(str(i) for i in indices),
            )

    # ---------------- inference / alerts ----------------

    def snapshot_workers(self):
        with self.worker_lock:
            return list(self.workers.items())

    def publish_result(self, camera_id, annotated, fire_dets, smoke_dets):
        item = (camera_id, annotated, fire_dets, smoke_dets)

        try:
            self.result_queue.put_nowait(item)
        except queue.Full:
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.result_queue.put_nowait(item)
            except queue.Full:
                pass

    def _poll_results(self):
        handled = 0
        while handled < 30:
            try:
                camera_id, frame, fire_dets, smoke_dets = self.result_queue.get_nowait()
            except queue.Empty:
                break

            handled += 1
            worker = self.workers.get(camera_id)
            panel = self.panels.get(camera_id)

            if worker and panel:
                panel.update_frame(frame, worker.status)
                self._process_alert_state(camera_id, fire_dets, smoke_dets)

        # Update statuses even while no frame is arriving.
        for camera_id, panel in list(self.panels.items()):
            worker = self.workers.get(camera_id)
            if worker and worker.status != "running":
                panel.status_label.configure(text=worker.status)

        self.after(40, self._poll_results)

    def _process_alert_state(self, camera_id, fire_dets, smoke_dets):
        now = time.time()
        confirmation_frames = int(self.config_manager.data["confirmation_frames"])
        cooldown = float(self.config_manager.data["alert_cooldown"])

        state = self.alert_states.setdefault(
            camera_id,
            {
                "fire_frames": 0,
                "smoke_frames": 0,
                "last_fire": 0.0,
                "last_smoke": 0.0,
            },
        )

        state["fire_frames"] = state["fire_frames"] + 1 if fire_dets else 0
        state["smoke_frames"] = state["smoke_frames"] + 1 if smoke_dets else 0

        camera = self.cameras.get(camera_id)
        camera_name = camera.name if camera else camera_id

        if (
            fire_dets
            and state["fire_frames"] >= confirmation_frames
            and now - state["last_fire"] >= cooldown
        ):
            state["last_fire"] = now
            confidence = max(det[4] for det in fire_dets)
            self._log_ui(
                "FIRE",
                f"{camera_name}: FIRE DETECTED "
                f"({len(fire_dets)} region(s), confidence {confidence:.0%})",
            )

        if (
            smoke_dets
            and state["smoke_frames"] >= confirmation_frames
            and now - state["last_smoke"] >= cooldown
        ):
            state["last_smoke"] = now
            confidence = max(det[4] for det in smoke_dets)
            self._log_ui(
                "SMOKE",
                f"{camera_name}: SMOKE DETECTED "
                f"({len(smoke_dets)} region(s), confidence {confidence:.0%})",
            )

    def _log_ui(self, kind, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] [{kind}] {message}"

        self.alert_listbox.insert(tk.END, line)
        self.alert_listbox.see(tk.END)
        LOGGER.info("%s | %s", kind, message)

        if kind in ("FIRE", "SMOKE"):
            try:
                self.bell()
            except tk.TclError:
                pass

    # ---------------- settings ----------------

    def _open_settings(self):
        SettingsDialog(
            self,
            self.config_manager,
            self._settings_saved,
        )

    def _settings_saved(self):
        self._refresh_threshold_label()
        self._log_ui("SYSTEM", "Settings updated.")

    def _refresh_threshold_label(self):
        cfg = self.config_manager.data
        self.threshold_label.configure(
            text=(
                f"Fire {cfg['fire_conf_threshold']:.0%} | "
                f"Smoke {cfg['smoke_conf_threshold']:.0%}"
            )
        )

    # ---------------- shutdown ----------------

    def _on_close(self):
        try:
            self.config_manager.data["window_geometry"] = self.geometry()
            self.config_manager.save()

            self.inference_coordinator.stop()

            with self.worker_lock:
                workers = list(self.workers.values())

            for worker in workers:
                worker.stop()

            # Give capture threads a brief chance to release camera handles.
            for worker in workers:
                worker.join(timeout=0.5)

            self.inference_coordinator.join(timeout=1.0)
        except Exception:
            LOGGER.exception("Error during shutdown")
        finally:
            self.destroy()


if __name__ == "__main__":
    app = FireSmokeApp()
    app.mainloop()
