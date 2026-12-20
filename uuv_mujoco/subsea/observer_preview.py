"""Optional simulated camera images in the viewer's own Viser panel."""
from dataclasses import dataclass
import logging
import threading
import time

import mujoco
import numpy as np

from .pool_faces import pool_from_model
from .viewer_optics import OpticalView


@dataclass
class _Controls:
    camera: object
    kind: object
    status: object
    image: object
    outbox: object
    revision: int = 0

    @property
    def connected(self):
        return self.outbox is None or self.outbox.done is not True

    def clear(self):
        self.revision += 1
        if not self.connected:
            return
        self.image.visible = False
        self.kind.visible = self.status.visible = self.camera.value != "Off"
        self.status.content = "Waiting for a current display frame."

    def remove(self):
        for handle in (self.camera, self.kind, self.status, self.image):
            handle.remove()


class ObserverPreview:
    """One bounded render worker per display. Off until explicitly requested."""

    def __init__(self, model):
        self.model = model
        self.water = "clear" if pool_from_model(model) else "coastal"
        names = ("stereo_left", "stereo_right", "subsea_cam", "tool_cam", "jaw_cam")
        self.names = tuple(name for name in names
                           if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name) >= 0)
        self.lock = threading.RLock()
        self.clients = {}
        self.event = threading.Event()
        self.frame = self.thread = None
        self.closed = self.failed = False
        self.activity = 0.

    def connect(self, client):
        key = id(client)
        with self.lock:
            if self.closed or not self.names or key in self.clients:
                return
            gui = client.gui
            # Viser 1.1 closes the message buffer before scheduling the
            # disconnect callback. In that gap no GUI property can be sent.
            connection = getattr(client, "_websock_connection", None)
            outbox = connection.get_message_buffer() if connection is not None else None
            controls = _Controls(
                gui.add_dropdown("Camera", ("Off", *self.names), initial_value="Off",
                                 hint="On-demand simulated camera from the current display pose."),
                gui.add_dropdown("Image", ("Underwater", "RGB", "Depth"), initial_value="Underwater",
                                 hint="Raster display. Depth is white at 0 m and black at 12 m."),
                gui.add_markdown("Waiting for a current display frame."),
                gui.add_image(np.zeros((180, 320, 3), dtype=np.uint8), format="jpeg", visible=False), outbox)
            self.clients[key] = controls

            def changed(_):
                with self.lock:
                    if self.closed or not controls.connected or self.clients.get(key) is not controls:
                        return
                    controls.clear()
                    self.frame = None
                    self.activity = time.monotonic()
                    if self.failed:
                        controls.status.content = "Camera preview unavailable."
                    elif controls.camera.value != "Off":
                        self._start()
                    self.event.set()
            controls.clear()
            controls.camera.on_update(changed)
            controls.kind.on_update(changed)

    def _start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True, name="observer-preview")
            self.thread.start()

    def offer(self, qpos, time_s):
        # The observer must never stall the render-frame producer on JPEG or GL.
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.closed or self.failed or not any(c.connected and c.camera.value != "Off" for c in self.clients.values()):
                return
            if not np.isfinite(time_s) or not np.isfinite(qpos).all():
                return
            if self.frame and time_s < self.frame[1]:
                for c in self.clients.values():
                    c.clear()
            self.activity = time.monotonic()
            self.frame = (np.array(qpos, copy=True), float(time_s), self.activity)
            self._start()
            self.event.set()
        finally:
            self.lock.release()

    def _run(self):
        try:
            data = mujoco.MjData(self.model)
            with OpticalView(self.model, width=320, height=180) as view:
                previous = None
                while True:
                    self.event.wait(.15)
                    self.event.clear()
                    with self.lock:
                        age = time.monotonic() - self.activity
                        if self.closed or age > 2.:
                            break
                        if age > .5:
                            for c in self.clients.values():
                                if c.image.visible:
                                    c.clear()
                            self.frame = None
                        if self.frame is None or previous is self.frame:
                            continue
                        previous = self.frame
                        requests = [(key, c.revision, c.camera.value, c.kind.value)
                                    for key, c in self.clients.items() if c.connected and c.camera.value != "Off"]
                    if requests:
                        self._render(view, data, previous, requests)
                        time.sleep(.15)
        except Exception:
            logging.getLogger(__name__).exception("Viser preview unavailable")
            with self.lock:
                self.failed = True
                for c in self.clients.values():
                    if not c.connected:
                        continue
                    c.image.visible = False
                    c.status.content = "Camera preview unavailable."
        finally:
            with self.lock:
                self.thread = None

    def _render(self, view, data, frame, requests):
        qpos, stamp, received = frame
        data.qpos[:] = qpos
        data.time = stamp
        mujoco.mj_fwdPosition(self.model, data)
        captures = {}
        for key, revision, name, kind in requests:
            if name not in captures:
                wet = any(n == name and k == "Underwater" for _, _, n, k in requests)
                captures[name] = view.capture(data, name, water=self.water, wet=wet)
            capture = captures[name]
            if kind == "Depth":
                gray = np.uint8(np.rint(255 * (1 - np.clip(capture["depth_m"] / 12, 0, 1))))
                pixels = np.repeat(gray[..., None], 3, axis=2)
            else:
                pixels = capture["wet" if kind == "Underwater" else "rgb"]
            with self.lock:
                c = self.clients.get(key)
                if (self.closed or not c or not c.connected or c.revision != revision or time.monotonic() - received > .5
                        or c.camera.value != name or c.kind.value != kind):
                    continue
                label = "depth 0–12 m" if kind == "Depth" else kind.lower()
                c.status.content = f"{name} · simulated {label} · {stamp:.2f} s · raster"
                c.image.image = pixels
                c.image.visible = True

    def disconnect(self, client):
        with self.lock:
            controls = self.clients.pop(id(client), None)
            if controls:
                controls.remove()
            self.event.set()

    def close(self):
        with self.lock:
            self.closed = True
            for controls in self.clients.values():
                controls.remove()
            self.clients.clear()
            self.event.set()
        thread = self.thread
        if thread is not None:
            thread.join(timeout=2)
