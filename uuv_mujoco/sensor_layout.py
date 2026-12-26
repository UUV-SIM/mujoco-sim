"""Static device poses relative to the hull (+X forward, +Y left, +Z up).

The active wxyz rotation maps device vectors to hull vectors. IMU axes
coincide with hull axes at identity. The A50 looks along device +Z (factory
FRD), ECHO along +X, Ping360 scans the local XY plane. MuJoCo cameras
look along local -Z with +Y up. Pressure is scalar at the sensor origin.
"""
from dataclasses import dataclass
import math
import re
from xml.etree import ElementTree as ET


_PRIMARY = dict(imu="imu_site", bar30="bar30_site", dvl="dvl_site",
                echo="echo_site", ping360="ping360_site", camera="subsea_cam")


def _vector(value, size, field):
    if (not isinstance(value, (tuple, list)) or len(value) != size
            or any(type(v) not in (int, float) for v in value)):
        raise ValueError(f"{field} requires {size} numbers")
    try:
        result = tuple(map(float, value))
    except OverflowError as exc:
        raise ValueError(f"Invalid {field}") from exc
    if not all(map(math.isfinite, result)):
        raise ValueError(f"Nonfinite {field}")
    return result


@dataclass(frozen=True, slots=True)
class SensorMount:
    id: str
    kind: str
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    role: str = "auxiliary"
    camera_mode: str = "light"
    camera_water: str = "coastal"

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch("[A-Za-z0-9_-]+", self.id):
            raise ValueError("Sensor id must match [A-Za-z0-9_-]+")
        if not isinstance(self.kind, str) or self.kind not in _PRIMARY:
            raise ValueError(f"Unknown sensor kind {self.kind!r}")
        if self.role not in ("primary", "auxiliary"):
            raise ValueError("Expected primary or auxiliary role")
        if self.camera_mode not in ("light", "optical", "optical-hd"):
            raise ValueError("Expected light, optical or optical-hd camera mode")
        if self.camera_water not in ("coastal", "clear", "dark"):
            raise ValueError("Expected coastal, clear or dark camera water")
        if self.camera_mode != "light" and self.kind != "camera":
            raise ValueError("Optical capture requires a camera mount")
        if self.camera_mode == "light" and self.camera_water != "coastal":
            raise ValueError("Water selection requires optical capture")
        position = _vector(self.position_m, 3, "position_m")
        q = _vector(self.quaternion_wxyz, 4, "quaternion_wxyz")
        length = math.hypot(*q)
        if abs(length - 1.) > 1.e-6:
            raise ValueError("Expected normalized quaternion_wxyz")
        object.__setattr__(self, "position_m", position)
        # Wire round trips participate in scene identity. Repeated division
        # within machine precision can otherwise alternate between two poses.
        if abs(length - 1.) > 1.e-15:
            q = tuple(v / length for v in q)
        object.__setattr__(self, "quaternion_wxyz", q)

    @property
    def name(self) -> str:
        """Compiled hull site or camera name."""
        return _PRIMARY[self.kind] if self.role == "primary" else "sensor_" + self.id


def parse_sensor_layout(value) -> tuple[SensorMount, ...]:
    """Validate a complete override list, including already constructed mounts."""
    if not isinstance(value, (tuple, list)):
        raise ValueError("Expected a list of sensor mounts")
    mounts, ids, primaries = [], set(), set()
    for item in value:
        try:
            mount = item if isinstance(item, SensorMount) else SensorMount(**item)
        except TypeError as exc:
            raise ValueError("Invalid sensor mount fields") from exc
        if mount.id in ids:
            raise ValueError(f"Duplicate sensor id {mount.id}")
        ids.add(mount.id)
        if mount.role == "primary":
            if mount.kind in primaries:
                raise ValueError(f"Duplicate primary {mount.kind}")
            primaries.add(mount.kind)
        mounts.append(mount)
    return tuple(mounts)


def sensor_layout_wire(mounts) -> list[dict]:
    rows = []
    for m in parse_sensor_layout(mounts):
        row = dict(id=m.id, kind=m.kind, position_m=list(m.position_m),
                   quaternion_wxyz=list(m.quaternion_wxyz), role=m.role)
        if m.camera_mode != "light":
            row.update(camera_mode=m.camera_mode, camera_water=m.camera_water)
        rows.append(row)
    return rows


def apply_sensor_layout(base: ET.Element, mounts) -> None:
    """Resolve every target before changing any factory element."""
    resolved = []
    for mount in parse_sensor_layout(mounts):
        tag = "camera" if mount.kind == "camera" else "site"
        node = base.find(f"{tag}[@name='{mount.name}']")
        if mount.role == "primary":
            if node is None:
                raise ValueError(f"Missing or disabled primary {mount.kind}")
        elif node is not None:
            raise ValueError(f"Duplicate mount name {mount.name}")
        resolved.append((mount, tag, node))
    for mount, tag, node in resolved:
        if node is None:
            node = ET.SubElement(base, tag, name=mount.name)
            if tag == "camera":
                node.set("fovy", "50.53")
            else:
                node.set("rgba", "0 0 0 0")
        for key in ("axisangle", "xyaxes", "zaxis", "euler", "fromto"):
            node.attrib.pop(key, None)
        node.set("pos", " ".join(map(str, mount.position_m)))
        node.set("quat", " ".join(map(str, mount.quaternion_wxyz)))
