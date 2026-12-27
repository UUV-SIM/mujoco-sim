"""Build the Newton CPU reference for generated rigid-body probes."""
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj

from uuv_mujoco.physics.newton_mujoco_step import NewtonMuJoCoStep


def proxy_scene(xml):
    """Give both importers identical MJCF without modifying an archived scene."""
    with TemporaryDirectory(prefix="newton-proxy-") as folder:
        scene = Path(folder) / "proxy.xml"
        scene.write_text(xml, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(scene))
        driver = NewtonMuJoCoStep(mj, model, scene, proxy=True)
    return model, driver


def free_body(dt, mass, inertia):
    diagonal = " ".join(map(str, inertia))
    return proxy_scene(f"""<mujoco><option gravity="0 0 0" timestep="{dt}"
        integrator="implicit"/><worldbody><body name="base_link"><freejoint/>
        <inertial pos="0 0 0" mass="{mass}" diaginertia="{diagonal}"/>
        </body></worldbody></mujoco>""")
