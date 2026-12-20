"""Device-side ideal sensor stimuli for one free-joint MJWarp world.

Sensor noise, sampling and transport remain on the existing host path.
"""
import numpy as np
import mujoco as mj
import warp as wp


@wp.kernel
def _mounts(q: wp.array2d(dtype=float), v: wp.array2d(dtype=float), a: wp.array2d(dtype=float),
            qi: int, vi: int, offset: int, has_dvl: int, imu: wp.vec3, dvl: wp.vec3, bar: wp.vec3, gravity: wp.vec3,
            output: wp.array(dtype=float)):
    world = wp.tid()
    pos = wp.vec3(q[world, qi], q[world, qi+1], q[world, qi+2])
    quat = wp.normalize(wp.quat(q[world,qi+4],q[world,qi+5],q[world,qi+6],q[world,qi+3]))
    vel = wp.vec3(v[world,vi],v[world,vi+1],v[world,vi+2])
    omega = wp.vec3(v[world,vi+3],v[world,vi+4],v[world,vi+5])
    accel = wp.vec3(a[world,vi],a[world,vi+1],a[world,vi+2])
    alpha = wp.vec3(a[world,vi+3],a[world,vi+4],a[world,vi+5])
    inverse = wp.quat_inverse(quat)
    specific = wp.quat_rotate(inverse,accel-gravity) + wp.cross(alpha,imu) + wp.cross(omega,wp.cross(omega,imu))
    velocity = wp.quat_rotate(inverse,vel) + wp.cross(omega,dvl)
    if has_dvl == 0:
        velocity = wp.vec3()
    position = pos + wp.quat_rotate(quat,bar)
    bar_velocity = vel + wp.quat_rotate(quat,wp.cross(omega,bar))
    for i in range(3):
        output[offset+world*12+i] = specific[i]
        output[offset+world*12+3+i] = velocity[i]
        output[offset+world*12+6+i] = position[i]
        output[offset+world*12+9+i] = bar_velocity[i]


class WarpMounts:
    """Compute IMU, DVL and Bar30 ideal inputs in a device output buffer."""

    def __init__(self, model, device):
        hull = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, 'base_link')
        sites = [mj.mj_name2id(model,mj.mjtObj.mjOBJ_SITE,name)
                 for name in ('imu_site','dvl_site','bar30_site')]
        if hull < 0 or model.body_jntnum[hull] != 1 or any(i < 0 or model.site_bodyid[i] != hull for i in (sites[0], sites[2])) or (sites[1] >= 0 and model.site_bodyid[sites[1]] != hull):
            raise ValueError('Sensor mounts require a single free base_link and three rigid sites')
        joint = model.body_jntadr[hull]
        if model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError('Sensor mounts require a free joint')
        self.has_dvl = sites[1] >= 0
        offsets = np.array([model.site_pos[i] if i >= 0 else np.zeros(3) for i in sites])
        if not np.isfinite(offsets).all() or not np.isfinite(model.opt.gravity).all():
            raise ValueError('Sensor mount offsets and gravity must be finite')
        self.device = wp.get_device(device)
        self.qi, self.vi = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
        self.imu, self.dvl, self.bar = [wp.vec3(*v) for v in offsets]
        self.gravity = wp.vec3(*model.opt.gravity)

    def launch(self, data, output, offset=47):
        """Write 12 ideal stimuli at output indices 47 through 58 on the device."""
        if output.ndim != 1 or output.dtype != wp.float32 or not isinstance(offset, int) or offset < 0 or output.shape[0] < offset + 12 * data.qpos.shape[0] or output.device != self.device:
            raise ValueError('Expected a device buffer of at least 59 floats')
        if data.qpos.device != self.device or data.qvel.device != self.device or data.qacc.device != self.device:
            raise ValueError('Sensor state and output must reside on the same device')
        if (data.qpos.ndim != 2 or data.qvel.ndim != 2 or data.qacc.ndim != 2
                or data.qpos.shape[0] < 1 or data.qvel.shape[0] != data.qpos.shape[0] or data.qacc.shape[0] != data.qpos.shape[0]
                or data.qpos.shape[1] < self.qi + 7 or data.qvel.shape[1] < self.vi + 6
                or data.qacc.shape[1] < self.vi + 6):
            raise ValueError('Expected one world with a complete free-joint state')
        wp.launch(_mounts,dim=data.qpos.shape[0],device=self.device,inputs=[data.qpos,data.qvel,data.qacc,self.qi,self.vi,offset,int(self.has_dvl),
                  self.imu,self.dvl,self.bar,self.gravity,output])
