'''Offline skeleton forward kinematics for the animation preview. Pure numpy, no network.

robot: G1 URDF (data/robot) driven by the 36-dim frame. Root quaternion is xyzw.
smpl : 22 body joints from SMPL-X rest joints (data/source/smpl_rest_joints22.npy), Y-up.
'''
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

from . import rotations as R
from .spec import ROBOT_JOINT_NAMES_URDF, SMPL_PARENTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF = os.path.join(ROOT, 'data', 'robot', 'g1_29dof_rev_1_0.urdf')
SMPL_REST = os.path.join(ROOT, 'data', 'source', 'smpl_rest_joints22.npy')


def _rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


def _floats(s, default):
    return np.array([float(v) for v in s.split()]) if s else np.array(default, dtype=float)


def load_urdf(path=URDF):
    '''-> list of (joint_name, type, parent, child, origin 4x4, axis) in topological order, root link.'''
    root = ET.parse(path).getroot()
    joints = []
    for j in root.iter('joint'):
        o = j.find('origin')
        xyz = _floats(o.get('xyz') if o is not None else None, [0, 0, 0])
        rpy = _floats(o.get('rpy') if o is not None else None, [0, 0, 0])
        T = np.eye(4)
        T[:3, :3] = _rpy_matrix(rpy)
        T[:3, 3] = xyz
        ax = j.find('axis')
        axis = _floats(ax.get('xyz') if ax is not None else None, [1, 0, 0])
        joints.append((j.get('name'), j.get('type'), j.find('parent').get('link'), j.find('child').get('link'), T, axis))
    children = {c for _, _, _, c, _, _ in joints}
    parents = {p for _, _, p, _, _, _ in joints}
    base = sorted(parents - children)[0]
    ordered, seen = [], {base}
    pending = list(joints)
    while pending:
        nxt = [j for j in pending if j[2] in seen]
        if not nxt:
            raise ValueError('URDF is not a tree')
        for j in nxt:
            ordered.append(j)
            seen.add(j[3])
            pending.remove(j)
    return ordered, base


def robot_fk(frames, urdf=URDF):
    '''frames (T,36) -> (positions dict link->(T,3), edges list[(parent_link, child_link)]).'''
    f = np.asarray(frames, dtype=np.float64)
    n = len(f)
    joints, base = load_urdf(urdf)
    angle = {nm: f[:, 7 + i] for i, nm in enumerate(ROBOT_JOINT_NAMES_URDF)}
    T0 = np.tile(np.eye(4), (n, 1, 1))
    T0[:, :3, :3] = R.quat_to_matrix(R.normalize(f[:, 3:7]))
    T0[:, :3, 3] = f[:, 0:3]
    T = {base: T0}
    edges = []
    for name, typ, par, chi, origin, axis in joints:
        Tj = T[par] @ origin
        if typ in ('revolute', 'continuous') and name in angle:
            Rm = R.axis_angle_to_matrix(axis[None, :] * angle[name][:, None])
            M = np.tile(np.eye(4), (n, 1, 1))
            M[:, :3, :3] = Rm
            Tj = Tj @ M
        T[chi] = Tj
        edges.append((par, chi))
    return {k: v[:, :3, 3] for k, v in T.items()}, edges


def smpl_fk(frames, rest=None):
    '''frames (T,72) -> positions (T,22,3) Y-up, pelvis at the rest height. parents = SMPL_PARENTS[:22].'''
    f = np.asarray(frames, dtype=np.float64)
    J = np.load(SMPL_REST) if rest is None else np.asarray(rest)
    n = len(f)
    par = SMPL_PARENTS[:22]
    Rl = R.axis_angle_to_matrix(f.reshape(n, 24, 3)[:, :22])
    G = np.zeros_like(Rl)
    P = np.zeros((n, 22, 3))
    G[:, 0] = Rl[:, 0]
    P[:, 0] = J[0]
    for i in range(1, 22):
        p = par[i]
        G[:, i] = G[:, p] @ Rl[:, i]
        P[:, i] = P[:, p] + (G[:, p] @ (J[i] - J[p])[:, None])[..., 0]
    return P, [(par[i], i) for i in range(1, 22)]
