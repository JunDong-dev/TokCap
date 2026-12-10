"""Render 3-panel synchronized H.264 MP4 + 4-keyframe montage PNG for TokCap multi-person inference."""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch3d.structures import Meshes, join_meshes_as_scene
from pytorch3d.renderer import (
    PerspectiveCameras,
    RasterizationSettings,
    MeshRenderer,
    MeshRasterizer,
    SoftPhongShader,
    PointLights,
    TexturesVertex,
    BlendParams,
    look_at_view_transform,
)

PERSON_COLORS = [
    (0.20, 0.50, 0.92),
    (0.92, 0.40, 0.28),
    (0.14, 0.72, 0.55),
    (0.62, 0.36, 0.88),
    (0.92, 0.68, 0.16),
]


def load_frames_bgr(input_path, max_frames):
    p = Path(input_path)
    frames = []
    if p.is_dir():
        imgs = sorted(p.glob("*.jpg")) or sorted(p.glob("*.png"))
        for im_p in imgs[:max_frames]:
            frames.append(cv2.imread(str(im_p)))
    else:
        cap = cv2.VideoCapture(str(p))
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
    return frames


def compute_gravity_align_rotation(j24_world, valid):
    ups = []
    N, _ = valid.shape
    for n in range(N):
        v = valid[n].numpy()
        if v.any():
            u = (j24_world[n, v, 15] - j24_world[n, v, 0]).float().numpy()
            un = np.linalg.norm(u, axis=-1, keepdims=True)
            u = u[un[:, 0] > 0.2] / np.maximum(un[un[:, 0] > 0.2], 1e-6)
            if len(u) > 0:
                ups.append(u)
    if not ups:
        return np.eye(3, dtype=np.float32)
    up_med = np.median(np.concatenate(ups, axis=0), axis=0)
    up_med = up_med / (np.linalg.norm(up_med) + 1e-8)
    target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v_cross = np.cross(up_med, target)
    s = np.linalg.norm(v_cross)
    c = float(np.dot(up_med, target))
    if s < 1e-6:
        return np.eye(3, dtype=np.float32) if c > 0 else np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    vx = np.array([
        [0, -v_cross[2], v_cross[1]],
        [v_cross[2], 0, -v_cross[0]],
        [-v_cross[1], v_cross[0], 0],
    ], dtype=np.float64)
    return (np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))).astype(np.float32)


def build_checkerboard_floor(cx, cz, y_floor, half_span=4.5, tile=1.0, device="cuda"):
    nx = int(math.ceil(2.0 * half_span / tile))
    x0 = math.floor((cx - half_span) / tile) * tile
    z0 = math.floor((cz - half_span) / tile) * tile
    verts, faces, colors = [], [], []
    vid = 0
    for ix in range(nx):
        for iz in range(nx):
            xa, xb = x0 + ix * tile, x0 + (ix + 1) * tile
            za, zb = z0 + iz * tile, z0 + (iz + 1) * tile
            verts.extend([[xa, y_floor, za], [xb, y_floor, za], [xb, y_floor, zb], [xa, y_floor, zb]])
            faces.extend([[vid, vid + 2, vid + 1], [vid, vid + 3, vid + 2]])
            col = [0.92, 0.93, 0.95] if ((ix + iz) % 2 == 0) else [0.83, 0.85, 0.89]
            colors.extend([col, col, col, col])
            vid += 4
    return Meshes(
        verts=[torch.tensor(verts, dtype=torch.float32, device=device)],
        faces=[torch.tensor(faces, dtype=torch.int64, device=device)],
        textures=TexturesVertex(verts_features=[torch.tensor(colors, dtype=torch.float32, device=device)]),
    )


def build_cylinder_ribbon(pts_3d, radius=0.018, color=(0.2, 0.5, 0.9), device="cuda"):
    if len(pts_3d) < 2:
        return None
    pts = np.asarray(pts_3d, dtype=np.float32)
    verts, faces, cols = [], [], []
    vid = 0
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        d = p1 - p0
        if np.linalg.norm(d) < 1e-4:
            continue
        side = np.cross(d, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        sn = np.linalg.norm(side)
        side = (side / sn * radius) if sn > 1e-5 else np.array([radius, 0.0, 0.0], dtype=np.float32)
        verts.extend([p0 - side, p0 + side, p1 + side, p1 - side])
        faces.extend([[vid, vid + 1, vid + 2], [vid, vid + 2, vid + 3], [vid, vid + 2, vid + 1], [vid, vid + 3, vid + 2]])
        cols.extend([color] * 4)
        vid += 4
    if vid == 0:
        return None
    return Meshes(
        verts=[torch.tensor(np.array(verts), dtype=torch.float32, device=device)],
        faces=[torch.tensor(np.array(faces), dtype=torch.int64, device=device)],
        textures=TexturesVertex(verts_features=[torch.tensor(np.array(cols), dtype=torch.float32, device=device)]),
    )


def build_camera_frustum_mesh(R_c2w_up, C_up, size=0.22, color=(0.05, 0.62, 0.55), device="cuda"):
    c_loc = np.array([
        [0.0, 0.0, 0.0],
        [-0.7 * size, -0.5 * size, size],
        [0.7 * size, -0.5 * size, size],
        [0.7 * size, 0.5 * size, size],
        [-0.7 * size, 0.5 * size, size],
    ], dtype=np.float32)
    pts = (R_c2w_up @ c_loc.T).T + C_up[None]
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    verts, faces, cols = [], [], []
    vid = 0
    rad = 0.014
    for a, b in edges:
        p0, p1 = pts[a], pts[b]
        d = p1 - p0
        n1 = np.cross(d, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        if np.linalg.norm(n1) < 1e-4:
            n1 = np.cross(d, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        n1 = n1 / (np.linalg.norm(n1) + 1e-8) * rad
        n2 = np.cross(d, n1)
        n2 = n2 / (np.linalg.norm(n2) + 1e-8) * rad
        for off in (n1, n2):
            verts.extend([p0 - off, p0 + off, p1 + off, p1 - off])
            faces.extend([[vid, vid + 1, vid + 2], [vid, vid + 2, vid + 3], [vid, vid + 2, vid + 1], [vid, vid + 3, vid + 2]])
            cols.extend([color] * 4)
            vid += 4
    return Meshes(
        verts=[torch.tensor(np.array(verts), dtype=torch.float32, device=device)],
        faces=[torch.tensor(np.array(faces), dtype=torch.int64, device=device)],
        textures=TexturesVertex(verts_features=[torch.tensor(np.array(cols), dtype=torch.float32, device=device)]),
    )


def render_camera_overlay(rgb_bgr, verts_cam_list, color_list, faces_t, f_blind, device):
    H, W = rgb_bgr.shape[:2]
    if not verts_cam_list:
        return rgb_bgr.copy()
    sc = min(1.0, 720.0 / max(H, W))
    rh, rw = max(64, int(round(H * sc))), max(64, int(round(W * sc)))
    meshes = []
    for v_np, col in zip(verts_cam_list, color_list):
        v_p3d = v_np.copy()
        v_p3d[:, 0] = -v_p3d[:, 0]
        v_p3d[:, 1] = -v_p3d[:, 1]
        vt = torch.from_numpy(v_p3d).float().to(device)
        ct = torch.tensor(col, dtype=torch.float32, device=device).view(1, 3).expand(len(vt), 3)
        meshes.append(Meshes(verts=[vt], faces=[faces_t], textures=TexturesVertex(verts_features=[ct])))
    scene = join_meshes_as_scene(meshes)
    cams = PerspectiveCameras(
        focal_length=((f_blind * sc, f_blind * sc),),
        principal_point=((rw / 2.0, rh / 2.0),),
        in_ndc=False,
        image_size=((rh, rw),),
        device=device,
    )
    raster_settings = RasterizationSettings(image_size=(rh, rw), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=180000)
    lights = PointLights(device=device, location=[[0.0, 2.0, -3.0]], ambient_color=((0.55, 0.55, 0.55),), diffuse_color=((0.55, 0.55, 0.55),), specular_color=((0.15, 0.15, 0.15),))
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cams, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cams, lights=lights, blend_params=BlendParams(background_color=(0.0, 0.0, 0.0))),
    )
    img = renderer(scene)[0].detach().cpu().numpy()
    rgb_r = (np.clip(img[..., :3], 0, 1) * 255).astype(np.uint8)
    alpha = (img[..., 3:4] > 0.01).astype(np.float32) * 0.84
    if (rh, rw) != (H, W):
        rgb_r = cv2.resize(rgb_r, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    out = rgb_bgr.astype(np.float32) * (1.0 - alpha) + rgb_r[..., ::-1].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def render_world_view(scene_mesh, eye_dist, elev, azim, at_pt, rw, rh, device):
    R, T = look_at_view_transform(dist=eye_dist, elev=elev, azim=azim, at=(tuple(at_pt),), up=((0.0, 1.0, 0.0),))
    cams = PerspectiveCameras(focal_length=((1.85, 1.85),), R=R, T=T, device=device)
    raster_settings = RasterizationSettings(image_size=(rh, rw), blur_radius=0.0, faces_per_pixel=1, max_faces_per_bin=180000)
    lights = PointLights(
        device=device,
        location=[[at_pt[0] + 4.0, at_pt[1] + 7.0, at_pt[2] - 4.0]],
        ambient_color=((0.58, 0.58, 0.58),),
        diffuse_color=((0.52, 0.52, 0.52),),
        specular_color=((0.14, 0.14, 0.14),),
    )
    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cams, raster_settings=raster_settings),
        shader=SoftPhongShader(device=device, cameras=cams, lights=lights, blend_params=BlendParams(background_color=(0.97, 0.98, 0.99))),
    )
    img = renderer(scene_mesh)[0, ..., :3].detach().cpu().numpy()
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)[..., ::-1]


def fit_panel(im_bgr, pw, ph, bg=(247, 250, 252)):
    h, w = im_bgr.shape[:2]
    sc = min(pw / w, ph / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    rs = cv2.resize(im_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((ph, pw, 3), bg, dtype=np.uint8)
    y0, x0 = (ph - nh) // 2, (pw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Render 3-panel visualization for TokCap multi-person output")
    parser.add_argument("--pt", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Path to source video or image directory")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    data = torch.load(args.pt, map_location="cpu", weights_only=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    name = data["name"]
    N, T = int(data["N"]), int(data["T"])
    fps = float(data["fps"])
    f_blind = float(data["f_blind"])
    valid = data["valid"].numpy()
    verts_cam = data["verts_cam"].float().numpy()
    verts_w = data["verts_world"].float().numpy()
    j24_w = data["j24_world"].float()
    R_c2w = data["R_c2w"].float().numpy()
    C_cal = data["C_cal"].float().numpy()
    faces_t = data["faces"].long().to(device)
    tim = data["timings"]

    frames_bgr = load_frames_bgr(args.input, T)
    assert len(frames_bgr) == T, f"Expected {T} frames from {args.input}, got {len(frames_bgr)}"

    R_up = compute_gravity_align_rotation(j24_w, data["valid"])
    verts_up = np.einsum("ij,ntvj->ntvi", R_up, verts_w)
    j24_up = np.einsum("ij,ntkj->ntki", R_up, j24_w.numpy())
    C_up = np.einsum("ij,tj->ti", R_up, C_cal)
    R_c2w_up = np.einsum("ij,tjk->tik", R_up, R_c2w)

    all_feet_y, all_pel_xz = [], []
    for n in range(N):
        v = valid[n]
        if v.any():
            all_feet_y.append(verts_up[n, v, :, 1].min(axis=-1))
            all_pel_xz.append(j24_up[n, v, 0, :])
    y_floor = float(np.percentile(np.concatenate(all_feet_y), 5)) - 0.02
    pel_cat = np.concatenate(all_pel_xz, axis=0)
    center = pel_cat.mean(axis=0)
    span = float(max(np.ptp(pel_cat[:, 0]), np.ptp(pel_cat[:, 2]), 2.6))
    floor_mesh = build_checkerboard_floor(center[0], center[2], y_floor, half_span=max(4.2, span * 0.95), tile=1.0, device=device)

    cam_to_scene = center - C_up[0]
    azim_34 = math.degrees(math.atan2(-cam_to_scene[0], -cam_to_scene[2])) + 28.0
    dist_34 = max(5.2, span * 1.65)
    dist_top = max(6.8, span * 2.15)
    at_34 = [float(center[0]), float(y_floor + 0.95), float(center[2])]
    at_top = [float(center[0]), float(y_floor + 0.4), float(center[2])]

    W_OUT, H_OUT, HDR_H = 1920, 760, 72
    PH = H_OUT - HDR_H
    PW0, PW1, PW2 = 740, 620, 560

    mp4_path = out_dir / f"{name}_tokcap_multiperson.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_OUT}x{H_OUT}", "-r", f"{fps:.2f}", "-i", "-",
        "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    kf_indices = {int(round(f * (T - 1))) for f in (0.15, 0.40, 0.65, 0.88)}
    kf_frames = []

    for t in range(T):
        v_cam_act, col_act = [], []
        for n in range(N):
            if valid[n, t]:
                v_cam_act.append(verts_cam[n, t])
                col_act.append(PERSON_COLORS[n % len(PERSON_COLORS)])
        ov = render_camera_overlay(frames_bgr[t], v_cam_act, col_act, faces_t, f_blind, device)
        p0 = fit_panel(ov, PW0, PH, bg=(20, 24, 32))

        w_meshes = [floor_mesh]
        for n in range(N):
            col = PERSON_COLORS[n % len(PERSON_COLORS)]
            if valid[n, t]:
                vt = torch.from_numpy(verts_up[n, t]).float().to(device)
                ct = torch.tensor(col, dtype=torch.float32, device=device).view(1, 3).expand(len(vt), 3)
                w_meshes.append(Meshes(verts=[vt], faces=[faces_t], textures=TexturesVertex(verts_features=[ct])))
            tr_mask = valid[n, : t + 1]
            if tr_mask.sum() >= 2:
                tr_pts = j24_up[n, : t + 1][tr_mask, 0].copy()
                tr_pts[:, 1] = y_floor + 0.025
                rb = build_cylinder_ribbon(tr_pts[::2], radius=0.024, color=col, device=device)
                if rb is not None:
                    w_meshes.append(rb)
        w_meshes.append(build_camera_frustum_mesh(R_c2w_up[t], C_up[t], size=0.28, color=(0.06, 0.58, 0.52), device=device))
        if t >= 2:
            crb = build_cylinder_ribbon(C_up[: t + 1 : 2], radius=0.016, color=(0.06, 0.58, 0.52), device=device)
            if crb is not None:
                w_meshes.append(crb)

        scene_w = join_meshes_as_scene(w_meshes)
        p1 = render_world_view(scene_w, dist_34, 22.0, azim_34, at_34, PW1, PH, device)
        p2 = render_world_view(scene_w, dist_top, 76.0, azim_34, at_top, PW2, PH, device)

        canvas = np.full((H_OUT, W_OUT, 3), (18, 24, 38), dtype=np.uint8)
        canvas[HDR_H:, 0:PW0] = p0
        canvas[HDR_H:, PW0 : PW0 + PW1] = p1
        canvas[HDR_H:, PW0 + PW1 : W_OUT] = p2
        cv2.line(canvas, (PW0, HDR_H), (PW0, H_OUT), (210, 218, 230), 2)
        cv2.line(canvas, (PW0 + PW1, HDR_H), (PW0 + PW1, H_OUT), (210, 218, 230), 2)

        title = f"TokCap Multi-Person MoCap  |  {name}  (N={N}, Frame {t+1}/{T})"
        stats_s = (
            f"TokCap Core (B={N}): {tim['ms_tokcap_core_batched']:.2f} ms/f  |  "
            f"VO O(1): {tim['ms_metric_dpvo_p64']:.1f} ms/f  |  "
            f"Serial: {tim['fps_e2e_serial']:.1f} FPS  |  Dual-Stream: {tim['fps_e2e_dual_stream']:.1f} FPS"
        )
        cv2.putText(canvas, title, (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.74, (245, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, stats_s, (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (147, 197, 253), 1, cv2.LINE_AA)

        ff.stdin.write(canvas.tobytes())
        if t in kf_indices:
            kf_frames.append(canvas.copy())

    ff.stdin.close()
    ff.wait()
    assert ff.returncode == 0, f"ffmpeg failed with code {ff.returncode}"

    if kf_frames:
        rows_rs = [cv2.resize(f, (1600, int(round(1600 * H_OUT / W_OUT))), interpolation=cv2.INTER_AREA) for f in kf_frames]
        cv2.imwrite(str(out_dir / f"{name}_tokcap_multiperson_keyframes.png"), np.concatenate(rows_rs, axis=0))
    print(f"Rendered {mp4_path} ({mp4_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
