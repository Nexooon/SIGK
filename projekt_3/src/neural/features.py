import numpy as np
from pyrr import Matrix44

CAMERA_POSITION = np.array([5.0, 5.0, 15.0], dtype=np.float32)

_PROJ = Matrix44.perspective_projection(45.0, 1.0, 0.1, 1000.0)
_LOOKAT = Matrix44.look_at(
    CAMERA_POSITION.tolist(),
    (0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
)
_VIEW_PROJ = _PROJ * _LOOKAT


def get_feature_dim(mode: str = "relative") -> int:
    if mode == "raw":
        return 10
    if mode == "relative":
        return 26
    raise ValueError(f"Nieznany tryb cech: {mode}")


def encode_scene_features(
    obj_pos,
    light_pos,
    diffuse_rgb,
    shininess: float,
    mode: str = "relative",
) -> np.ndarray:
    """
    Koduje parametry sceny do znormalizowanego wektora float32.
    - diffuse_rgb: wartości z zakresu [0, 255]
    - shininess: wartość z zakresu [3, 20]
    """
    obj_pos = np.asarray(obj_pos, dtype=np.float32)
    light_pos = np.asarray(light_pos, dtype=np.float32)
    diffuse_rgb = np.asarray(diffuse_rgb, dtype=np.float32)

    # Cechy bazowe znormalizowane do [-1, 1]
    obj_norm = obj_pos / 20.0
    light_norm = light_pos / 20.0
    color_norm = diffuse_rgb / 127.5 - 1.0
    shininess_norm = np.array([(float(shininess) - 11.5) / 8.5], dtype=np.float32)

    raw_feats = np.concatenate([obj_norm, light_norm, color_norm, shininess_norm])
    if mode == "raw":
        return raw_feats.astype(np.float32)

    # Cechy relatywne: geometria Phonga + rzutowanie na ekran
    vec_to_light = light_pos - obj_pos
    light_dist = float(np.linalg.norm(vec_to_light))
    light_dir = vec_to_light / (light_dist + 1e-6)
    light_dist_feat = np.array([np.log1p(light_dist) / 4.0], dtype=np.float32)

    vec_to_cam = CAMERA_POSITION - obj_pos
    cam_dist = float(np.linalg.norm(vec_to_cam))
    cam_dir = vec_to_cam / (cam_dist + 1e-6)
    # Odwrotność odległości od kamery odpowiada pozornemu rozmiarowi kuli na ekranie
    inv_cam_dist = np.array([5.0 / (cam_dist + 1e-6)], dtype=np.float32)

    # Projekcja środka kuli do współrzędnych ekranowych NDC [-1, 1]
    model_matrix = Matrix44.from_translation(obj_pos.tolist())
    mvp = _VIEW_PROJ * model_matrix
    clip = np.asarray(mvp, dtype=np.float32)[3]
    ndc_xy = (clip[:2] / (clip[3] + 1e-6)).astype(np.float32)

    rel_feats = np.concatenate([
        raw_feats,
        vec_to_light / 40.0,
        light_dir,
        light_dist_feat,
        vec_to_cam / 40.0,
        cam_dir,
        inv_cam_dist,
        ndc_xy,
    ])
    return rel_feats.astype(np.float32)
