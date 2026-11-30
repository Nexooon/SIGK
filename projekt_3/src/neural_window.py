import os

import moderngl
import numpy as np
import torch
from PIL import Image
from pyrr import Matrix44

from base_window import BaseWindow
from neural.features import CAMERA_POSITION, encode_scene_features
from neural.models import ConditionalGenerator


QUAD_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

QUAD_FRAG_SHADER = """
#version 330 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;

void main() {
    f_color = texture(u_tex, v_uv);
}
"""


class NeuralPhongWindow(BaseWindow):
    window_size = (768, 384)
    aspect_ratio = 2.0
    title = "SIGK projekt 3 - Phong OpenGL (lewo) vs Neural Renderer (prawo)"

    MIN_CAMERA_DIST = 3.5
    MAX_CAMERA_DIST = 18.0
    MIN_LIGHT_DIST = 2.5

    def __init__(self, **kwargs):
        super(NeuralPhongWindow, self).__init__(**kwargs)

        # Stałe macierze kamery identyczne jak podczas generacji zbioru (aspekt 1.0 dla kwadratowego widoku)
        self.proj = Matrix44.perspective_projection(45.0, 1.0, 0.1, 1000.0)
        self.lookat = Matrix44.look_at(
            CAMERA_POSITION.tolist(),
            (0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        )

        self.device = self._select_device()
        checkpoint_path = self.argv.checkpoint_path
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.feature_mode = ckpt.get("feature_mode", "relative")
        cond_dim = ckpt["cond_dim"]
        z_dim = ckpt.get("z_dim", 16)

        self.generator = ConditionalGenerator(cond_dim=cond_dim, z_dim=z_dim).to(self.device)
        self.generator.load_state_dict(ckpt["generator_state_dict"])
        self.generator.eval()
        print(
            f"Wczytano model: {checkpoint_path} "
            f"(epoka {ckpt.get('epoch', '?')}, tryb cech: {self.feature_mode}, urządzenie: {self.device})"
        )

        self.quad_prog = self.ctx.program(
            vertex_shader=QUAD_VERT_SHADER,
            fragment_shader=QUAD_FRAG_SHADER,
        )
        quad_verts = np.array(
            [
                # x,    y,   u,   v
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                -1.0,  1.0, 0.0, 1.0,
                 1.0,  1.0, 1.0, 1.0,
            ],
            dtype="f4",
        )
        self.quad_vbo = self.ctx.buffer(quad_verts.tobytes())
        self.quad_vao = self.ctx.simple_vertex_array(
            self.quad_prog, self.quad_vbo, "in_pos", "in_uv"
        )
        self.neural_tex = self.ctx.texture((128, 128), components=3)
        self.neural_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.rng = np.random.default_rng(seed=123)
        self.animate = True
        self.neural_only = False
        self.anim_time = 0.0
        self.screenshot_idx = 0

        self._randomize_scene()
        print("Sterowanie: [SPACE] pauza/animacja | [R] losowa scena | [M] tryb widoku | [P] zrzut ekranu")

    @staticmethod
    def _select_device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @classmethod
    def add_arguments(cls, parser):
        super().add_arguments(parser)
        parser.add_argument(
            "--checkpoint_path",
            type=str,
            required=True,
            help="Ścieżka do pliku best_generator.pt",
        )

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position = self.program["camera_position"]

    def _randomize_scene(self):
        """Losuje poprawną scenę zgodną z ograniczeniami zbioru treningowego."""
        while True:
            obj_pos = self.rng.uniform(-20.0, 20.0, size=3).astype("f4")
            cam_dist = np.linalg.norm(obj_pos - CAMERA_POSITION)
            if not (self.MIN_CAMERA_DIST <= cam_dist <= self.MAX_CAMERA_DIST):
                continue

            mvp = self.proj * self.lookat * Matrix44.from_translation(obj_pos.tolist())
            clip = np.asarray(mvp, dtype="f4")[3]
            if clip[3] <= 0.1:
                continue
            ndc = clip[:3] / clip[3]
            if not (-0.80 <= ndc[0] <= 0.80 and -0.80 <= ndc[1] <= 0.80 and -1.0 <= ndc[2] <= 1.0):
                continue

            light_pos = self.rng.uniform(-20.0, 20.0, size=3).astype("f4")
            if np.linalg.norm(light_pos - obj_pos) < self.MIN_LIGHT_DIST:
                continue

            self.obj_pos = obj_pos
            self.base_light_pos = light_pos
            self.current_light_pos = light_pos.copy()
            self.diffuse_rgb = self.rng.integers(30, 256, size=3).astype("f4")
            self.shininess = float(self.rng.uniform(3.0, 20.0))
            self.anim_time = 0.0
            print(
                f"Nowa scena | obj={np.round(self.obj_pos, 2)} | "
                f"light={np.round(self.base_light_pos, 2)} | "
                f"rgb={self.diffuse_rgb.astype(int).tolist()} | shininess={self.shininess:.2f}"
            )
            return

    def _render_neural_image(self) -> np.ndarray:
        """Uruchamia generator PyTorch dla bieżących parametrów sceny i zwraca obraz uint8 (128, 128, 3)."""
        feats = encode_scene_features(
            obj_pos=self.obj_pos,
            light_pos=self.current_light_pos,
            diffuse_rgb=self.diffuse_rgb,
            shininess=self.shininess,
            mode=self.feature_mode,
        )
        cond = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.generator(cond)[0]  # (3, 128, 128) w [-1, 1]

        img = ((pred.detach().cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return img

    def on_key_event(self, key, action, modifiers):
        keys = self.wnd.keys
        if action != keys.ACTION_PRESS:
            return

        if key == keys.SPACE:
            self.animate = not self.animate
            print(f"Animacja: {'WŁĄCZONA' if self.animate else 'PAUZA'}")
        elif key == keys.R:
            self._randomize_scene()
        elif key == keys.M:
            self.neural_only = not self.neural_only
            print(f"Tryb widoku: {'TYLKO NEURAL' if self.neural_only else 'SIDE-BY-SIDE (Phong vs Neural)'}")
        elif key == keys.P and self.output_path:
            raw = self.wnd.fbo.read(components=3)
            img = Image.frombuffer("RGB", self.wnd.fbo.size, raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            path = os.path.join(self.output_path, f"live_compare_{self.screenshot_idx:03d}.png")
            img.save(path)
            self.screenshot_idx += 1
            print(f"Zapisano zrzut ekranu: {path}")

    def on_render(self, time: float, frame_time: float):
        if self.animate:
            self.anim_time += frame_time
            # Płynny ruch światła po okręgu wokół kuli w granicach [-20, 20]
            radius = 8.0
            offset = np.array(
                [
                    radius * np.cos(self.anim_time * 1.2),
                    radius * 0.5 * np.sin(self.anim_time * 0.9),
                    radius * np.sin(self.anim_time * 1.2),
                ],
                dtype="f4",
            )
            self.current_light_pos = np.clip(self.obj_pos + offset, -20.0, 20.0)
        else:
            self.current_light_pos = self.base_light_pos

        bw, bh = self.wnd.fbo.size

        # Generacja obrazu przez sieć neuronową i zapis do tekstury OpenGL
        neural_img = self._render_neural_image()
        self.neural_tex.write(np.ascontiguousarray(neural_img[::-1]).tobytes())

        self.ctx.viewport = (0, 0, bw, bh)
        self.ctx.scissor = None
        self.ctx.clear(0.35, 0.35, 0.35, 1.0)

        if self.neural_only:
            side = min(bw, bh)
            x0 = (bw - side) // 2
            y0 = (bh - side) // 2
            self.ctx.viewport = (x0, y0, side, side)
            self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            self.neural_tex.use(location=0)
            self.quad_vao.render(moderngl.TRIANGLE_STRIP)
            return

        half_w = bw // 2
        sep = 2

        # Lewa połowa: referencyjny renderer Phonga (OpenGL)
        left_vp = (0, 0, half_w - sep // 2, bh)
        self.ctx.viewport = left_vp
        self.ctx.scissor = left_vp
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        model_matrix = Matrix44.from_translation(self.obj_pos.tolist())
        mvp = self.proj * self.lookat * model_matrix

        self.model_view_projection.write(mvp.astype("f4").tobytes())
        self.model_matrix.write(model_matrix.astype("f4").tobytes())
        self.material_diffuse.write((self.diffuse_rgb / 255.0).astype("f4").tobytes())
        self.material_shininess.write(np.array([self.shininess], dtype="f4").tobytes())
        self.light_position.write(self.current_light_pos.astype("f4").tobytes())
        self.camera_position.write(CAMERA_POSITION.astype("f4").tobytes())
        self.vao.render()

        # Prawa połowa: wynik z sieci neuronowej (cGAN)
        right_x = half_w + (sep - sep // 2)
        right_vp = (right_x, 0, bw - right_x, bh)
        self.ctx.viewport = right_vp
        self.ctx.scissor = right_vp
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        self.neural_tex.use(location=0)
        self.quad_vao.render(moderngl.TRIANGLE_STRIP)

        self.ctx.scissor = None
