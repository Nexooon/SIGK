import csv
import os

import moderngl
import numpy as np
from PIL import Image
from pyrr import Matrix44

from base_window import BaseWindow


class PhongWindow(BaseWindow):
    NUM_SAMPLES = 3000
    TARGET_SIZE = (128, 128)
    CAMERA_POSITION = np.array([5.0, 5.0, 15.0], dtype='f4')

    # Zabezpieczenia geometryczne (dla standardowej kuli o promieniu ~1.0)
    MIN_LIGHT_DIST = 2.5     # światło nie może znaleźć się wewnątrz kuli
    MIN_CAMERA_DIST = 3.5    # kula nie może nachodzić na kamerę
    MAX_CAMERA_DIST = 18.0   # eliminuje oddalone kule
    MIN_VISIBLE_PIXELS = 200

    def __init__(self, **kwargs):
        super(PhongWindow, self).__init__(**kwargs)
        self.frame = 0
        self.rng = np.random.default_rng(seed=42)

        # Stałe macierze kamery
        self.proj = Matrix44.perspective_projection(45.0, self.aspect_ratio, 0.1, 1000.0)
        self.lookat = Matrix44.look_at(
            self.CAMERA_POSITION.tolist(),
            (0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
        )

        self.csv_file = None
        self.csv_writer = None
        if self.output_path:
            self.images_dir = os.path.join(self.output_path, 'images')
            os.makedirs(self.images_dir, exist_ok=True)

            csv_path = os.path.join(self.output_path, 'metadata.csv')
            self.csv_file = open(csv_path, mode='w', newline='', encoding='utf-8')
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([
                'filename',
                'obj_x', 'obj_y', 'obj_z',
                'light_x', 'light_y', 'light_z',
                'diffuse_r', 'diffuse_g', 'diffuse_b',
                'shininess',
                'visible_pixels'
            ])

    def init_shaders_variables(self):
        self.model_view_projection = self.program["model_view_projection"]
        self.model_matrix = self.program["model_matrix"]
        self.material_diffuse = self.program["material_diffuse"]
        self.material_shininess = self.program["material_shininess"]
        self.light_position = self.program["light_position"]
        self.camera_position = self.program["camera_position"]

    def _sample_valid_scene(self):
        """Losuje parametry sceny z odrzuceniem konfiguracji poza kadrem lub ze światłem wewnątrz kuli."""
        while True:
            model_translation = self.rng.uniform(-20.0, 20.0, size=3).astype('f4')

            # Kula nie może być zbyt blisko kamery ani zbyt daleko (zbyt mała na obrazie)
            cam_dist = np.linalg.norm(model_translation - self.CAMERA_POSITION)
            if not (self.MIN_CAMERA_DIST <= cam_dist <= self.MAX_CAMERA_DIST):
                continue

            # Test widoczności środka kuli w stożku widzenia kamery (NDC)
            model_matrix = Matrix44.from_translation(model_translation.tolist())
            mvp = self.proj * self.lookat * model_matrix
            clip = np.asarray(mvp, dtype='f4')[3]
            if clip[3] <= 0.1:
                continue
            ndc = clip[:3] / clip[3]
            if not (-0.85 <= ndc[0] <= 0.85 and -0.85 <= ndc[1] <= 0.85 and -1.0 <= ndc[2] <= 1.0):
                continue

            # Losowanie pozycji światła poza wnętrzem kuli
            light_position = self.rng.uniform(-20.0, 20.0, size=3).astype('f4')
            if np.linalg.norm(light_position - model_translation) < self.MIN_LIGHT_DIST:
                continue

            # Kolor rozproszenia <0, 255> oraz połyskliwość [3, 20]
            diffuse_rgb = self.rng.integers(0, 256, size=3)
            material_shininess = float(self.rng.uniform(3.0, 20.0))

            return model_translation, model_matrix, mvp, light_position, diffuse_rgb, material_shininess

    def on_render(self, time: float, frame_time: float):
        if self.output_path and self.frame >= self.NUM_SAMPLES:
            if self.csv_file and not self.csv_file.closed:
                self.csv_file.close()
            self.wnd.close()
            return

        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

        (
            model_translation,
            model_matrix,
            model_view_projection,
            light_position,
            diffuse_rgb,
            material_shininess,
        ) = self._sample_valid_scene()

        material_diffuse_norm = (diffuse_rgb / 255.0).astype('f4')

        self.model_view_projection.write(model_view_projection.astype('f4').tobytes())
        self.model_matrix.write(model_matrix.astype('f4').tobytes())
        self.material_diffuse.write(material_diffuse_norm.tobytes())
        self.material_shininess.write(np.array([material_shininess], dtype='f4').tobytes())
        self.light_position.write(light_position.tobytes())
        self.camera_position.write(self.CAMERA_POSITION.tobytes())

        self.vao.render()

        if self.output_path:
            raw_bytes = self.wnd.fbo.read(components=3)
            img = (
                Image.frombuffer('RGB', self.wnd.fbo.size, raw_bytes)
                .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            )
            if img.size != self.TARGET_SIZE:
                img = img.resize(self.TARGET_SIZE, Image.Resampling.LANCZOS)

            # Ostateczna walidacja na wyrenderowanym obrazie
            img_np = np.asarray(img)
            visible_pixels = int(np.sum(np.any(img_np > 0, axis=-1)))
            if visible_pixels < self.MIN_VISIBLE_PIXELS:
                return

            filename = f'image_{self.frame:04d}.png'
            img.save(os.path.join(self.images_dir, filename))

            self.csv_writer.writerow([
                filename,
                f'{model_translation[0]:.6f}',
                f'{model_translation[1]:.6f}',
                f'{model_translation[2]:.6f}',
                f'{light_position[0]:.6f}',
                f'{light_position[1]:.6f}',
                f'{light_position[2]:.6f}',
                int(diffuse_rgb[0]),
                int(diffuse_rgb[1]),
                int(diffuse_rgb[2]),
                f'{material_shininess:.6f}',
                visible_pixels,
            ])

            self.frame += 1
            if self.frame % 100 == 0:
                self.csv_file.flush()
                print(f'Wygenerowano {self.frame}/{self.NUM_SAMPLES} obrazów')

            if self.frame >= self.NUM_SAMPLES:
                self.csv_file.close()
                print(f'Zakończono generację zbioru w: {self.output_path}')
                self.wnd.close()
