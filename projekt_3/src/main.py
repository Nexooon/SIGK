from collections import namedtuple
from enum import Enum

import moderngl_window

from neural_window import NeuralPhongWindow
from phong_window import PhongWindow

Task = namedtuple('Task', ['window_args', 'window_cls'])


class TaskType(Enum):
    @property
    def window_args(self):
        return self.value.window_args

    @property
    def window_cls(self):
        return self.value.window_cls

    PHONG = Task(
        [
            "--shaders_dir_path=../resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            # "--output_path=../output/"
            "--output_path=../dataset_v2/"
        ],
        PhongWindow
    )

    NEURAL = Task(
        [
            "--shaders_dir_path=../resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            "--checkpoint_path=../checkpoints/cgan_relative_v3/best_generator.pt",
            "--output_path=../output_live/"
        ],
        NeuralPhongWindow
    )


if __name__ == '__main__':
    task = TaskType.NEURAL
    moderngl_window.run_window_config(task.window_cls, args=task.window_args)
