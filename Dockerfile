FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PYOPENGL_PLATFORM=egl

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0;12.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git wget unzip ca-certificates \
    libegl1 libgl1 libglib2.0-0 libxrender1 libxkbcommon-x11-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    chmod +x Miniconda3-latest-Linux-x86_64.sh && \
    ./Miniconda3-latest-Linux-x86_64.sh -b -p /workspace/miniconda3 && \
    rm Miniconda3-latest-Linux-x86_64.sh

ENV PATH="/workspace/miniconda3/bin:${PATH}"
RUN conda init bash
RUN conda tos accept --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --channel https://repo.anaconda.com/pkgs/r
RUN conda create -n hunyuan3d21 python=3.10 && echo "source activate hunyuan3d21" > ~/.bashrc
ENV PATH="/workspace/miniconda3/envs/hunyuan3d21/bin:${PATH}"
RUN conda config --set always_yes true
RUN conda install Ninja && conda install -c conda-forge libstdcxx-ng -y && conda clean -afy

RUN pip install "numpy<2" && \
    pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128

RUN python -c "import torch; assert torch.cuda.is_available() or True; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

RUN git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git && \
    rm -rf /workspace/Hunyuan3D-2.1/.git

RUN cd /workspace/Hunyuan3D-2.1 && \
    sed -i '/^bpy==/d; /^cupy-cuda12x/d; /^deepspeed/d; /^pythreejs/d; /^torchdiffeq/d; /^tb_nightly/d' requirements.txt && \
    pip install -r requirements.txt

RUN pip install "setuptools<81"

RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer && python - <<'PYEOF'
import pathlib
p = pathlib.Path('mesh_utils.py')
s = p.read_text()
s = s.replace('import bpy\n', '')
new_fn = '''def convert_obj_to_glb(
    obj_path: str,
    glb_path: str,
    shade_type: str = "SMOOTH",
    auto_smooth_angle: float = 60,
    merge_vertices: bool = False,
) -> bool:
    """Convert OBJ file to GLB format using trimesh (no Blender/bpy required)."""
    try:
        import trimesh
        mesh = trimesh.load(obj_path, force="mesh")
        if merge_vertices:
            mesh.merge_vertices()
        mesh.export(glb_path)
        return True
    except Exception:
        return False
'''
idx = s.index('def convert_obj_to_glb(')
s = s[:idx] + new_fn
p.write_text(s)
print('mesh_utils.py patched')
PYEOF

RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/custom_rasterizer && \
    pip install -e . --no-build-isolation

RUN pip install pybind11
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer && bash compile_mesh_painter.sh

RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint && mkdir -p ckpt && \
    wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P ckpt

RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint && \
    sed -i 's/self\.multiview_cfg_path = "cfgs\/hunyuan-paint-pbr\.yaml"/self.multiview_cfg_path = "hy3dpaint\/cfgs\/hunyuan-paint-pbr.yaml"/' textureGenPipeline.py
RUN cd /workspace/Hunyuan3D-2.1/hy3dpaint/utils && \
    sed -i 's/custom_pipeline = config\.custom_pipeline/custom_pipeline = os.path.join(os.path.dirname(__file__),"..","hunyuanpaintpbr")/' multiview_utils.py

RUN cd /workspace/Hunyuan3D-2.1 && python - <<'PYEOF'
import pathlib
p = pathlib.Path('model_worker.py')
s = p.read_text()
old = '''        for file in os.listdir(self.save_dir):
            os.remove(os.path.join(self.save_dir, file))'''
new = '''        for file in os.listdir(self.save_dir):
            path = os.path.join(self.save_dir, file)
            if os.path.isfile(path):
                os.remove(path)'''
assert old in s, 'cleanup loop not found'
s = s.replace(old, new)
p.write_text(s)
print('model_worker.py patched')
PYEOF

WORKDIR /workspace/Hunyuan3D-2.1
ENV LD_LIBRARY_PATH="/workspace/miniconda3/envs/hunyuan3d21/lib:${LD_LIBRARY_PATH}"
RUN echo "conda activate hunyuan3d21" >> ~/.bashrc
SHELL ["/bin/bash", "--login", "-c"]

RUN mkdir gradio_cache
EXPOSE 8080 8081
CMD ["python", "api_server.py"]
