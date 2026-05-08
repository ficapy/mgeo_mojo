# MGeo MAX C API repro

## Requirements

- Linux x86_64 GPU host
- `pixi`
- Docker with NVIDIA Container Toolkit

## Quick start

Prepare artifacts:

```bash
pixi run download-model
pixi run convert-weights
pixi run export-mef-gpu
pixi run build-cpp
```

Run the C++ binary:

```bash
TEXT='浙江省杭州市余杭区阿里巴巴西溪园区' pixi run run-cpp-gpu
```

Build and run Docker:

```bash
pixi run docker-build-runtime
TEXT='北京市海淀区中关村大街27号' pixi run docker-run-runtime
```

## Notes

- Runtime inference is C++ only. Python is used only for weight conversion and MEF export.
- The runnable image still includes CUDA userspace pieces such as `libcublas.so.12` and `libcublasLt.so.12`.
- `pixi run capture-docker-deps` is only for a temporary Ubuntu-based debug image, not the final scratch image.
