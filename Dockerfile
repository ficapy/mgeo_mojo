FROM ubuntu:22.04 AS builder

WORKDIR /workspace

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl g++ xz-utils \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://pixi.sh/install.sh | bash

ENV PATH=/root/.pixi/bin:${PATH}

COPY pixi.toml ./
COPY cpp ./cpp

RUN pixi install
RUN pixi run build-cpp

FROM nvidia/cuda:12.2.2-runtime-ubuntu22.04 AS cuda-libs

RUN mkdir -p /out/usr/local/cuda/targets/x86_64-linux/lib \
 && cp -a /usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12* /out/usr/local/cuda/targets/x86_64-linux/lib/ \
 && cp -a /usr/local/cuda/targets/x86_64-linux/lib/libcublasLt.so.12* /out/usr/local/cuda/targets/x86_64-linux/lib/

FROM ubuntu:22.04 AS rootfs

RUN mkdir -p \
    /rootfs/app/build \
    /rootfs/app/model \
    /rootfs/app/weights \
    /rootfs/etc \
    /rootfs/lib/x86_64-linux-gnu \
    /rootfs/lib64 \
    /rootfs/opt/pixi-env/lib \
    /rootfs/opt/pixi-env/share/max \
    /rootfs/opt/pixi-env/share/max/.max_cache \
    /rootfs/tmp \
    /rootfs/usr/lib/x86_64-linux-gnu \
    /rootfs/usr/local/cuda/targets/x86_64-linux/lib \
    /rootfs/usr/local/nvidia/lib \
    /rootfs/usr/local/nvidia/lib64 \
 && chmod 1777 /rootfs/tmp

COPY --from=builder /workspace/build/mgeo_max_capi_repro /rootfs/app/build/mgeo_max_capi_repro
COPY model/labels.txt /rootfs/app/model/labels.txt
COPY model/vocab.txt /rootfs/app/model/vocab.txt
COPY weights/mgeo.gpu.mef /rootfs/app/weights/mgeo.gpu.mef
COPY weights/mgeo.registry.bin /rootfs/app/weights/mgeo.registry.bin
COPY weights/mgeo.registry.tsv /rootfs/app/weights/mgeo.registry.tsv

COPY --from=builder /workspace/.pixi/envs/default/lib/libAsyncRTMojoBindings.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libAsyncRTRuntimeGlobals.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libKGENCompilerRTShared.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libMGPRT.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libMSupportGlobals.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libNVPTX.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libgcc_s.so* /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libmax.so /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/lib/libstdc++.so* /rootfs/opt/pixi-env/lib/
COPY --from=builder /workspace/.pixi/envs/default/share/max/modular.cfg /rootfs/opt/pixi-env/share/max/modular.cfg

COPY --from=cuda-libs /out/usr/local/cuda/targets/x86_64-linux/lib/ /rootfs/usr/local/cuda/targets/x86_64-linux/lib/

RUN sed -i 's#/workspace/.pixi/envs/default#/opt/pixi-env#g' /rootfs/opt/pixi-env/share/max/modular.cfg \
 && cp -a /etc/host.conf /rootfs/etc/host.conf \
 && cp -a /etc/nsswitch.conf /rootfs/etc/nsswitch.conf \
 && cp -aL /lib64/ld-linux-x86-64.so.2 /rootfs/lib64/ld-linux-x86-64.so.2 \
 && cp -a /lib/x86_64-linux-gnu/libc.so.6 /rootfs/lib/x86_64-linux-gnu/libc.so.6 \
 && cp -a /lib/x86_64-linux-gnu/libdl.so.2 /rootfs/lib/x86_64-linux-gnu/libdl.so.2 \
 && cp -a /lib/x86_64-linux-gnu/libm.so.6 /rootfs/lib/x86_64-linux-gnu/libm.so.6 \
 && cp -a /lib/x86_64-linux-gnu/libpthread.so.0 /rootfs/lib/x86_64-linux-gnu/libpthread.so.0 \
 && cp -a /lib/x86_64-linux-gnu/librt.so.1 /rootfs/lib/x86_64-linux-gnu/librt.so.1

FROM scratch AS runtime

COPY --from=rootfs /rootfs/ /

ENV CONDA_PREFIX=/opt/pixi-env
ENV MODULAR_HOME=/opt/pixi-env/share/max
ENV HOME=/tmp
ENV LD_LIBRARY_PATH=/opt/pixi-env/lib:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /app

ENTRYPOINT ["/app/build/mgeo_max_capi_repro"]
CMD ["--device", "gpu", "--model-dir", "model", "--mef", "weights/mgeo.gpu.mef", "--weights-manifest", "weights/mgeo.registry.tsv", "--weights-data", "weights/mgeo.registry.bin"]
