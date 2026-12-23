FROM opencfd/openfoam-run:2412

COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /uvx /usr/local/bin/

ARG UV_INDEX_URL=https://pypi.org/simple

ENV DEBIAN_FRONTEND=noninteractive \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    MPLBACKEND=Agg \
    PYVISTA_OFF_SCREEN=true \
    UV_INDEX_URL=${UV_INDEX_URL}

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    ca-certificates \
    curl \
    libgl1 \
    libglu1-mesa \
    libxrender1 \
    libxcursor1 \
    libxft2 \
    libxinerama1 \
    libxi6 \
    libsm6 \
    libxext6 \
    libfontconfig1 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

RUN uv venv --python /usr/bin/python3 /opt/venv && \
    uv pip install --python /opt/venv/bin/python \
        cadquery \
        gmsh \
        numpy \
        scipy \
        matplotlib \
        pyvista \
        meshio \
        mcp-server-fetch \
        pytest==8.4.1 \
        pytest-json-ctrf==0.3.5

ENV WM_PROJECT="OpenFOAM" \
    WM_PROJECT_VERSION="v2412" \
    WM_PROJECT_DIR="/usr/lib/openfoam/openfoam2412" \
    WM_OPTIONS="linux64GccDPInt32Opt" \
    FOAM_API="2412" \
    FOAM_ETC="/usr/lib/openfoam/openfoam2412/etc" \
    FOAM_APPBIN="/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/bin" \
    FOAM_LIBBIN="/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/lib" \
    FOAM_MPI="sys-openmpi" \
    OMPI_MCA_btl_vader_single_copy_mechanism="none" \
    OMPI_MCA_btl_base_warn_component_unused="0" \
    HWLOC_COMPONENTS="-gl,-opencl,-cuda,-nvml" \
    VIRTUAL_ENV="/opt/venv" \
    PATH="/opt/venv/bin:/usr/lib/x86_64-linux-gnu/openmpi/bin:/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/bin:/usr/lib/openfoam/openfoam2412/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/lib/sys-openmpi:/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/lib:/usr/lib/x86_64-linux-gnu/openmpi/lib:/usr/lib/openfoam/openfoam2412/platforms/linux64GccDPInt32Opt/lib/dummy"

# Verify CAD, Mesh, and CFD toolchains load cleanly in headless mode
RUN python -c "import cadquery as cq, gmsh, numpy, scipy, matplotlib, pyvista as pv, meshio; assert hasattr(pv, 'POpenFOAMReader'); print('CAD/Mesh/Viz OK:', cq.__version__, 'pyvista', pv.__version__)" && \
    which simpleFoam gmshToFoam checkMesh decomposePar reconstructPar postProcess foamToVTK

# Pre-install Node.js + @openai/codex via domestic mirror so Harbor codex trials skip slow runtime setup
ARG NODE_TARBALL_URL=https://nodejs.org/dist/v20.19.0/node-v20.19.0-linux-x64.tar.gz
ARG NPM_REGISTRY=https://registry.npmjs.org
RUN curl -fsSL "${NODE_TARBALL_URL}" | tar -xz -C /usr/local --strip-components=1 && \
    npm config set registry "${NPM_REGISTRY}" && \
    npm install -g @openai/codex @upstash/context7-mcp && \
    codex --version && which context7-mcp

WORKDIR /app
COPY workspace/specs.json /app/specs.json
RUN mkdir -p /app/work /app/output

ENTRYPOINT []
