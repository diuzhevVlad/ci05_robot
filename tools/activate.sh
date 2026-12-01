# Pixi activates the RoboStack underlay. Add our overlay after its first build.
if [ -f "${PIXI_PROJECT_ROOT}/install/local_setup.bash" ]; then
    source "${PIXI_PROJECT_ROOT}/install/local_setup.bash"
fi

# Official ZED SDK and its matching TensorRT libraries, installed for this user.
if [ -z "${ZED_SDK_RESOURCES_DIR:-}" ] && [ -f "$HOME/.local/share/ci05/zed-sdk-5.6.0/lib/libsl_zed.so" ]; then
    export ZED_SDK_RESOURCES_DIR="$HOME/.local/share/ci05/zed-sdk-5.6.0"
fi
if [ -n "${ZED_SDK_RESOURCES_DIR:-}" ]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$ZED_SDK_RESOURCES_DIR/lib:$ZED_SDK_RESOURCES_DIR/dependencies/ai_dependencies/lib"
fi
