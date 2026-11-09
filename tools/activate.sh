# Pixi activates the RoboStack underlay. Add our overlay after its first build.
if [ -f "${PIXI_PROJECT_ROOT}/install/local_setup.bash" ]; then
    source "${PIXI_PROJECT_ROOT}/install/local_setup.bash"
fi
