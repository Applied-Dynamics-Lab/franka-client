# Sourced by pixi on environment activation (see [activation] in pixi.toml).
# Keep this POSIX sh: pixi may source it from bash or zsh.
#
# Overlays the colcon workspace (install_<distro>/) on top of the ROS underlay
# so `pixi run python ...` sees packages like arm_client. Skipped silently
# before the first build.

_adl_install="${PIXI_PROJECT_ROOT:-.}/install_${ROS_DISTRO:-humble}"
if [ -f "$_adl_install/setup.sh" ]; then
  . "$_adl_install/setup.sh"
fi
# arm_client's command-line tools (`fr3`): ament_python installs them for `ros2 run`, not on PATH
if [ -d "$_adl_install/arm_client/lib/arm_client" ]; then
  PATH="$_adl_install/arm_client/lib/arm_client:$PATH"
  export PATH
fi
unset _adl_install
