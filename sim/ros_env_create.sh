#!/usr/bin/env bash
# 서버에 ROS 2 Jazzy + Nav2 를 sudo 없이 넣는다: 별도 conda 환경 labrunner_ros (RoboStack 패키지).
# Isaac Sim 이 들어 있는 axct_project 환경은 건드리지 않는다. 내려받는 양은 약 2.2 GB, 설치 후 6.9 GB, 4분쯤 걸린다.
#   bash ros_env_create.sh
# 다 만든 뒤 쓰는 법:   source sim/ros_env.sh
# 지울 때:              conda env remove -n labrunner_ros
#
# 꾸러미를 더할 때: 이미 만든 환경에 conda install 로 더하면 계산만 7~18분 걸렸다(측정).
# 아래 목록에 이름을 넣고 환경을 지운 뒤 다시 만드는 편이 빠르다.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"

ENV_NAME=labrunner_ros
CHANNELS=(--override-channels -c robostack-jazzy -c conda-forge)

env_prefix() { conda env list | awk -v n="$ENV_NAME" '$1 == n { print $NF }'; }

if [[ -n "$(env_prefix)" ]]; then
  echo "$ENV_NAME 환경이 이미 있습니다: $(env_prefix)"
else
  conda create -y -n "$ENV_NAME" "${CHANNELS[@]}" \
    python=3.12 \
    ros-jazzy-ros-base ros-jazzy-rmw-fastrtps-cpp \
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-simple-commander \
    ros-jazzy-nav2-loopback-sim \
    ros-jazzy-slam-toolbox \
    ros-jazzy-turtlebot3-navigation2 ros-jazzy-turtlebot3-description ros-jazzy-turtlebot3-msgs \
    ros-jazzy-teleop-twist-keyboard
fi

# 이 환경 안에서만 통하는 채널 설정. 나중에 패키지를 더할 때 같은 곳에서 받게 한다.
PREFIX="$(env_prefix)"
if [[ -z "$PREFIX" ]]; then
  echo "환경을 만들지 못했습니다." >&2
  exit 1
fi
if ! grep -qs robostack-jazzy "$PREFIX/.condarc"; then
  conda config --file "$PREFIX/.condarc" --add channels conda-forge
  conda config --file "$PREFIX/.condarc" --add channels robostack-jazzy
  conda config --file "$PREFIX/.condarc" --set channel_priority strict
fi

echo "완료: $PREFIX"
echo "사용:  source $(dirname "$(readlink -f "$0")")/ros_env.sh"
