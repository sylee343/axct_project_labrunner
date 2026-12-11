# 서버에서 ROS 2 Jazzy + Nav2 를 켠다 (conda 환경 labrunner_ros). 터미널에서  source ros_env.sh  로 불러 쓴다.
#   - Isaac Sim 은 다른 환경(axct_project)이다. 한 터미널에 둘을 섞지 말고 터미널을 따로 연다.
#   - 통신 설정은 ros_common.sh 에 있다 (도메인 31, 이 서버 안에서만).
#   - 환경이 없으면 먼저  bash ros_env_create.sh
_lr_dir="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

# Isaac Sim 용 env.sh 를 읽은 터미널이면 Isaac Sim 에 들어 있는 ROS 라이브러리 경로가 남아 있다. 섞이지 않게 뺀다.
if [[ "${LD_LIBRARY_PATH:-}" == */exts/isaacsim.ros2.core/* ]]; then
  _lr_ld="$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/exts/isaacsim\.ros2\.core/' | paste -sd: -)"
  if [[ -n "$_lr_ld" ]]; then export LD_LIBRARY_PATH="$_lr_ld"; else unset LD_LIBRARY_PATH; fi
  unset _lr_ld
fi

if ! conda activate labrunner_ros; then
  echo "[ros_env.sh] conda 환경 labrunner_ros 가 없습니다. 먼저  bash $_lr_dir/ros_env_create.sh" >&2
  unset _lr_dir
  return 1 2>/dev/null || exit 1
fi
source "$_lr_dir/ros_common.sh"
unset _lr_dir
