# Isaac Sim 실행 환경. 스크립트나 터미널에서  source env.sh  로 불러 쓴다.
#   - conda 환경 axct_project (Python 3.12, Isaac Sim 6.0.1) 를 켠다.
#   - 공용 서버이므로 GPU 를 하나만 쓴다. 기본 0번, 다른 번호는  LABRUNNER_GPU=2 source env.sh
#   - Isaac Sim 에 들어 있는 ROS 2 Jazzy 라이브러리를 쓰도록 맞춘다(서버에 ROS 를 따로 깔지 않아도 된다).
#   - ROS 통신 설정은 ../ros_common.sh 에 있다 (도메인 31, 이 서버 안에서만. 실제 로봇은 도메인 30).
#   - Nav2 같은 바깥 ROS 프로그램은 다른 환경(labrunner_ros)이다. 터미널을 따로 열어  source ../ros_env.sh
_lr_dir="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate axct_project || return 1 2>/dev/null || exit 1
export LABRUNNER_GPU="${LABRUNNER_GPU:-0}"

# isaacsim 패키지 위치 (import 하지 않고 위치만 찾는다)
LABRUNNER_ISAACSIM_DIR="$(python -c 'import importlib.util as u; s = u.find_spec("isaacsim"); print(list(s.submodule_search_locations)[0] if s and s.submodule_search_locations else "")' 2>/dev/null)"
export LABRUNNER_ISAACSIM_DIR
if [[ -n "$LABRUNNER_ISAACSIM_DIR" ]]; then
  _lr_ros_lib="$LABRUNNER_ISAACSIM_DIR/exts/isaacsim.ros2.core/jazzy/lib"
  export ROS_DISTRO=jazzy
  case ":${LD_LIBRARY_PATH:-}:" in            # 같은 경로를 두 번 붙이지 않는다
    *":$_lr_ros_lib:"*) ;;
    *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_lr_ros_lib" ;;
  esac
  unset _lr_ros_lib
else
  echo "[env.sh] isaacsim 패키지를 찾지 못했습니다. conda 환경 axct_project 를 확인하세요." >&2
fi
source "$_lr_dir/../ros_common.sh"
unset _lr_dir
# 다른 ROS(labrunner_ros 등)를 켠 터미널에서 넘어왔으면 그 흔적이 남아 Isaac Sim 내장 ROS 와 섞일 수 있다.
if [[ -n "${AMENT_PREFIX_PATH:-}" ]]; then
  echo "[env.sh] 주의: 이 터미널에 다른 ROS 설정이 남아 있습니다(AMENT_PREFIX_PATH). 새 터미널에서 다시 실행하세요." >&2
fi
