# 시뮬레이션용 ROS 2 통신 설정. sim/isaac/env.sh 와 sim/ros_env.sh 가 함께 읽는다.
# 두 쪽 설정이 다르면 서로를 못 보므로 값은 여기 한 곳에만 둔다.
#   - 도메인 31, 이 컴퓨터 안에서만 통신한다. 실제 로봇(도메인 30, 디스커버리 서버)과 섞이지 않는다.
#   - 도메인을 바꾸려면 양쪽 터미널 모두에서  LABRUNNER_SIM_DOMAIN=번호  를 먼저 준다.
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${LABRUNNER_SIM_DOMAIN:-31}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
# 로봇 모드(노트북의 robot_env.sh)에서 쓰는 값이 남아 있으면 지운다.
unset ROS_DISCOVERY_SERVER ROS_SUPER_CLIENT ROS_STATIC_PEERS ROS_LOCALHOST_ONLY
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
