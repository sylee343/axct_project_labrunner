# 로봇에서 ROS 2 를 쓰는 스크립트들이 함께 읽는 설정. 터미널에서 직접 쓸 때는  source ~/labrunner/robot/env.sh
#   - 도메인 30, 로봇 안의 디스커버리 서버(로봇 IP:11811)를 거쳐 통신한다. 노트북의 ~/robot_env.sh 에도 같은 값을 둔다.
#   - 값을 바꿀 때는 여기 한 곳만 고친다 (bringup.sh, map_drive.sh 가 이 파일을 읽는다).
source /opt/ros/jazzy/setup.bash
source "$HOME/turtlebot3_ws/install/setup.bash"
export ROS_DOMAIN_ID=30 LDS_MODEL=LDS-03 TURTLEBOT3_MODEL=burger
LABRUNNER_ROBOT_IP="${LABRUNNER_ROBOT_IP:-192.168.0.10}"      # 로봇의 IP 로 바꾼다 (노트북에서도 닿는 주소)
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DISCOVERY_SERVER="$LABRUNNER_ROBOT_IP:11811"
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/super_client.xml"
