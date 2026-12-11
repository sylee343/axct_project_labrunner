"""Isaac Sim 을 켤 때 LabRunner 스크립트들이 함께 쓰는 설정.

    from isaac_app import app_config, telemetry_state
    app = SimulationApp(app_config(gpu=0, width=960, height=540))

정해 둔 것
  - 화면 없이 켠다. 공용 서버이므로 GPU 는 하나만 쓴다.
  - NVIDIA 로 보내는 익명 사용 통계를 끈다. Isaac Sim 의 기본 설정(apps/isaacsim.exp.base.kit)은 켜짐이고,
    켜져 있으면 전송 프로그램(omni.telemetry.transmitter)이 5분마다 통계를 올린다. 아래 두 값을 끄면 같은 프로그램이
    "consent was disabled for all categories - exiting" 을 남기고 곧바로 끝난다 (2026-11-24 확인. 그 기록은
    site-packages/isaacsim/kit/logs/omni.telemetry.transmitter.log 에 남는다).
    이 설정은 이 파일을 거쳐 켠 Isaac Sim 에만 적용된다. 다른 방법으로 켜면 NVIDIA 의 기본값(켜짐)이다.
"""
import os

NO_TELEMETRY = ["--/telemetry/enableAnonymousData=false", "--/telemetry/enableAnonymousAppName=false"]


def app_config(gpu=None, width=960, height=540, extra_args=()):
    """SimulationApp 에 넘길 설정."""
    gpu = int(os.environ.get("LABRUNNER_GPU", "0")) if gpu is None else int(gpu)
    return {
        "headless": True,
        "multi_gpu": False,
        "active_gpu": gpu,
        "physics_gpu": gpu,
        "width": int(width),
        "height": int(height),
        "extra_args": NO_TELEMETRY + list(extra_args),
    }


def telemetry_state():
    """켜진 Isaac Sim 안에서 통계 전송 관련 값을 읽는다. 모두 꺼져 있으면 off 가 True."""
    import carb

    s = carb.settings.get_settings()
    values = {k: s.get(k) for k in ("/telemetry/enableAnonymousData", "/telemetry/enableAnonymousAppName",
                                    "/privacy/usage", "/privacy/performance", "/privacy/personalization")}
    return {"off": not any(bool(v) for v in values.values()), "values": values}
