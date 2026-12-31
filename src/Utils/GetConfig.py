from copy import deepcopy
from box import Box
import yaml
from torch import device, cuda
import os
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = SRC_ROOT / "config"

def get_config(
    env_override=None,
    alg_override=None,
    opponent_override=None,
    lambda_override=None,
    run_step_override=None,
    test_step_override=None,
):
    config_path = SRC_ROOT / "RLsetting.yaml"
    env_config_path = SRC_ROOT / "UnityEnv" / "EnvInfo.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        try:
            config = yaml.load(f, Loader=yaml.FullLoader)
        except yaml.YAMLError as exc:
            assert False, f"{config_path} error: {exc}"

    if env_override is not None:
        config["LearningControl"]["env"] = env_override
    if alg_override is not None:
        config["Algorithm"][0] = alg_override.lower()
    if opponent_override is not None:
        opponent = opponent_override.lower()
        if opponent not in ("rsa", "rba"):
            raise ValueError("opponent_override must be 'rsa' or 'rba'")
        config["Framework"][1] = opponent
    if run_step_override is not None:
        config["LearningControl"]["run_step"] = run_step_override
    if test_step_override is not None:
        config["LearningControl"]["test_step"] = test_step_override
    if lambda_override is not None:
        config["_lambda"] = lambda_override

    with open(env_config_path, "r", encoding="utf-8") as f:
        try:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)
        except yaml.YAMLError as exc:
            assert False, f"{env_config_path} error: {exc}"
        env_config = config_dict
    
    team0_config, team1_config, RLcontrol, merged_config = config_env_merge(config, env_config)
    return [Box(team0_config), Box(team1_config)], Box(RLcontrol), merged_config

def config_env_merge(config, unityenv):
    RLcontrol = config["LearningControl"]

    team0, team1 = config["Framework"][0].upper(), config["Framework"][1].upper()
    scenario, game = f"{team0}vs{team1}", RLcontrol["env"]

    if scenario not in unityenv: 
        raise KeyError(f"EnvInfo.yaml에 '{scenario}'시나리오가 없습니다.")
    elif game not in unityenv[scenario]:
        raise KeyError(f"{scenario}에 '{game}' 환경이 없습니다.")
    
    env_config = deepcopy(unityenv[scenario][game])
    # Explicit CLI/evaluation values take precedence over environment defaults.
    for key in ("run_step", "test_step"):
        default = env_config.pop(key)
        RLcontrol.setdefault(key, default)
    # Preserve the existing evaluation-only convention in main.py.
    if not RLcontrol["training"]:
        RLcontrol["run_step"] = 1
    for key in ("run_step", "test_step"):
        value = RLcontrol[key]
        if type(value) is not int or value < (1 if key == "run_step" else 0):
            raise ValueError(f"Invalid {key}: {value!r}")
    merged = {**config, **env_config}
    del merged["LearningControl"]

    optim_name = merged.get("optimiser") 
    param = merged.get("optimiser_param", {}).get(optim_name)
    if param is None: 
        raise KeyError(f"optimiser_param에서 '{optim_name}' 항목을 찾을 수 없습니다.")
    merged["optimiser_param"] = param
    merged["device"] = device("cuda" if cuda.is_available() else "cpu")
    env_info = f"EnvInfo:{game}"
    merged[env_info] = env_config

    team0_config, team1_config = deepcopy(merged), deepcopy(merged)
    for key, values in merged.items():
        if isinstance(values, (list, tuple)) and len(values)==2:
            team0_config[key] = values[0]
            team1_config[key] = values[1]
    team0_cfg = config_alg_merge(team0_config)
    team1_cfg = config_alg_merge(team1_config)

    return team0_cfg, team1_cfg, RLcontrol, merged

def config_alg_merge(config):
    if config["Framework"].lower() != "rsa":
        alg_name = config["Algorithm"]
        with open(CONFIG_ROOT / f"{alg_name}.yaml", "r", encoding="utf-8") as f:
            try:
                alg_config = yaml.load(f, Loader=yaml.FullLoader)
                final_config = {**alg_config, **config}
                return final_config
                # Algorithm 고유 Configuration 파일과 merge
            except yaml.YAMLError as exc:
                assert False, f"{algconfig_dir}.yaml error: {exc}"
    else: # RSA라면 그냥 Return
        return config

def save_config(config, save_path, filename="hyperparameters.yaml"):
    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, filename)
    cfg = config.copy()
    
    # device 객체는 직렬화가 불가능하므로 문자열로 변환
    if "device" in cfg:  # 원본 수정 방지를 위해 복사
        cfg["device"] = str(cfg["device"])

    for alg in range(0,2): # 2번 반복
        if cfg["Framework"][alg].lower() !="rsa":
            alg_name = cfg["Algorithm"][alg]
            with open(CONFIG_ROOT / f"{alg_name}.yaml", "r", encoding="utf-8") as f:
                alg_config = yaml.load(f, Loader=yaml.FullLoader)
                if alg_name == "irf" and "_lambda" in cfg:
                    alg_config["_lambda"] = cfg["_lambda"]
                cfg[f"config_{alg_name}"] = alg_config
    
    with open(file_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    
    # print(f"하이퍼파라미터 설정을 {file_path}에 저장했습니다.")
