from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

import EnvSetting.TeamInfo as teaminfo
from EnvSetting.GameInfo import GameSetting

import run_utils.EnvManager as EnvManager
from run_utils.run import agents_run, agents_step, agents_write
from run_utils.rba_test_scheduler import (
    run_scheduled_rba_test,
    validate_schedule_config,
)
from Utils.GetConfig import get_config, save_config
from Utils.parse import parse_args

import torch
import random
import numpy as np
import gc
import sys
import time
import traceback

# from pympler import muppy, summary


def set_random_seed(seed):
    """Seed the Python learner and deterministic CUDA backends when available."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == '__main__':
    process_started_at = time.perf_counter()
    loop_started_at = None
    training_elapsed = None
    print("프로그램 시작")
    env = None
    try:
        arg = parse_args()
        workerId, graphic = arg.workerid, arg.graphic
        seed = arg.seed if arg.seed is not None else arg.base_seed + workerId
        set_random_seed(seed)
        # no_graphic_setting = False  # True if graphic=="False" else False
        graphic_option = True if graphic=="False" else False
        configlist, ENVargs, merged_config = get_config(
            env_override=arg.env,
            alg_override=arg.alg,
            opponent_override=arg.opponent,
            lambda_override=arg.lambda_value,
            run_step_override=arg.run_step,
            test_step_override=arg.test_step,
        ) # config 파일 불러오기 [team0, team1] 순서
        rba_test_config = ENVargs.rule_based_test
        validate_schedule_config(
            rba_test_config,
            ENVargs.save_interval,
            workerId,
        )
        merged_config["LearningControl"] = ENVargs.to_dict()
        merged_config["seed"] = seed
        merged_config["worker_id"] = workerId
        merged_config["run_label"] = arg.run_label
        if arg.lambda_value is not None:
            merged_config["_lambda"] = arg.lambda_value
        env_name, save_path, load_path = GameSetting(
            configlist,
            ENVargs.env,
            run_label=arg.run_label,
        ) # 유니티 환경 경로 설정 (file_name)
        if arg.env_executable is not None:
            env_name = arg.env_executable
        save_config(merged_config, save_path) # 현재 하이퍼파라미터 설정을 파일로 저장
        
        # 유니티 환경 초기화
        engine_configuration_channel = EngineConfigurationChannel()
        env = UnityEnvironment(file_name=env_name, side_channels=[engine_configuration_channel],worker_id=workerId,seed=seed,no_graphics=graphic_option)
        env.reset()
        engine_configuration_channel.set_configuration_parameters(time_scale=20.0, quality_level=1)
        # 원래 학습시 Time Scale 20으로 설정 (영상용 : 2)
        # 설정한 환경 출력
        print(f'TrainStep : {ENVargs.run_step} | TestStep: {ENVargs.test_step} | Worker ID: {workerId} | Seed: {seed}\n')
        TeamInfo = teaminfo.teamInfo(env, configlist)
        RSAmode = True if configlist[1].Framework!="marl" else False # rsa or rba
        startStep, win_count = 0, {0:0, 1:0} # team0 / team1 이긴 횟수

        loop_started_at = time.perf_counter()
        for team, info in TeamInfo.items(): 
            EnvManager.InitialSetting(team, info, env, save_path, load_path[team])
        for step in range(1, ENVargs.run_step+ENVargs.test_step+1):
            if step == ENVargs.run_step: # 학습이 끝났는지 확인
                training_elapsed = time.perf_counter() - loop_started_at
                print(
                    f"[BENCHMARK] phase=train steps={ENVargs.run_step} "
                    f"seconds={training_elapsed:.3f}",
                    flush=True,
                )
                final_training_episode = TeamInfo[0][-1]["WriteScheme"]["episode"]
                EnvManager.LearningEnd(step, ENVargs, TeamInfo)
                if rba_test_config.enabled and rba_test_config.execution_mode == "queue" and RSAmode:
                    learner = TeamInfo[0][-1]
                    run_scheduled_rba_test(
                        rba_test_config, ENVargs.env, workerId,
                        {
                            "team": 0,
                            "episode": final_training_episode,
                            "training_step": step,
                            "save_index": learner["WriteScheme"]["checkpoint_save_count"],
                            "checkpoint": learner["agent"].save_path + "/ckpt",
                            "algorithm": learner["algorithm"],
                            "env_executable": env_name,
                            "training_seed": seed,
                            "train_opponent": configlist[1].Framework,
                        },
                        final=True,
                    )
                env.reset()
                engine_configuration_channel.set_configuration_parameters(time_scale=20.0)
                win_count = {0:0, 1:0}
            for team, Info in TeamInfo.items(): agents_run(env, Info, step)

            env.step() # Proceed to next step

            for team, Info in TeamInfo.items(): agents_step(env, Info)

            if TeamInfo[0][-1]["memory"]["done"]:
                if (step-startStep)>99:
                    EnvManager.calculate_win(env, TeamInfo, win_count, RSAmode)
                    if ENVargs.training:
                        for team, Info in TeamInfo.items(): 
                            if Info[1].train_mode: 
                                agents_write(Info) # learning method
                        print(f"step {step}, episode end - Learning End")
                    saved_checkpoints = EnvManager.episodeEnd(
                        step, startStep, TeamInfo, ENVargs, win_count
                    )
                    for save_event in saved_checkpoints:
                        save_event.update(
                            env_executable=env_name,
                            training_seed=seed,
                            train_opponent=configlist[1].Framework,
                        )
                        run_scheduled_rba_test(
                            rba_test_config,
                            ENVargs.env,
                            workerId,
                            save_event,
                        )
                    # gc.collect()
                    # torch.cuda.empty_cache()
                EnvManager.memoryClear(TeamInfo)
                startStep = step+1
            # step Memory 정리
            for team, Info in TeamInfo.items():
                Info[-1]["memory"].clear()
            # torch.cuda.empty_cache()

    except RuntimeError as e:
        # CUDA Out of Memory 또는 기타 런타임 오류 처리
        traceback.print_exc()
        sys.exit(1)  # 오류 코드 1로 종료
    except Exception as e:
        # 기타 예외 처리
        traceback.print_exc()
        sys.exit(1)  # 오류 코드 1로 종료
    finally:
        total_elapsed = time.perf_counter() - process_started_at
        if loop_started_at is not None:
            loop_elapsed = time.perf_counter() - loop_started_at
            test_elapsed = (
                loop_elapsed - training_elapsed
                if training_elapsed is not None
                else float("nan")
            )
            print(
                f"[BENCHMARK] phase=total train_seconds={training_elapsed} "
                f"test_seconds={test_elapsed:.3f} loop_seconds={loop_elapsed:.3f} "
                f"process_seconds={total_elapsed:.3f}",
                flush=True,
            )
        # Unity 환경 종료
        if env is not None:
            env.close()
            print("Unity 환경이 안전하게 종료되었습니다.")
