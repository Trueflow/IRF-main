import argparse

def parse_args():
    """
    명령줄 인자를 파싱하는 함수입니다.
    
    Returns:
        argparse.Namespace: 파싱된 명령줄 인자가 포함된 객체
    """
    parser = argparse.ArgumentParser(description='Run Unity ML-Agents with custom configurations.')
    parser.add_argument('--workerid', type=int, default=0, help='Worker ID for Unity Environment (default: 0)')
    parser.add_argument(
        '--base-seed',
        type=int,
        default=1000,
        help='Base seed used as base_seed + workerid when --seed is omitted (default: 1000)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Explicit random seed. Overrides the workerid-derived seed.',
    )
    parser.add_argument(
        '--env',
        type=str,
        default=None,
        help='Unity environment name. Overrides LearningControl.env.',
    )
    parser.add_argument(
        '--alg',
        type=str,
        default=None,
        help='Training algorithm. Overrides the first item in Algorithm.',
    )
    parser.add_argument(
        '--opponent',
        choices=('rsa', 'rba'),
        default=None,
        help='Opponent framework override: rsa or rule-based rba.',
    )
    parser.add_argument(
        '--env-executable',
        type=str,
        default=None,
        help='Optional explicit Unity executable path.',
    )
    parser.add_argument(
        '--lambda', '--lambda-value',
        dest='lambda_value',
        type=float,
        default=None,
        help='IRF lambda value. Overrides config/irf.yaml.',
    )
    parser.add_argument(
        '--run-label',
        type=str,
        default=None,
        help='Stable result subdirectory, for example stability/lambda_0p01/seed_1001.',
    )
    parser.add_argument(
        '--run-step',
        type=int,
        default=None,
        help='Training-step override for smoke tests or batch runs.',
    )
    parser.add_argument(
        '--test-step',
        type=int,
        default=None,
        help='Evaluation-step override for smoke tests or batch runs.',
    )
    parser.add_argument('--graphic', type=str, default="False", help='no-grphic option for Unity Environment (default: false)')
    # parser.add_argument('--actor', type=str, default='rnn', help='Configuration for team0 (e.g., rnn)')
    
    return parser.parse_args() 
