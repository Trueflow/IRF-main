from .irf_learner import IRFagent
from .coma_learner import COMAagent
from .cds_learner import CDSagent
from .qmix_learner import QLearner
# coma, irf fixed version
REGISTRY = {}

REGISTRY["irf"] = IRFagent
REGISTRY["coma"] = COMAagent
REGISTRY["cds"] = CDSagent
REGISTRY["qmix"] = QLearner

