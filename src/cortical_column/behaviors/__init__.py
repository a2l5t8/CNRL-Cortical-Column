"""Custom behaviors, grouped by their framework responsibility."""

from conex.nn.priority import ALL_PRIORITIES

ALL_PRIORITIES.update(
    {
        "DenseDendriticInput": 180,
        "Conv2dWTASTDP": 500,
    }
)
