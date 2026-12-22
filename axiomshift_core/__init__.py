# -*- coding: utf-8 -*-
"""
AxiomShift 统一双台架架构包（无对照基线）。

共享核心: core_manifold.py
在役适配: adapter_gpu_rtx5070.py（TB1）、adapter_rtp_3zone.py（TB2）
唯一入口: run_unified_axiomshift.py
"""

try:
    from .core_manifold import (
        ARCHITECTURE_MANIFEST,
        EXPLORATORY_STATUS,
        ContinuousManifoldState,
        DualLayerSafetyShield,
        FusedDualLayerMargins,
        NonIdentifiableAbstainFSM,
        fuse_dual_layer_margins,
    )
except ImportError:  # 直接以脚本方式运行本文件时无包上下文，回退到同目录绝对导入
    if not __package__:
        from core_manifold import (
            ARCHITECTURE_MANIFEST,
            EXPLORATORY_STATUS,
            ContinuousManifoldState,
            DualLayerSafetyShield,
            FusedDualLayerMargins,
            NonIdentifiableAbstainFSM,
            fuse_dual_layer_margins,
        )
    else:
        raise

__all__ = [
    "ARCHITECTURE_MANIFEST",
    "EXPLORATORY_STATUS",
    "ContinuousManifoldState",
    "DualLayerSafetyShield",
    "FusedDualLayerMargins",
    "NonIdentifiableAbstainFSM",
    "fuse_dual_layer_margins",
]
