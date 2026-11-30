
"""
移动 Token MT 用量估算器

依据官方手册中的两个模型参考示例进行比例估算。
支持单模型和多模型输入。
估算结果仅供参考，不代表实际扣费。
"""

import re
from typing import Any


# 官方手册参考数据：4万输入 Token 对应的 MT
MODEL_REFERENCE = {
    "DeepSeek-V4-Flash": {
        "input_tokens": 40000,
        "mt": 16000,
    },
    "GLM-5.3": {
        "input_tokens": 40000,
        "mt": 135000,
    },
}


def _normalize_model_name(model: str) -> str:
    """根据模型名称进行大小写无关的规范化匹配。"""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("模型名称不能为空。")

    normalized = re.sub(r"\s+", "", model).lower()

    for supported_model in MODEL_REFERENCE:
        candidate = re.sub(r"\s+", "", supported_model).lower()
        if normalized == candidate:
            return supported_model

    raise ValueError(
        f"暂不支持估算该模型：{model}。"
        "当前仅支持手册提供参考数据的模型："
        + "、".join(MODEL_REFERENCE.keys())
    )


def _extract_supported_models(model: str) -> list[str]:
    """
    从一个字符串中识别一个或多个受支持模型。

    例如：
    DeepSeek-V4-Flash
    DeepSeek-V4-Flash,GLM-5.3
    DeepSeek-V4-Flash 和 GLM-5.3
    """

    if not isinstance(model, str) or not model.strip():
        raise ValueError("模型名称不能为空。")

    text = re.sub(r"\s+", "", model).lower()

    matched = []

    for supported_model in MODEL_REFERENCE:
        candidate = re.sub(r"\s+", "", supported_model).lower()

        if candidate in text:
            matched.append(supported_model)

    if not matched:
        return [_normalize_model_name(model)]

    return matched


def _validate_input_tokens(input_tokens: Any) -> int:
    """校验输入 Token 数量，拒绝布尔值、小数和非正整数。"""

    if isinstance(input_tokens, bool):
        raise ValueError("input_tokens 必须是正整数。")

    if isinstance(input_tokens, str):
        if not input_tokens.strip().isdigit():
            raise ValueError("input_tokens 必须是正整数。")
        input_tokens = int(input_tokens)

    if not isinstance(input_tokens, int) or input_tokens <= 0:
        raise ValueError("input_tokens 必须是正整数。")

    return input_tokens


def _estimate_single_model(model: str, input_tokens: int) -> dict:
    """估算单个模型的 MT 消耗。"""

    reference = MODEL_REFERENCE[model]

    estimated_mt = round(
        input_tokens
        / reference["input_tokens"]
        * reference["mt"]
    )

    return {
        "model": model,
        "input_tokens": input_tokens,
        "estimated_mt": estimated_mt,
        "reference_mt": reference["mt"],
        "reference_input_tokens": reference["input_tokens"],
        "estimate_type": "参考估算，非实际扣费",
    }


def estimate_mt_usage(model: str, input_tokens: int) -> dict:
    """
    支持单模型或多模型估算。

    单模型：保持原有返回结构，兼容已有调用代码。
    多模型：返回 results 数组，分别展示每个模型的估算结果。
    """

    input_tokens = _validate_input_tokens(input_tokens)
    models = _extract_supported_models(model)

    results = [
        _estimate_single_model(item, input_tokens)
        for item in models
    ]

    # 单模型时保持旧版返回结构，减少对其他代码的影响
    if len(results) == 1:
        return results[0]

    return {
        "models": models,
        "input_tokens": input_tokens,
        "results": results,
        "estimate_type": "参考估算，非实际扣费",
    }


def check_mt_quota(estimated_mt: int, monthly_mt: int) -> dict:
    """判断参考估算的 MT 消耗是否超过月度额度。"""

    if isinstance(estimated_mt, bool) or not isinstance(estimated_mt, int):
        raise ValueError("estimated_mt 必须是整数。")

    if isinstance(monthly_mt, bool) or not isinstance(monthly_mt, int):
        raise ValueError("monthly_mt 必须是整数。")

    if estimated_mt < 0:
        raise ValueError("estimated_mt 不能小于 0。")

    if monthly_mt <= 0:
        raise ValueError("monthly_mt 必须大于 0。")

    remaining_mt = monthly_mt - estimated_mt

    return {
        "monthly_mt": monthly_mt,
        "estimated_mt": estimated_mt,
        "remaining_mt": remaining_mt,
        "sufficient": remaining_mt >= 0,
        "usage_rate": round(estimated_mt / monthly_mt * 100, 2),
    }


if __name__ == "__main__":
    print("===== 单模型测试 =====")
    print(estimate_mt_usage("DeepSeek-V4-Flash", 40000))

    print("\n===== 多模型测试 =====")
    result = estimate_mt_usage(
        "DeepSeek-V4-Flash,GLM-5.3",
        40000,
    )

    for item in result["results"]:
        print(
            f"{item['model']}："
            f"{item['estimated_mt']:,} MT"
        )
