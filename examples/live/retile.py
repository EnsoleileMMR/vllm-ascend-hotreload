"""Use only at qwen4.hc_combine_final with an audited Worker installation."""


def build():
    from vllm_ascend_hotreload.triton_live import prepare

    return prepare("qwen4.hc_combine_final", "tile256")
