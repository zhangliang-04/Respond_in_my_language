from . import huggingface
MODEL_REGISTRY = {'hf-auto': huggingface.AutoCausalLM}
def get_model(model_name):
    return MODEL_REGISTRY[model_name]
