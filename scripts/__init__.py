from src.diffusion import build_diffusion
from src.flow_matching import build_flow_matching


def build_algorithm(config, device):
    names = [name for name in ("diffusion", "flow_matching") if name in config]
    if len(names) != 1:
        raise ValueError("YAML must contain exactly one diffusion or flow_matching section")
    name = names[0]
    algorithm = (build_diffusion(config).to(device) if name == "diffusion"
                 else build_flow_matching(config))
    return name, algorithm
