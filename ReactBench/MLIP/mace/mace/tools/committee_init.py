from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import torch

from mace.mace_module import PotentialModule
from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock


PathLike = Union[str, Path]
DeviceKey = Tuple[str, Optional[int]]
BACKBONE_MODULE_NAMES = (
    "node_embedding",
    "radial_embedding",
    "interactions",
    "products",
)
COMMITTEE_READOUT_INIT_DEFAULT = "default"
COMMITTEE_READOUT_INIT_COPY_ORIGINAL_NOISE = "copy_original_noise"
COMMITTEE_READOUT_INIT_CHOICES = (
    COMMITTEE_READOUT_INIT_DEFAULT,
    COMMITTEE_READOUT_INIT_COPY_ORIGINAL_NOISE,
)


def load_source_potential(
    checkpoint_path: PathLike,
    map_location: Union[str, torch.device] = "cpu",
) -> torch.nn.Module:
    """Load the fine-tuned MACE potential stored inside a Lightning checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    module = PotentialModule.load_from_checkpoint(
        str(checkpoint_path),
        map_location=map_location,
    )
    return module.potential.eval()


def set_module_requires_grad(
    module: torch.nn.Module,
    requires_grad: bool,
) -> torch.nn.Module:
    for parameter in module.parameters():
        parameter.requires_grad = requires_grad
    return module


def freeze_module(module: torch.nn.Module) -> torch.nn.Module:
    return set_module_requires_grad(module, False)


def unfreeze_module(module: torch.nn.Module) -> torch.nn.Module:
    return set_module_requires_grad(module, True)


def iter_model_modules(
    model: torch.nn.Module,
    module_names: Iterable[str],
) -> Iterable[torch.nn.Module]:
    for module_name in module_names:
        module = getattr(model, module_name, None)
        if isinstance(module, torch.nn.Module):
            yield module


def freeze_backbone(model: torch.nn.Module) -> torch.nn.Module:
    for module in iter_model_modules(model, BACKBONE_MODULE_NAMES):
        freeze_module(module)
    return model


def freeze_original_readouts(model: torch.nn.Module) -> torch.nn.Module:
    return freeze_module(model.readouts)


def freeze_source_model_for_committee(model: torch.nn.Module) -> torch.nn.Module:
    freeze_backbone(model)
    freeze_original_readouts(model)
    return model


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def device_key(device: Union[str, torch.device]) -> DeviceKey:
    device = torch.device(device)
    return device.type, device.index


def get_seeded_generator(
    generators_by_device: Dict[DeviceKey, torch.Generator],
    seed: int,
    device: Union[str, torch.device],
) -> torch.Generator:
    device = torch.device(device)
    key = device_key(device)
    generator = generators_by_device.get(key)
    if generator is None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        generators_by_device[key] = generator
    return generator


def module_cuda_device_indices(module: torch.nn.Module) -> Tuple[int, ...]:
    return tuple(
        sorted(
            {
                parameter.device.index
                if parameter.device.index is not None
                else torch.cuda.current_device()
                for parameter in module.parameters()
                if parameter.device.type == "cuda"
            }
        )
    )


def module_floating_dtype(module: torch.nn.Module) -> Optional[torch.dtype]:
    for parameter in module.parameters():
        if parameter.is_floating_point():
            return parameter.dtype
    return None


def module_device(module: torch.nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    return torch.device("cpu")


def move_module_like(
    module: torch.nn.Module,
    source_module: torch.nn.Module,
) -> torch.nn.Module:
    dtype = module_floating_dtype(source_module)
    device = module_device(source_module)
    if dtype is None:
        return module.to(device=device)
    return module.to(device=device, dtype=dtype)


def default_gate_from_readout(readout: NonLinearReadoutBlock):
    acts = getattr(readout.non_linearity, "acts", [])
    if not acts or not hasattr(acts[0], "f"):
        raise ValueError("cannot infer nonlinear readout activation")
    return acts[0].f


def reset_copied_module_parameters(module: torch.nn.Module) -> torch.nn.Module:
    reset_any = False
    for parameter in module.parameters():
        parameter.requires_grad = True

    for submodule in module.modules():
        reset_parameters = getattr(submodule, "reset_parameters", None)
        if callable(reset_parameters):
            reset_parameters()
            reset_any = True

    if not reset_any:
        for parameter in module.parameters():
            if parameter.numel() == 0 or not parameter.is_floating_point():
                continue
            with torch.no_grad():
                torch.nn.init.normal_(parameter)
    return module


def rebuild_readout_with_default_initialization(
    source_readout: torch.nn.Module,
) -> torch.nn.Module:
    if isinstance(source_readout, LinearReadoutBlock):
        readout = LinearReadoutBlock(
            irreps_in=source_readout.linear.irreps_in,
            irrep_out=source_readout.linear.irreps_out,
        )
    elif isinstance(source_readout, NonLinearReadoutBlock):
        readout = NonLinearReadoutBlock(
            irreps_in=source_readout.linear_1.irreps_in,
            MLP_irreps=source_readout.hidden_irreps,
            gate=default_gate_from_readout(source_readout),
            irrep_out=source_readout.linear_2.irreps_out,
        )
    else:
        readout = deepcopy(source_readout)
        reset_copied_module_parameters(readout)

    readout.train(source_readout.training)
    move_module_like(readout, source_readout)
    unfreeze_module(readout)
    return readout


def create_default_initialized_readout_stack(
    source_readouts: torch.nn.ModuleList,
    seed: Optional[int] = None,
) -> torch.nn.ModuleList:
    cuda_devices = module_cuda_device_indices(source_readouts)
    source_dtype = module_floating_dtype(source_readouts)
    original_dtype = torch.get_default_dtype()

    with torch.random.fork_rng(devices=list(cuda_devices), enabled=seed is not None):
        if seed is not None:
            torch.manual_seed(seed)
        if source_dtype is not None:
            torch.set_default_dtype(source_dtype)
        try:
            return torch.nn.ModuleList(
                rebuild_readout_with_default_initialization(source_readout)
                for source_readout in source_readouts
            )
        finally:
            torch.set_default_dtype(original_dtype)


def randomize_module_parameters(
    module: torch.nn.Module,
    seed: Optional[int] = None,
    generators_by_device: Optional[Dict[DeviceKey, torch.Generator]] = None,
    init_std: float = 1.0,
) -> torch.nn.Module:
    if seed is not None and generators_by_device is None:
        generators_by_device = {}

    for parameter in module.parameters():
        parameter.requires_grad = True
        if parameter.numel() == 0 or not parameter.is_floating_point():
            continue
        generator = None
        if seed is not None:
            generator = get_seeded_generator(
                generators_by_device,
                seed,
                parameter.device,
            )
        with torch.no_grad():
            torch.nn.init.normal_(
                parameter,
                mean=0.0,
                std=init_std,
                generator=generator,
            )
    return module


def add_parameter_noise(
    module: torch.nn.Module,
    seed: Optional[int] = None,
    generators_by_device: Optional[Dict[DeviceKey, torch.Generator]] = None,
    noise_std: float = 1.0e-3,
) -> torch.nn.Module:
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    if seed is not None and generators_by_device is None:
        generators_by_device = {}

    for parameter in module.parameters():
        parameter.requires_grad = True
        if (
            parameter.numel() == 0
            or not parameter.is_floating_point()
            or noise_std == 0.0
        ):
            continue
        generator = None
        if seed is not None:
            generator = get_seeded_generator(
                generators_by_device,
                seed,
                parameter.device,
            )
        with torch.no_grad():
            noise = torch.randn(
                tuple(parameter.shape),
                device=parameter.device,
                dtype=parameter.dtype,
                generator=generator,
            )
            parameter.add_(noise * noise_std)
    return module


def create_noisy_copied_readout_stack(
    source_readouts: torch.nn.ModuleList,
    seed: Optional[int] = None,
    generators_by_device: Optional[Dict[DeviceKey, torch.Generator]] = None,
    noise_std: float = 1.0e-3,
) -> torch.nn.ModuleList:
    readout_stack = torch.nn.ModuleList(deepcopy(list(source_readouts)))
    move_module_like(readout_stack, source_readouts)
    add_parameter_noise(
        readout_stack,
        seed=seed,
        generators_by_device=generators_by_device,
        noise_std=noise_std,
    )
    return readout_stack


def create_readout_stack(
    source_readouts: torch.nn.ModuleList,
    seed: Optional[int] = None,
    generators_by_device: Optional[Dict[DeviceKey, torch.Generator]] = None,
    init_std: Optional[float] = None,
    init_strategy: str = COMMITTEE_READOUT_INIT_DEFAULT,
    noise_std: float = 1.0e-3,
) -> torch.nn.ModuleList:
    if init_strategy == COMMITTEE_READOUT_INIT_COPY_ORIGINAL_NOISE:
        if init_std is not None:
            raise ValueError(
                "committee_init_std cannot be used with copy_original_noise"
            )
        return create_noisy_copied_readout_stack(
            source_readouts,
            seed=seed,
            generators_by_device=generators_by_device,
            noise_std=noise_std,
        )
    if init_strategy != COMMITTEE_READOUT_INIT_DEFAULT:
        raise ValueError(
            "init_strategy must be one of "
            f"{', '.join(COMMITTEE_READOUT_INIT_CHOICES)}"
        )

    if init_std is None:
        return create_default_initialized_readout_stack(
            source_readouts,
            seed=seed,
        )

    readout_stack = torch.nn.ModuleList(deepcopy(list(source_readouts)))
    randomize_module_parameters(
        readout_stack,
        seed=seed,
        generators_by_device=generators_by_device,
        init_std=init_std,
    )
    return readout_stack


def create_committee_readouts(
    source_readouts: torch.nn.ModuleList,
    committee_size: int,
    seed: Optional[int] = None,
    init_std: Optional[float] = None,
    init_strategy: str = COMMITTEE_READOUT_INIT_DEFAULT,
    noise_std: float = 1.0e-3,
) -> torch.nn.ModuleList:
    if committee_size <= 0:
        raise ValueError("committee_size must be positive")

    return torch.nn.ModuleList(
        create_readout_stack(
            source_readouts,
            seed=None if seed is None else seed + committee_index,
            generators_by_device=None,
            init_std=init_std,
            init_strategy=init_strategy,
            noise_std=noise_std,
        )
        for committee_index in range(committee_size)
    )


def attach_committee_readouts(
    model: torch.nn.Module,
    committee_size: int,
    seed: Optional[int] = None,
    init_std: Optional[float] = None,
    init_strategy: str = COMMITTEE_READOUT_INIT_DEFAULT,
    noise_std: float = 1.0e-3,
) -> torch.nn.Module:
    freeze_module(model)
    model.committee_readouts = create_committee_readouts(
        model.readouts,
        committee_size=committee_size,
        seed=seed,
        init_std=init_std,
        init_strategy=init_strategy,
        noise_std=noise_std,
    )
    return model


def unfreeze_backbone_for_committee(model: torch.nn.Module) -> torch.nn.Module:
    for module in iter_model_modules(model, BACKBONE_MODULE_NAMES):
        unfreeze_module(module)
    freeze_original_readouts(model)
    committee_readouts = getattr(model, "committee_readouts", None)
    if isinstance(committee_readouts, torch.nn.Module):
        unfreeze_module(committee_readouts)
    return model
