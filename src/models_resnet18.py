"""Modified ResNet-18 models for 14-channel raster patch classification."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * self.expansion),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet18BinaryClassifier(nn.Module):
    """ResNet-18 binary classifier with 14-channel small-patch stem."""

    def __init__(
        self,
        in_channels: int = 14,
        dropout: float = 0.4,
        small_patch_stem: bool = True,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        if small_patch_stem:
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(512, 1))
        self._initialize_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x).squeeze(1)


class ResNet18Encoder(nn.Module):
    """ResNet-18 encoder that returns spatial feature maps before pooling."""

    def __init__(
        self,
        in_channels: int = 14,
        small_patch_stem: bool = True,
    ) -> None:
        super().__init__()
        self.in_planes = 64
        if small_patch_stem:
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self._initialize_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


def create_resnet18_binary_classifier(
    in_channels: int = 14,
    dropout: float = 0.4,
    small_patch_stem: bool = True,
    pretrained: bool = False,
) -> nn.Module:
    """Create a from-scratch modified ResNet-18 binary classifier."""

    if pretrained:
        raise ValueError("This baseline does not support pretrained weights.")
    return ResNet18BinaryClassifier(
        in_channels=in_channels,
        dropout=dropout,
        small_patch_stem=small_patch_stem,
    )


def create_resnet18_encoder_for_ssl(
    in_channels: int = 14,
    small_patch_stem: bool = True,
    pretrained: bool = False,
    return_feature_map: bool = True,
) -> nn.Module:
    """Create a from-scratch ResNet-18 encoder for SSL reconstruction."""

    if pretrained:
        raise ValueError("SSL masked reconstruction pretraining starts from scratch.")
    if not return_feature_map:
        raise ValueError("Masked reconstruction requires spatial feature maps.")
    return ResNet18Encoder(in_channels=in_channels, small_patch_stem=small_patch_stem)


def create_resnet18_encoder_for_contrastive(
    in_channels: int = 14,
    small_patch_stem: bool = True,
    pretrained: bool = False,
    projection_dim: int = 128,
) -> nn.Module:
    """Create a from-scratch ResNet-18 encoder for contrastive SSL."""

    if pretrained:
        raise ValueError("Contrastive SSL pretraining starts from scratch.")
    _ = projection_dim
    return ResNet18Encoder(in_channels=in_channels, small_patch_stem=small_patch_stem)


def create_resnet18_encoder_for_jigsaw(
    in_channels: int = 14,
    small_patch_stem: bool = True,
    pretrained: bool = False,
) -> nn.Module:
    """Create a from-scratch ResNet-18 encoder for Jigsaw SSL."""

    if pretrained:
        raise ValueError("Jigsaw SSL pretraining starts from scratch.")
    return ResNet18Encoder(in_channels=in_channels, small_patch_stem=small_patch_stem)


def create_resnet18_encoder_for_rotation(
    in_channels: int = 14,
    small_patch_stem: bool = True,
    pretrained: bool = False,
) -> nn.Module:
    """Create a from-scratch ResNet-18 encoder for rotation SSL."""

    if pretrained:
        raise ValueError("Rotation SSL pretraining starts from scratch.")
    return ResNet18Encoder(in_channels=in_channels, small_patch_stem=small_patch_stem)


def load_ssl_encoder_weights_into_classifier(
    classifier_model: nn.Module,
    encoder_checkpoint_path: str | Path,
    strict_encoder: bool = True,
) -> dict[str, object]:
    """Load SSL-pretrained encoder weights into a binary classifier backbone.

    Decoder and classifier-head weights are intentionally ignored. The classifier
    architecture must expose the same backbone keys as ``ResNet18Encoder``:
    conv1, bn1, layer1, layer2, layer3, and layer4.
    """

    checkpoint = torch.load(Path(encoder_checkpoint_path).resolve(), map_location="cpu")
    if "encoder_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint {encoder_checkpoint_path} does not contain "
            "'encoder_state_dict'."
        )

    encoder_state = checkpoint["encoder_state_dict"]
    classifier_state = classifier_model.state_dict()
    loadable_state = {}
    skipped_keys = []
    for key, value in encoder_state.items():
        if key in classifier_state and classifier_state[key].shape == value.shape:
            loadable_state[key] = value
        else:
            skipped_keys.append(key)

    load_result = classifier_model.load_state_dict(loadable_state, strict=False)
    loaded_keys = sorted(loadable_state)
    missing_keys = sorted(load_result.missing_keys)
    unexpected_keys = sorted(load_result.unexpected_keys + skipped_keys)

    expected_head_missing = [key for key in missing_keys if key.startswith("fc.")]
    backbone_missing = [key for key in missing_keys if not key.startswith("fc.")]
    if strict_encoder and backbone_missing:
        raise RuntimeError(
            "SSL encoder loading failed: backbone keys are missing from the "
            f"classifier load result: {backbone_missing[:20]}"
        )
    if strict_encoder and len(loaded_keys) < max(1, int(0.9 * len(encoder_state))):
        raise RuntimeError(
            "SSL encoder loading failed: too few encoder keys loaded "
            f"({len(loaded_keys)} of {len(encoder_state)})."
        )

    print(f"Loaded SSL encoder keys: {len(loaded_keys)}")
    print(f"Missing keys after load: {len(missing_keys)}")
    print(f"Unexpected/skipped keys: {len(unexpected_keys)}")
    if expected_head_missing:
        print(f"Expected classifier-head missing keys: {expected_head_missing}")
    if unexpected_keys:
        print(f"Unexpected/skipped key examples: {unexpected_keys[:10]}")

    return {
        "loaded_keys": loaded_keys,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_config": checkpoint.get("config", {}),
        "checkpoint_channel_means": checkpoint.get("channel_means"),
        "checkpoint_channel_stds": checkpoint.get("channel_stds"),
    }


class DualViewResNet18Encoder(nn.Module):
    """Small-input ResNet-18 encoder that returns a fixed feature vector."""

    feature_dim = 512

    def __init__(
        self,
        in_channels: int = 15,
        small_input_stem: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.small_input_stem = bool(small_input_stem)
        self.in_planes = 64
        if self.small_input_stem:
            self.conv1 = nn.Conv2d(
                self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.maxpool = nn.Identity()
        else:
            self.conv1 = nn.Conv2d(
                self.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self._initialize_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes * BasicBlock.expansion
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_multiscale(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        layer1 = self.layer1(x)
        x = layer1
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return layer1, x

    def forward_spatial(self, x):
        _, x = self.forward_multiscale(x)
        return x

    def forward(self, x):
        x = self.forward_spatial(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class DualViewResNet18Classifier(nn.Module):
    """Parallel local-global dual-view ResNet-18 binary classifier."""

    def __init__(
        self,
        in_channels: int = 15,
        num_classes: int = 1,
        shared_encoder: bool = True,
        fusion_mode: str = "fixed_alpha",
        alpha: float = 0.2,
        small_input_stem: bool = True,
        dropout: float = 0.0,
        return_features: bool = False,
    ) -> None:
        super().__init__()
        if num_classes != 1:
            raise ValueError("DualViewResNet18Classifier currently supports num_classes=1.")
        if fusion_mode not in {"fixed_alpha", "learnable_scalar"}:
            raise ValueError(
                "fusion_mode must be one of {'fixed_alpha', 'learnable_scalar'}."
            )
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must be between 0 and 1.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.shared_encoder = bool(shared_encoder)
        self.fusion_mode = fusion_mode
        self.return_features = bool(return_features)
        self.feature_dim = DualViewResNet18Encoder.feature_dim

        if self.shared_encoder:
            self.encoder = DualViewResNet18Encoder(
                in_channels=self.in_channels,
                small_input_stem=small_input_stem,
            )
        else:
            self.local_encoder = DualViewResNet18Encoder(
                in_channels=self.in_channels,
                small_input_stem=small_input_stem,
            )
            self.global_encoder = DualViewResNet18Encoder(
                in_channels=self.in_channels,
                small_input_stem=small_input_stem,
            )

        # Keep the Linear layers at index 0 so frozen-head optimizer contracts
        # remain identical with and without dropout.
        self.local_feature_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.global_feature_dropout = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.local_head = nn.Sequential(nn.Linear(self.feature_dim, 1))
        self.global_correction_head = nn.Sequential(nn.Linear(self.feature_dim, 1))
        self._initialize_heads()

        if self.fusion_mode == "fixed_alpha":
            self.register_buffer("alpha_buffer", torch.tensor(float(alpha), dtype=torch.float32))
            self.raw_alpha = None
        else:
            raw_alpha = math.log(float(alpha) / (1.0 - float(alpha)))
            self.raw_alpha = nn.Parameter(torch.tensor(raw_alpha, dtype=torch.float32))

    def _initialize_heads(self) -> None:
        for module in [self.local_head, self.global_correction_head]:
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, mean=0.0, std=0.01)
                    nn.init.zeros_(layer.bias)

    def _encode_local(self, x):
        if self.shared_encoder:
            return self.encoder(x)
        return self.local_encoder(x)

    def _encode_global(self, x):
        if self.shared_encoder:
            return self.encoder(x)
        return self.global_encoder(x)

    def alpha_value(self):
        if self.fusion_mode == "fixed_alpha":
            return self.alpha_buffer
        return torch.sigmoid(self.raw_alpha)

    def forward(self, local, global_x):
        local_feature = self._encode_local(local)
        global_feature = self._encode_global(global_x)
        local_logit = self.local_head(self.local_feature_dropout(local_feature)).squeeze(1)
        global_correction = self.global_correction_head(
            self.global_feature_dropout(global_feature)
        ).squeeze(1)
        alpha = self.alpha_value().to(device=local_logit.device, dtype=local_logit.dtype)
        logit = local_logit + alpha * global_correction
        output = {
            "logit": logit,
            "local_logit": local_logit,
            "global_correction": global_correction,
            "alpha": alpha,
        }
        if self.return_features:
            output["local_feature"] = local_feature
            output["global_feature"] = global_feature
        return output


def create_dual_view_resnet18_encoder(
    in_channels: int = 15,
    small_input_stem: bool = True,
    pretrained: bool = False,
) -> nn.Module:
    """Create a dual-view-compatible ResNet-18 encoder."""

    if pretrained:
        raise ValueError("Dual-view encoder pretraining is configured externally.")
    return DualViewResNet18Encoder(
        in_channels=in_channels,
        small_input_stem=small_input_stem,
    )


def create_dual_view_resnet18_classifier(
    in_channels: int = 15,
    num_classes: int = 1,
    shared_encoder: bool = True,
    fusion_mode: str = "fixed_alpha",
    alpha: float = 0.2,
    small_input_stem: bool = True,
    dropout: float = 0.0,
    return_features: bool = False,
) -> nn.Module:
    """Create the R3 local-global dual-view ResNet-18 classifier."""

    return DualViewResNet18Classifier(
        in_channels=in_channels,
        num_classes=num_classes,
        shared_encoder=shared_encoder,
        fusion_mode=fusion_mode,
        alpha=alpha,
        small_input_stem=small_input_stem,
        dropout=dropout,
        return_features=return_features,
    )


def _extract_encoder_state_dict(checkpoint_or_state: object) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint_or_state, dict):
        raise TypeError("Checkpoint must be a dictionary or raw state dict.")
    for key in ["encoder_state_dict", "model_state_dict", "state_dict"]:
        value = checkpoint_or_state.get(key)
        if isinstance(value, dict):
            return value
    if all(torch.is_tensor(value) for value in checkpoint_or_state.values()):
        return checkpoint_or_state
    raise KeyError(
        "Could not find encoder_state_dict, model_state_dict, state_dict, or raw tensor state dict."
    )


def _strip_known_prefixes(key: str) -> str:
    prefixes = [
        "module.",
        "model.",
        "encoder.",
        "backbone.",
        "local_encoder.",
        "global_encoder.",
    ]
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def adapt_first_conv_for_mask_channel(
    checkpoint_weight: torch.Tensor,
    target_shape: torch.Size | tuple[int, ...],
    mask_channel_init: str = "zeros",
) -> tuple[torch.Tensor | None, bool]:
    """Adapt factor-only first convolution weights to a factor+mask model."""

    target_shape = tuple(target_shape)
    if tuple(checkpoint_weight.shape) == target_shape:
        return checkpoint_weight, False
    if (
        checkpoint_weight.ndim == 4
        and len(target_shape) == 4
        and checkpoint_weight.shape[0] == target_shape[0]
        and checkpoint_weight.shape[2:] == target_shape[2:]
        and target_shape[1] == checkpoint_weight.shape[1] + 1
    ):
        adapted = checkpoint_weight.new_zeros(target_shape)
        factor_channels = int(checkpoint_weight.shape[1])
        adapted[:, :factor_channels, :, :] = checkpoint_weight
        if mask_channel_init == "mean":
            adapted[:, factor_channels : factor_channels + 1, :, :] = checkpoint_weight.mean(dim=1, keepdim=True)
        elif mask_channel_init != "zeros":
            raise ValueError("mask_channel_init must be 'zeros' or 'mean'.")
        return adapted, True
    return None, False


def _target_encoders_for_dual_view_model(model: nn.Module) -> list[tuple[str, nn.Module]]:
    if hasattr(model, "encoder"):
        return [("encoder", model.encoder)]
    encoders = []
    if hasattr(model, "local_encoder"):
        encoders.append(("local_encoder", model.local_encoder))
    if hasattr(model, "global_encoder"):
        encoders.append(("global_encoder", model.global_encoder))
    if not encoders:
        raise AttributeError("Dual-view model does not expose encoder modules.")
    return encoders


def load_ssl_encoder_into_dual_view_model(
    dual_view_model: nn.Module,
    encoder_checkpoint_path: str | Path,
    strict_encoder: bool = True,
    mask_channel_init: str = "zeros",
) -> dict[str, object]:
    """Safely load SSL encoder weights into a dual-view model encoder."""

    checkpoint = torch.load(Path(encoder_checkpoint_path).resolve(), map_location="cpu")
    raw_state = _extract_encoder_state_dict(checkpoint)
    normalized_state = {
        _strip_known_prefixes(key): value
        for key, value in raw_state.items()
        if torch.is_tensor(value)
    }

    reports = {}
    total_loaded = 0
    all_missing: list[str] = []
    all_unexpected: list[str] = []
    all_skipped: list[str] = []
    conv1_adapted_any = False
    for encoder_name, encoder in _target_encoders_for_dual_view_model(dual_view_model):
        target_state = encoder.state_dict()
        loadable_state = {}
        skipped_shape_mismatch = []
        unexpected_keys = []
        conv1_adapted = False
        for key, value in normalized_state.items():
            if key not in target_state:
                unexpected_keys.append(key)
                continue
            if target_state[key].shape == value.shape:
                loadable_state[key] = value
                continue
            if key == "conv1.weight":
                adapted, adapted_flag = adapt_first_conv_for_mask_channel(
                    value,
                    target_state[key].shape,
                    mask_channel_init=mask_channel_init,
                )
                if adapted is not None:
                    loadable_state[key] = adapted
                    conv1_adapted = adapted_flag
                    continue
            skipped_shape_mismatch.append(
                {
                    "key": key,
                    "checkpoint_shape": tuple(value.shape),
                    "model_shape": tuple(target_state[key].shape),
                }
            )

        load_result = encoder.load_state_dict(loadable_state, strict=False)
        loaded_keys = sorted(loadable_state)
        missing_keys = sorted(load_result.missing_keys)
        if strict_encoder and missing_keys:
            raise RuntimeError(
                f"SSL encoder loading failed for {encoder_name}: missing keys "
                f"{missing_keys[:20]}"
            )
        if strict_encoder and skipped_shape_mismatch:
            raise RuntimeError(
                f"SSL encoder loading failed for {encoder_name}: shape mismatches "
                f"{skipped_shape_mismatch[:5]}"
            )
        reports[encoder_name] = {
            "loaded_keys": len(loaded_keys),
            "missing_keys": missing_keys,
            "unexpected_keys": sorted(unexpected_keys),
            "skipped_shape_mismatch": skipped_shape_mismatch,
            "conv1_adapted": bool(conv1_adapted),
        }
        total_loaded += len(loaded_keys)
        all_missing.extend(f"{encoder_name}.{key}" for key in missing_keys)
        all_unexpected.extend(sorted(unexpected_keys))
        all_skipped.extend(
            f"{encoder_name}.{item['key']}" for item in skipped_shape_mismatch
        )
        conv1_adapted_any = conv1_adapted_any or bool(conv1_adapted)

    report = {
        "loaded_keys": int(total_loaded),
        "missing_keys": sorted(all_missing),
        "unexpected_keys": sorted(set(all_unexpected)),
        "skipped_shape_mismatch": all_skipped,
        "conv1_adapted": bool(conv1_adapted_any),
        "per_encoder": reports,
        "checkpoint_epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "checkpoint_val_loss": checkpoint.get("val_loss") if isinstance(checkpoint, dict) else None,
    }
    print(f"Dual-view SSL encoder loaded keys: {report['loaded_keys']}")
    print(f"Missing keys: {len(report['missing_keys'])}")
    print(f"Unexpected keys: {len(report['unexpected_keys'])}")
    print(f"Skipped shape mismatches: {len(report['skipped_shape_mismatch'])}")
    print(f"First convolution adapted for mask channel: {report['conv1_adapted']}")
    return report
