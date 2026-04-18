from diffusion import DiffusionModule, UNet
from scheduler import DDPMScheduler


UNET_CHANNELS = 128
UNET_CHANNEL_MULTIPLIERS = (1, 2, 2, 2)
UNET_ATTENTION_LEVELS = (1,)
UNET_NUM_RES_BLOCKS = 4
UNET_DROPOUT = 0.1
SCHEDULER_MODE = "linear"


def build_scheduler(num_train_timesteps, beta_1, beta_T):
    return DDPMScheduler(
        num_train_timesteps,
        beta_1=beta_1,
        beta_T=beta_T,
        mode=SCHEDULER_MODE,
    )


def clone_scheduler_for_inference(var_scheduler):
    return build_scheduler(
        var_scheduler.num_train_timesteps,
        beta_1=var_scheduler.betas[0].item(),
        beta_T=var_scheduler.betas[-1].item(),
    )


def build_unet(
    num_train_timesteps,
    image_resolution,
    use_cfg=False,
    cfg_dropout=0.1,
    num_classes=None,
):
    return UNet(
        T=num_train_timesteps,
        image_resolution=image_resolution,
        ch=UNET_CHANNELS,
        ch_mult=UNET_CHANNEL_MULTIPLIERS,
        attn=UNET_ATTENTION_LEVELS,
        num_res_blocks=UNET_NUM_RES_BLOCKS,
        dropout=UNET_DROPOUT,
        use_cfg=use_cfg,
        cfg_dropout=cfg_dropout,
        num_classes=num_classes,
    )


def build_diffusion_model(
    num_train_timesteps,
    beta_1,
    beta_T,
    image_resolution,
    use_cfg=False,
    cfg_dropout=0.1,
    num_classes=None,
):
    scheduler = build_scheduler(num_train_timesteps, beta_1, beta_T)
    network = build_unet(
        num_train_timesteps=num_train_timesteps,
        image_resolution=image_resolution,
        use_cfg=use_cfg,
        cfg_dropout=cfg_dropout,
        num_classes=num_classes,
    )
    return DiffusionModule(network, scheduler)
