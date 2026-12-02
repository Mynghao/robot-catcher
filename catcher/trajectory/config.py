"""All trajectory-model constants and hyperparameters (trajectory_model_plan.md sections 1, 4, 5)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrajectoryConfig:
    # Conventions (section 1).
    length_scale: float = 3.0  # s: one constant for all rooms, so gravity keeps one normalized value
    dt: float = 0.01  # observation timestep (s)
    chunk_len: int = 5  # C: time steps per token
    # K: history chunks the model is given at most. With time_frequencies on, set it to the length
    # of a clip and the model sees everything observed so far.
    max_history: int = 10
    min_history: int = 2
    future_chunks: int = 10  # N: chunks to predict
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    ball_radius: float = 0.0  # catcher.ball_sim treats the ball as a point
    obs_noise_std: float = 0.0  # sigma_obs (m); added to history only, on the fly
    # Training on a range of noise sizes, so one model serves a clean tracker and a noisy one: with
    # obs_noise_high > 0 every training window gets its own sigma, drawn evenly in log(sigma) between
    # the two (so as many windows fall between 1 and 2 mm as between 10 and 20), except for
    # obs_noise_clean_share of windows, which stay clean. obs_noise_std then plays no part in training.
    obs_noise_low: float = 0.0
    obs_noise_high: float = 0.0
    obs_noise_clean_share: float = 0.0

    # Wall encoder (section 4.1).
    n_points: int = 4096  # P
    n_patches: int = 64  # M
    patch_size: int = 32  # m
    use_normals: bool = False
    wall_layers: int = 2
    point_hidden: int = 64  # width of the per-point network's first layer; the second is twice it
    # "fps": every patch centre by farthest-point sampling, evenly over space (Stage 1).
    # "density": half that way, half by farthest-point sampling over the most densely scanned
    # points, so closely scanned objects get many small patches. Patches are then scaled to unit
    # size and the encoder is told each patch's radius.
    patch_centers: str = "fps"
    # Sine and cosine features of positions at this many doubling frequencies, for chunk tokens
    # (where each chunk starts and ends) and patch centres. They let attention match a point on
    # the ball's path to nearby surface patches by distance. 0 turns them off (Stage 1).
    position_frequencies: int = 0
    dense_share: float = 0.35  # share of points treated as densely scanned
    # "spacing": for clouds scanned at a set spacing (rooms.py): object_spacing metres between points
    # on objects and shell_spacing on floor, walls and ceiling. Patch centres are then farthest-point
    # samples over the object points and over the shell points apart, with up to object_patch_share
    # of the patches on objects, and patches are scaled and their radius told as with "density".
    object_spacing: float = 0.03
    shell_spacing: float = 0.10
    object_patch_share: float = 0.7
    cloud_jitter: float = 0.0  # m: every cloud point is shifted at random by about this much, anew at each training step
    # Sine and cosine features of each chunk's time relative to now, at this many wavelengths
    # halving from 16 s. They replace the learned embedding of a chunk's slot, so a sequence may
    # be any length: K and N then only bound what is trained on. 0 keeps the slot embedding.
    time_frequencies: int = 0

    # Decoder (sections 4.2-4.5).
    d_model: int = 128
    n_heads: int = 4
    decoder_layers: int = 4  # L
    mlp_ratio: int = 4
    logvar_min: float = -14.0
    logvar_max: float = 2.0
    # Predict a correction to a ballistic extension of the previous chunk (a shift and a change
    # in velocity) in place of the positions themselves. Off for Stage 1 (section 4.5).
    physics_residual: bool = False

    # Training (section 5).
    lr: float = 3e-4
    weight_decay: float = 0.01
    lr_warmup_steps: int = 1000
    lr_floor: float = 0.0  # the cosine decay ends at this share of lr, so a finished run can still be carried on
    mse_warmup_steps: int = 1000
    batch_size: int = 256
    grad_clip: float = 1.0
    # Plain NLL (0) scales the pull on each predicted mean by 1 / sigma^2, so once the model is
    # unsure about something it almost stops trying to get it right. beta-NLL weights each term
    # by sigma^(2 beta), not backpropagated, which restores that pull. 0.5 is the usual choice.
    nll_beta: float = 0.0
    # Departures from the plan's section 5, which keeps future tokens clean and samples t_now first.
    # Fraction of each batch whose future tokens are the model's own rollout rather than the truth.
    # 0 is the plan's pure teacher forcing. Ramps up linearly between the two steps below.
    rollout_fraction: float = 1.0
    rollout_ramp_start: int = 1000
    rollout_ramp_end: int = 5000
    # "balanced": pick the history length first, so every length is equally common.
    # "t_now_first": the plan's section 3, where full histories are about 0.3% of windows.
    history_sampling: str = "balanced"
    # "clip": for clips of different lengths. t_now is anywhere in the clip that leaves a chunk to
    # predict, and the history is everything since the clip began, except for history_crop_share
    # of windows, where it starts later, as if the ball had first been seen in mid-flight.
    history_crop_share: float = 0.25
    # Chunks predicted at the start of training, growing linearly to future_chunks between the two
    # steps below. 0 predicts future_chunks from the first step.
    horizon_start: int = 0
    horizon_ramp_start: int = 5000
    horizon_ramp_end: int = 30000
    # Contact clips are short throws at an object from close by (generate_furnished.sample_clips).
    # Where a dataset has them, every training clip is one until contact_only_steps; their share of
    # a batch then falls to contact_share over contact_ramp_steps and stays there, so what the short
    # clips taught about bounces is kept up while the long ones teach long horizons.
    contact_share: float = 0.0
    contact_only_steps: int = 0
    contact_ramp_steps: int = 0
    # Rooms per training batch; 0 samples throws freely. With many rooms, encoding only a few
    # per step keeps the wall encoder cheap.
    rooms_per_batch: int = 0

    @property
    def num_tokens(self) -> int:
        """Token slots: K history slots, then N - 1 future chunks (the last one is only a target)."""
        return self.max_history + self.future_chunks - 1

    @property
    def token_input_dim(self) -> int:
        """C relative positions, the chunk's first position and its time offset, plus any position features."""
        return 3 * self.chunk_len + 3 + 1 + 2 * self.position_feature_dim + 2 * self.time_frequencies

    @property
    def position_feature_dim(self) -> int:
        """Size of the sine and cosine features for one 3D position."""
        return 3 * 2 * self.position_frequencies

    @property
    def window_steps(self) -> int:
        """Steps in the longest window, (K + N) C: also the plan's trajectory length."""
        return (self.max_history + self.future_chunks) * self.chunk_len
