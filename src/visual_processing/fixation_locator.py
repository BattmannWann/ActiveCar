import cv2
import numpy as np 
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple


"""
This file contains an abstract class for creating a saliency engine and accompanying implementations.
"""


# =====================================================================
# MODULE CONSTANTS (No magic numbers in algorithm logic)
# =====================================================================

# Numerical stability
EPS = 1e-8                              # Tiny value added inside log() and denominators to prevent log(0) or division by zero
                                        # without noticeably distorting float32 values in [0, 1].

MIN_DENOMINATOR = 1e-3                  # Prevents division by near-zero values (e.g., parallel Hough line slopes or zero max speed)
                                        # from producing huge spikes or NaNs.

MIN_FLOW_MAGNITUDE = 1e-6               # If the car is completely stationary, Farneback flow is all near-zero floating-point noise.
                                        # Treating magnitudes below 1e-6 as "no motion" avoids amplifying compression artefacts to 1.0.


# Default frame & fallback geometry
DEFAULT_FRAME_WIDTH = 640               # Matches the lowest windowed resolution supported by Assetto Corsa and config_test.yaml
DEFAULT_FRAME_HEIGHT = 480              # for low-latency visual capture (i.e., the DirectWindowGrabber).

DEFAULT_FALLBACK_RATIO_X = 0.50         # Horizontal centre of the frame (50% across). Chosen over 0.60 or 0.02 because a monocular
                                        # camera mounted along the car's centreline puts the straight-ahead path at x = 0.50;
                                        # 0.60 would bias the agent off-centre to the right, and 0.02 would look at the far-left edge.

DEFAULT_FALLBACK_RATIO_Y = 0.42         # Slightly above the vertical midpoint (0.50). Because the top of the frame is sky and the
                                        # lower ~35-45% is cockpit/bonnet, the vanishing point and forward road corridor typically
                                        # sit around 40-45% down from the top edge.

DEFAULT_GAUSSIAN_SIGMA = 24.0           # Pixel spread of synthetic single-peak heatmaps on a 640x480 frame (~5% of frame height).
                                        # Wide enough to be clearly visible in TensorBoard previews while staying well inside the
                                        # 96x96 foveal crop box.


# Spectral Residual (Hou & Zhang, CVPR 2007)
SR_DEFAULT_PROC_DIM = (128, 128)        # Standard downscaled canvas from Hou & Zhang (2007): large enough to preserve major road/edge
                                        # structure while keeping 2D FFT cheap (~<1 ms) inside a 25 Hz control loop.

SR_LOG_AMP_KERNEL = (3, 3)              # Standard 3x3 local averaging filter from Hou & Zhang (2007) to approximate the
                                        # expected log-amplitude spectrum before subtracting it to isolate statistical anomalies.

SR_SMOOTH_KERNEL = (9, 9)               # Spatial Gaussian smoothing after inverse FFT to turn noisy pixel spikes into smooth blobs
SR_SMOOTH_SIGMA = 2.5                   # resembling foveal acuity spread (Hou & Zhang, 2007). A 9x9 kernel covers +/- 3 sigma (7.5 px).


# Driving-Assisted Spectral Residual (DASRSE) frustum prior
DASRSE_COCKPIT_CUTOFF_RATIO = 0.65      # Vertical split where the bottom 35% of the frame (steering wheel / dashboard / hands) starts
                                        # being attenuated, mirroring expert pre-attentive clutter suppression (Pammer et al., 2018).

DASRSE_MASK_SOFTNESS = 0.08             # Logistic sigmoid temperature (~8% of frame height transition band). A hard 0/1 step injects
                                        # sharp artificial edges into the FFT; 0.08 gives a smooth roll-off without leaking wheel texture.

DASRSE_SKY_CUTOFF_RATIO = 0.15          # Top 15% of the frame is usually empty sky, clouds, or overhead gantries rather than road,
                                        # which would otherwise attract bottom-up frequency anomalies.

DASRSE_SKY_SOFTNESS = 0.05              # Slightly sharper transition than the cockpit mask because the sky-to-horizon/tree boundary
                                        # is cleaner and higher-contrast.


# Static Look-Ahead Engine (Tier 1; Mourant & Rockwell, 1972)
STATIC_FIXATION_RATIO_X = 0.50          # Straight-ahead centreline so the baseline has no left/right turn bias.

STATIC_FIXATION_RATIO_Y = 0.42          # Targets roughly 10m ahead of the nose on Barcelona GP, reflecting that experienced drivers
                                        # fixate further down the road corridor rather than near the bonnet (Mourant & Rockwell, 1972).


# Kinematic Gaze Coupling (Tier 1; Land & Lee, 1994)
KINEMATIC_BASE_RATIO_X = 0.50           # Neutral horizontal anchor when steering angle is zero.

KINEMATIC_BASE_RATIO_Y = 0.46           # When driving straight at low speed, looks slightly lower (0.46) than at top speed so the
                                        # near-field track edges stay visible during launch and slow hairpins.

KINEMATIC_STEER_GAIN_X = 0.22           # At full steering lock (+/- 1.0), shifts gaze by +/- 22% of frame width (x = 0.28 or 0.72),
                                        # approximating curve tangent-point anticipation (Land & Lee, 1994).

KINEMATIC_SPEED_GAIN_Y = 0.10           # At top speed, lifts gaze upward by 10% of frame height (from 0.46 to 0.36) toward the horizon
                                        # so the agent looks further down the straight as velocity rises (Mourant & Rockwell, 1972).

KINEMATIC_MAX_SPEED_MS = 65.0           # Approximate top speed of the Dallara F317 (~234 km/h) used to normalize speed into [0, 1].

KINEMATIC_MIN_RATIO_X = 0.12            # Keeps the centre of the 96x96 crop away from the extreme 12% left/right edges so most of
KINEMATIC_MAX_RATIO_X = 0.88            # the foveal patch stays inside the 640x480 frame (96/2 = 48 px = 7.5% of 640 px).

KINEMATIC_MIN_RATIO_Y = 0.25            # Prevents gaze from drifting up into the sky (<25%) 
KINEMATIC_MAX_RATIO_Y = 0.52            # or down into the cockpit/nose (>52%).

KINEMATIC_EMA_ALPHA = 0.35              # Exponential moving average weight on the new target (35% new, 65% previous). Smooths out
                                        # jittery early SAC steering commands while reacting within ~2-3 visual ticks (~200-300 ms),
                                        # broadly consistent with sub-500 ms dynamic fixation shifts (Fosco et al., 2020).


# Telemetry Oracle Gaze Engine (Tier 1 diagnostic ceiling; Remonda et al., 2024)
ORACLE_BASE_RATIO_X = 0.50              # Straight-ahead horizontal anchor when lateral and heading errors are zero.

ORACLE_BASE_RATIO_Y = 0.40              # Slightly higher vertical anchor (0.40) to look ahead down the upcoming corner entry.

ORACLE_LATERAL_GAIN_X = 0.04            # Maps metres of lateral offset to a small horizontal gaze shift (e.g., 5 m off-line -> +0.20).

ORACLE_HEADING_GAIN_X = 0.35            # Maps heading error (radians) to horizontal shift (e.g., 0.5 rad ~ 29 deg -> +0.175).

ORACLE_MIN_RATIO_X = 0.10               # Leaves a 10% border margin so the 96x96 patch does not collapse against the frame edge.
ORACLE_MAX_RATIO_X = 0.90               # ^^^

ORACLE_EMA_ALPHA = 0.35                 # Matches KinematicGazeEngine so gaze-smoothing lag is identical across Tier 1 comparisons.


# Road Corridor & Vanishing Point Engine (Tier 2: HSV + Canny/Hough; Wechsler, 1990)
ROAD_PROC_DIM = (160, 120)              # 1/4 scale of 640x480. Keeps exact 4:3 aspect ratio so edge slopes aren't distorted while
                                        # cutting pixel count by 16x for fast Canny/Hough execution.

ROAD_SKY_CUTOFF_RATIO = 0.20            # Crops out sky (top 20%) and cockpit/front tyres (bottom 42%) before thresholding so asphalt
ROAD_COCKPIT_CUTOFF_RATIO = 0.58        # segmentation only inspects the drivable vertical band.

ROAD_HSV_HUE_MIN = 0                    # OpenCV represents Hue in [0, 180]. Grey asphalt is achromatic, so all hues are allowed
ROAD_HSV_HUE_MAX = 180                  # and filtering relies on low saturation instead.

ROAD_HSV_SAT_MIN = 0                    # Out of 255. Grey tarmac has low saturation; grass, red/white kerbs, and blue sky usually sit
ROAD_HSV_SAT_MAX = 55                   # higher, so capping at 55 rejects most coloured trackside scenery.

ROAD_HSV_VAL_MIN = 45                   # Out of 255. Drops very dark shadows/black tyres (<45) 
ROAD_HSV_VAL_MAX = 210                  # and bright sky/white glare (>210).

ROAD_MORPH_KERNEL = (3, 3)              # Smallest odd morphological opening kernel to scrub 1-2 px speckle noise from the binary mask.

ROAD_MIN_MASK_MASS = 10.0               # Minimum pixel area (m00) required before trusting the asphalt centroid; otherwise fall back
                                        # to the centre of the ROI instead of dividing by a handful of stray pixels.

ROAD_CANNY_LOW = 50                     # Classic 1:3 hysteresis threshold ratio for Canny edge detection on greyscale road images.
ROAD_CANNY_HIGH = 150

ROAD_HOUGH_RHO = 1                      # Standard 1-pixel, 1-degree accumulator resolution for HoughLinesP.
ROAD_HOUGH_THETA = np.pi / 180.0

ROAD_HOUGH_THRESHOLD = 20               # Tuned for the 160x120 downscaled frame: requires segments at least 15 px long (~9% of width)
ROAD_HOUGH_MIN_LINE_LEN = 15            # with >=20 votes, bridging small gaps (up to 10 px) in dashed/noisy lane or kerb edges.
ROAD_HOUGH_MAX_LINE_GAP = 10

ROAD_MIN_LINES_REQUIRED = 2             # A vanishing point intersection requires at least one left-leaning and one right-leaning line.

ROAD_MIN_SEG_DELTA_PX = 3               # Rejects tiny or strictly vertical/horizontal segments whose slope is noisy or undefined.

ROAD_SLOPE_MIN = 0.25                   # Road edges converge diagonally toward the vanishing point. Near-flat lines (<0.25) are usually
ROAD_SLOPE_MAX = 2.50                   # horizons/shadows; near-vertical lines (>2.5) are usually posts, trees, or tyre barriers.

ROAD_VP_BLEND_WEIGHT = 0.65             # Weights the geometric vanishing point (65%) higher than the raw asphalt centroid (35%) so the
                                        # gaze anticipates direction while the centroid dampens sudden line-detection jumps.

ROAD_EMA_ALPHA = 0.35                   # Same temporal smoothing factor as Tier 1 for consistent saccade dynamics.

ROAD_GAUSSIAN_SIGMA = 28.0              # Slightly wider than Tier 1 (24.0) to reflect higher spatial uncertainty in CV line detection.


# Farneback Optical Flow Motion Saliency (Tier 2; Farneback, 2003; Horn & Schunck, 1981)
FLOW_PROC_DIM = (128, 96)               # 1/5 scale of 640x480 (preserves 4:3 aspect ratio). Dense Farneback flow is heavier than FFT,
                                        # so 128x96 keeps computation comfortably inside the real-time budget.

FLOW_SKY_CUTOFF_RATIO = 0.30#0.15            # Down-weights the sky and lower cockpit bands where residual vibration/noise can appear.
FLOW_COCKPIT_CUTOFF_RATIO = 0.58

FLOW_BORDER_ATTENUATION = 0.10          # Scales border flow down to 10% rather than hard zeroing, preventing sharp cliff artefacts
                                        # when Gaussian blurring the magnitude map.

FLOW_BLUR_SIGMA = 3.0                   # Smooths single-pixel flow jitter so argmax lands on a stable motion region instead of a speck.

FLOW_PYR_SCALE = 0.5                    # Standard half-resolution image pyramid with 3 levels (Farneback, 2003), enough
FLOW_PYR_LEVELS = 3                     # to capture fast high-speed pixel displacements between 100 ms frames without excessive CPU cost.

FLOW_WINSIZE = 11                       # Averages flow over an 11x11 neighbourhood (roughly 9% of the 128 px width): large enough to
                                        # reduce noise on smooth asphalt, small enough to keep kerb/barrier boundaries crisp.

FLOW_ITERATIONS = 2                     # Fewer than OpenCV's typical 3-5 iterations to save wall-clock time during 25 Hz RL training.

FLOW_POLY_N = 5                         # OpenCV's standard documented pairing for Farneback polynomial expansion (poly_n must be 5 or 7;
FLOW_POLY_SIGMA = 1.1                   # poly_sigma = 1.1 is the recommended value for poly_n = 5).


# Add to module constants in fixation_locator.py
FG_PROC_DIM = (160, 120)          # 1/4 scale (4:3) to cut compute ~16x vs 640x480
FG_SKY_CUTOFF_RATIO = 0.28        # Suppress sky, clouds, and overhead gantries
FG_COCKPIT_CUTOFF_RATIO = 0.60    # Suppress steering wheel and dashboard
FG_MASK_SOFTNESS = 0.06           # Smooth sigmoid roll-off


# === ABSTRACT CLASS ===

class BaseSaliencyEngine(ABC):
    
    @abstractmethod
    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:
        
        """
        Calculates normalized 2D heatmap in range [0.0, 1.0]
        """
        pass


    def get_peak_salient_point(self, heatmap: np.ndarray) -> tuple[int, int]:
        
        """
        Default peak point finder (argmax). Can be overridden if needed.
        Finds the most salient point, represented in (x, y); where (x, y) = argmax S(x, y)
        """
        _, _, _, max_loc = cv2.minMaxLoc(heatmap)
        return max_loc  # returns (x, y)



# === IMPLEMENTATIONS ===

class UnbiasedSaliencyEngine(BaseSaliencyEngine):

    """
    TLDR; This class will compute the visual saliency (heatmap) of a given image through the Spectral Residual approach.

    This following code implements a Visual Saliency Detection Engine using the Spectral Residual (SR) approach.

    In computer vision, **visual saliency** predicts where a human eye would naturally focus when looking at an image
    (e.g., bright spots, anomalous textures, distinct objects against a background).

    This specific algorithm is based on the 2007 paper by Xiaodi Hou and Liqing Zhang: ["Saliency Detection: A Spectral Residual Approach"](https://cvpr.org).
    """

    def __init__(self, processing_dim: tuple = SR_DEFAULT_PROC_DIM):
        self.processing_dim = tuple(processing_dim)


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        """
        Calculates an unconstrained spectral residual saliency heatmap; i.e. in the range [0.0, 1.0]
        """

        original_h, original_w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Downsample the image for global frequency analysis (ENCODING)
        small = cv2.resize(gray, self.processing_dim, interpolation = cv2.INTER_AREA).astype(np.float32)

        # Calculate the (Fast) Fourier Transform to obtain the Log Amplitude and Phase
        fft = np.fft.fft2(small)
        amplitude = np.abs(fft)
        phase = np.angle(fft)

        log_amp = np.log(amplitude + EPS)
        avg_log_amp = cv2.blur(log_amp, SR_LOG_AMP_KERNEL)
        spectral_residual = log_amp - avg_log_amp

        # Inverse FFT to get the Saliency Energy
        combined = np.exp(spectral_residual + 1j * phase)
        saliency = np.abs(np.fft.ifft2(combined)) ** 2

        # Spatial Gaussian Smoothing (to simulate visual acuity spread)
        saliency = cv2.GaussianBlur(saliency.astype(np.float32), SR_SMOOTH_KERNEL, sigmaX = SR_SMOOTH_SIGMA)

        # Upsample (DECODE) back to native frame dimensions and normalise to [0, 1]
        saliency = cv2.resize(saliency, (original_w, original_h), interpolation = cv2.INTER_CUBIC)

        min_v, max_v = np.min(saliency), np.max(saliency)

        if max_v > min_v:
            heatmap = (saliency - min_v) / (max_v - min_v)

        else:
            heatmap = np.zeros_like(saliency)

        return heatmap


class FineGrainedSaliencyEngine(BaseSaliencyEngine):

    def __init__(
        self, 
        processing_dim: Tuple[int, int] = FG_PROC_DIM,
        sky_cutoff_ratio: float = FG_COCKPIT_CUTOFF_RATIO, 
        cockpit_cutoff_ratio: float = FG_COCKPIT_CUTOFF_RATIO, 
        mask_softness: float = FG_MASK_SOFTNESS
        
    ):

        self.saliency = cv2.saliency.StaticSaliencyFineGrained_create()
        self.processing_dim = tuple(processing_dim)

        self.sky_cutoff_ratio = float(sky_cutoff_ratio)
        self.cockpit_cutoff_ratio = float(cockpit_cutoff_ratio)

        self.mask_softness = float(mask_softness)
        self._prior_mask = self._generate_prior(self.processing_dim)


    def _generate_prior(self, shape: Tuple[int, int]) -> np.ndarray:

        width, height = shape 
        y = np.linspace(0.0, 1.0, height, dtype = np.float32)[:, None]

        cockpit_gate = 1.0 / (1.0 + np.exp((y - self.cockpit_cutoff_ratio) / self.mask_softness))
        sky_gate = 1.0 / (1.0 + np.exp(-(y - self.sky_cutoff_ratio) / self.mask_softness))

        return np.repeat(cockpit_gate * sky_gate, width, axis = 1)


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        original_h, original_w = img_bgr.shape[:2]
        small = cv2.resize(img_bgr, self.processing_dim, interpolation = cv2.INTER_AREA)

        success, heatmap = self.saliency.computeSaliency(small)

        if not success:
            return np.zeros((original_h, original_w), dtype = np.float32)

        heatmap = heatmap.astype(np.float32) * self._prior_mask
        heatmap = cv2.GaussianBlur(heatmap, SR_SMOOTH_KERNEL, sigmaX = SR_SMOOTH_SIGMA)
        heatmap = cv2.resize(heatmap, (original_w, original_h), interpolation = cv2.INTER_LINEAR)

        min_v, max_v = np.min(heatmap), np.max(heatmap)

        if max_v > min_v:
            return (heatmap - min_v) / (max_v - min_v)

        return np.zeros_like(heatmap)



class DrivingAssistedSpectralResidualSaliencyEngine(BaseSaliencyEngine):

    """
    Spectral Residual Saliency Engine augmented with a Task-Centric
    View Frustum prior for cockpit/hood driving in Assetto Corsa.

    Suppresses static vehicle cockpit/steering-wheel textures and upper sky
    distractors while leaving the entire road scene, vanishing horizon,
    and peripheral apexes fully unconstrained for bottom-up saliency selection.
    
    ---
    
    Args:
        processing_dim: Downscaled canvas size for Fourier computation (W, H).

        cockpit_cutoff_ratio: Relative vertical screen position (0.0 to 1.0)
            where the road ends and cockpit/dashboard begins. 0.65 means the
            bottom 35% of the frame is attenuated.

        mask_softness: Sigmoid temperature controlling transition smoothness.

        suppress_sky: Whether to softly down-weight the upper sky band.

        sky_cutoff_ratio: Relative vertical position of the sky boundary.

        sky_softness: Sigmoid temperature for the sky transition band.
        
    
    """

    def __init__(
        self,
        processing_dim: Tuple[int, int] = SR_DEFAULT_PROC_DIM,
        cockpit_cutoff_ratio: float = DASRSE_COCKPIT_CUTOFF_RATIO,
        mask_softness: float = DASRSE_MASK_SOFTNESS,
        suppress_sky: bool = True,
        sky_cutoff_ratio: float = DASRSE_SKY_CUTOFF_RATIO,
        sky_softness: float = DASRSE_SKY_SOFTNESS,
    ):

        self.processing_dim = tuple(processing_dim)
        self.cockpit_cutoff_ratio = float(cockpit_cutoff_ratio)
        self.mask_softness = float(mask_softness)
        self.suppress_sky = bool(suppress_sky)
        self.sky_cutoff_ratio = float(sky_cutoff_ratio)
        self.sky_softness = float(sky_softness)

        # Precompute the driving frustum prior mask for processing_dim
        self._prior_mask = self._generate_spatial_prior(self.processing_dim)


    def _generate_spatial_prior(self, shape: Tuple[int, int]) -> np.ndarray:

        """
        Pre-computes a smooth 2D vertical transmission mask using logistic sigmoids.
        Avoids sharp step-functions that inject artificial high frequencies into FFT.
        """
        w, h = shape

        # Normalised vertical coordinate vector from 0.0 (top) to 1.0 (bottom)
        y = np.linspace(0.0, 1.0, h, dtype = np.float32)[:, None]

        # Lower Cockpit/Steering Wheel Attenuation (Sigmoid transition)
        # Values close to 0 (top) stay near 1.0; values past cockpit_cutoff drop towards 0.0
        cockpit_gate = 1.0 / (1.0 + np.exp((y - self.cockpit_cutoff_ratio) / self.mask_softness))

        # Upper Sky Attenuation (Optional gentle ramp-up)
        if self.suppress_sky:
            sky_gate = 1.0 / (1.0 + np.exp(-(y - self.sky_cutoff_ratio) / self.sky_softness))
            mask_1d = cockpit_gate * sky_gate

        else:
            mask_1d = cockpit_gate

        # Broadcast across width (H, W)
        mask_2d = np.repeat(mask_1d, w, axis = 1)
        return mask_2d


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        """
        Calculates the Spectral Residual saliency heatmap multiplied by
        the Driving Frustum prior, normalised to [0.0, 1.0].
        """

        original_h, original_w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Downsample for global Fourier frequency analysis
        small = cv2.resize(gray, self.processing_dim, interpolation = cv2.INTER_AREA).astype(np.float32)

        # Compute 2D FFT to extract Log-Amplitude and Phase
        fft = np.fft.fft2(small)
        amplitude = np.abs(fft)
        phase = np.angle(fft)

        log_amp = np.log(amplitude + EPS)
        avg_log_amp = cv2.blur(log_amp, SR_LOG_AMP_KERNEL)
        spectral_residual = log_amp - avg_log_amp

        # Inverse FFT to synthesize Saliency Energy
        combined = np.exp(spectral_residual + 1j * phase)
        saliency = np.abs(np.fft.ifft2(combined)) ** 2

        # Modulate raw saliency with the Driving Frustum Prior
        # This attenuates steering wheel energy before spatial smoothing
        saliency = saliency * self._prior_mask

        # Spatial Gaussian Smoothing (simulating human visual acuity spread)
        saliency = cv2.GaussianBlur(saliency.astype(np.float32), SR_SMOOTH_KERNEL, sigmaX = SR_SMOOTH_SIGMA)

        # Upsample back to native frame resolution and normalize [0, 1]
        saliency = cv2.resize(saliency, (original_w, original_h), interpolation = cv2.INTER_CUBIC)
        saliency = np.clip(saliency, 0.0, None)  # Guard against cubic interpolation negative undershoot

        min_v, max_v = np.min(saliency), np.max(saliency)

        if max_v > min_v:
            heatmap = (saliency - min_v) / (max_v - min_v)

        else:
            heatmap = np.zeros_like(saliency)

        return heatmap


class BaseGazeEngine(BaseSaliencyEngine):

    """
    Common interface compatible with AssettoCorsaActiveVisionEnv
    """

    def update_context(self, state_dict: Optional[Dict[str, Any]] = None, action: Optional[np.ndarray] = None) -> None:

        """
        Optional hook for kinematic/oracle engines to read telemetry/actions
        """

        pass


    def _gaussian_heatmap(
        self,
        height: int,
        width: int,
        cx: int,
        cy: int,
        sigma: float = DEFAULT_GAUSSIAN_SIGMA,
    ) -> np.ndarray:

        """
        Generates a single-peak Gaussian heatmap in [0, 1] for visualisation
        """

        yy, xx = np.ogrid[:height, :width]
        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2

        heatmap = np.exp(-dist_sq / (2.0 * (sigma ** 2))).astype(np.float32)
        return heatmap


# =====================================================================
# TIER 1: Zero-Training Geometric & Kinematic Priors
# =====================================================================


class StaticLookAheadEngine(BaseGazeEngine):

    """
    Locks the foveal crop to a fixed forward look-ahead point (roughly 10m ahead)
    """

    def __init__(
        self,
        fixation_ratio_x: float = STATIC_FIXATION_RATIO_X,
        fixation_ratio_y: float = STATIC_FIXATION_RATIO_Y,
        sigma: float = DEFAULT_GAUSSIAN_SIGMA,
    ):

        self.fixation_ratio_x = float(fixation_ratio_x)
        self.fixation_ratio_y = float(fixation_ratio_y)

        self.sigma = float(sigma)
        
        self._last_point = (
            int(DEFAULT_FRAME_WIDTH * self.fixation_ratio_x),
            int(DEFAULT_FRAME_HEIGHT * self.fixation_ratio_y),
        )


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        height, width = img_bgr.shape[:2]
        cx = int(np.clip(self.fixation_ratio_x * width, 0, width - 1))

        cy = int(np.clip(self.fixation_ratio_y * height, 0, height - 1))
        self._last_point = (cx, cy)

        return self._gaussian_heatmap(height, width, cx, cy, self.sigma)


    def get_peak_salient_point(self, heatmap: np.ndarray) -> Tuple[int, int]:
        return self._last_point


class KinematicGazeEngine(BaseGazeEngine):

    """
    Shifts gaze horizontally with steering angle and vertically toward the horizon with speed
    """

    def __init__(
        self,
        base_ratio_x: float = KINEMATIC_BASE_RATIO_X,
        base_ratio_y: float = KINEMATIC_BASE_RATIO_Y,

        steer_gain_x: float = KINEMATIC_STEER_GAIN_X,
        speed_gain_y: float = KINEMATIC_SPEED_GAIN_Y,

        max_speed_ms: float = KINEMATIC_MAX_SPEED_MS,
        min_ratio_x: float = KINEMATIC_MIN_RATIO_X,
        max_ratio_x: float = KINEMATIC_MAX_RATIO_X,
        min_ratio_y: float = KINEMATIC_MIN_RATIO_Y,
        max_ratio_y: float = KINEMATIC_MAX_RATIO_Y,

        ema_alpha: float = KINEMATIC_EMA_ALPHA,
        sigma: float = DEFAULT_GAUSSIAN_SIGMA,
    ):

        self.base_ratio_x = float(base_ratio_x)
        self.base_ratio_y = float(base_ratio_y)

        self.steer_gain_x = float(steer_gain_x)
        self.speed_gain_y = float(speed_gain_y)

        self.max_speed_ms = float(max_speed_ms)
        self.min_ratio_x = float(min_ratio_x)
        self.max_ratio_x = float(max_ratio_x)
        self.min_ratio_y = float(min_ratio_y)
        self.max_ratio_y = float(max_ratio_y)

        self.ema_alpha = float(ema_alpha)
        self.sigma = float(sigma)

        self._steer = 0.0
        self._speed_ms = 0.0

        self._smooth_x = self.base_ratio_x
        self._smooth_y = self.base_ratio_y

        self._last_point = (
            int(DEFAULT_FRAME_WIDTH * self.base_ratio_x),
            int(DEFAULT_FRAME_HEIGHT * self.base_ratio_y),
        )


    def update_context(self, state_dict: Optional[Dict[str, Any]] = None, action: Optional[np.ndarray] = None) -> None:

        if action is not None and len(action) > 0 and np.isfinite(action[0]):
            self._steer = float(np.clip(action[0], -1.0, 1.0))

        if state_dict is not None:
            raw_speed = state_dict.get("speed", 0.0)

            if raw_speed is not None and np.isfinite(raw_speed):
                self._speed_ms = max(0.0, float(raw_speed))


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        height, width = img_bgr.shape[:2]
        speed_norm = float(np.clip(self._speed_ms / max(self.max_speed_ms, MIN_DENOMINATOR), 0.0, 1.0))

        # +ve steer shifts the gaze to the right; higher speed raises gaze towards the horizon (smaller y)
        target_rx = float(np.clip(self.base_ratio_x + self.steer_gain_x * self._steer, self.min_ratio_x, self.max_ratio_x))
        target_ry = float(np.clip(self.base_ratio_y - self.speed_gain_y * speed_norm, self.min_ratio_y, self.max_ratio_y))

        self._smooth_x = (1.0 - self.ema_alpha) * self._smooth_x + self.ema_alpha * target_rx
        self._smooth_y = (1.0 - self.ema_alpha) * self._smooth_y + self.ema_alpha * target_ry

        cx = int(np.clip(self._smooth_x * width, 0, width - 1))
        cy = int(np.clip(self._smooth_y * height, 0, height - 1))

        self._last_point = (cx, cy)
        return self._gaussian_heatmap(height, width, cx, cy, self.sigma)


    def get_peak_salient_point(self, heatmap: np.ndarray) -> Tuple[int, int]:
        return self._last_point


class TelemetryOracleGazeEngine(BaseGazeEngine):

    """
    Invisible telemetry gaze oracle which uses AC's lateral offset to the reference line to bias the 2D gaze target toward
    the upcoming track corridor, with strictly NO ON-SCREEN rendering and never added to the RL reward
    """

    def __init__(
        self,
        base_ratio_x: float = ORACLE_BASE_RATIO_X,
        base_ratio_y: float = ORACLE_BASE_RATIO_Y,
        lateral_gain_x: float = ORACLE_LATERAL_GAIN_X,
        
        heading_gain_x: float = ORACLE_HEADING_GAIN_X,
        min_ratio_x: float = ORACLE_MIN_RATIO_X,
        max_ratio_x: float = ORACLE_MAX_RATIO_X,
        
        ref_key: str = "gap",
        yaw_key: str = "yaw_error",
        ema_alpha: float = ORACLE_EMA_ALPHA,
        sigma: float = DEFAULT_GAUSSIAN_SIGMA,
    ):

        self.base_ratio_x = float(base_ratio_x)
        self.base_ratio_y = float(base_ratio_y)

        self.lateral_gain_x = float(lateral_gain_x)
        self.heading_gain_x = float(heading_gain_x)
        self.min_ratio_x = float(min_ratio_x)
        self.max_ratio_x = float(max_ratio_x)

        self.ref_key = ref_key
        self.yaw_key = yaw_key

        self.ema_alpha = float(ema_alpha)
        self.sigma = float(sigma)

        self._smooth_x = self.base_ratio_x
        self._smooth_y = self.base_ratio_y

        self._lat_err = 0.0
        self._yaw_err = 0.0
        self._last_point = (
            int(DEFAULT_FRAME_WIDTH * self.base_ratio_x),
            int(DEFAULT_FRAME_HEIGHT * self.base_ratio_y),
        )


    def update_context(self, state_dict: Optional[Dict[str, Any]] = None, action: Optional[np.ndarray] = None) -> None:

        if not state_dict:
            return

        lat = state_dict.get(self.ref_key, 0.0)
        yaw = state_dict.get(self.yaw_key, 0.0)

        self._lat_err = float(lat) if (lat is not None and np.isfinite(lat)) else 0.0
        self._yaw_err = float(yaw) if (yaw is not None and np.isfinite(yaw)) else 0.0


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        height, width = img_bgr.shape[:2]
        target_rx = float(np.clip(
            self.base_ratio_x + self.lateral_gain_x * self._lat_err + self.heading_gain_x * self._yaw_err,
            self.min_ratio_x,
            self.max_ratio_x,
        ))

        target_ry = self.base_ratio_y
        self._smooth_x = (1.0 - self.ema_alpha) * self._smooth_x + self.ema_alpha * target_rx
        self._smooth_y = (1.0 - self.ema_alpha) * self._smooth_y + self.ema_alpha * target_ry

        cx = int(np.clip(self._smooth_x * width, 0, width - 1))
        cy = int(np.clip(self._smooth_y * height, 0, height - 1))
        self._last_point = (cx, cy)

        return self._gaussian_heatmap(height, width, cx, cy, self.sigma)


    def get_peak_salient_point(self, heatmap: np.ndarray) -> Tuple[int, int]:
        return self._last_point


# =====================================================================
# TIER 2: Classical Computer Vision Saliency (Zero Training)
# =====================================================================


class RoadCorridorVanishingPointEngine(BaseGazeEngine):

    """
    HSV low-saturation asphalt segmentation + Canny/Hough vanishing point estimate
    to locate the forward road corridor
    """

    def __init__(
        self,
        processing_dim: Tuple[int, int] = ROAD_PROC_DIM,
        sky_cutoff_ratio: float = ROAD_SKY_CUTOFF_RATIO,
        cockpit_cutoff_ratio: float = ROAD_COCKPIT_CUTOFF_RATIO,
        
        sat_max: int = ROAD_HSV_SAT_MAX,
        val_min: int = ROAD_HSV_VAL_MIN,
        val_max: int = ROAD_HSV_VAL_MAX,
        
        vp_blend_weight: float = ROAD_VP_BLEND_WEIGHT,
        ema_alpha: float = ROAD_EMA_ALPHA,
        sigma: float = ROAD_GAUSSIAN_SIGMA,
    ):

        self.processing_dim = tuple(processing_dim)
        self.sky_cutoff_ratio = float(sky_cutoff_ratio)

        self.cockpit_cutoff_ratio = float(cockpit_cutoff_ratio)
        self.sat_max = int(sat_max)

        self.val_min = int(val_min)
        self.val_max = int(val_max)

        self.vp_blend_weight = float(vp_blend_weight)
        self.ema_alpha = float(ema_alpha)
        self.sigma = float(sigma)

        self._morph_kernel = np.ones(ROAD_MORPH_KERNEL, np.uint8)
        self._smooth_pt: Optional[Tuple[float, float]] = None


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        height, width = img_bgr.shape[:2]
        pw, ph = self.processing_dim
        small = cv2.resize(img_bgr, (pw, ph), interpolation = cv2.INTER_AREA)

        y_top = int(ph * self.sky_cutoff_ratio)
        y_bottom = int(ph * self.cockpit_cutoff_ratio)
        roi = small[y_top:y_bottom, :]

        # Low-saturation asphalt mask
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        road_mask = cv2.inRange(
            hsv,
            (ROAD_HSV_HUE_MIN, ROAD_HSV_SAT_MIN, self.val_min),
            (ROAD_HSV_HUE_MAX, self.sat_max, self.val_max),
        )
        
        road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, self._morph_kernel)

        # Fallback target: centroid of asphalt mask (or forward centre if empty)
        moments = cv2.moments(road_mask)

        if moments["m00"] > ROAD_MIN_MASK_MASS:
            cx_s = moments["m10"] / moments["m00"]
            cy_s = (moments["m01"] / moments["m00"]) + y_top

        else:
            cx_s = pw * DEFAULT_FALLBACK_RATIO_X
            cy_s = (y_top + y_bottom) * 0.5

        # Canny + Hough line convergence for vanishing point refinement
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, ROAD_CANNY_LOW, ROAD_CANNY_HIGH)
        
        lines = cv2.HoughLinesP(
            edges,
            rho = ROAD_HOUGH_RHO,
            theta = ROAD_HOUGH_THETA,
            threshold = ROAD_HOUGH_THRESHOLD,
            minLineLength = ROAD_HOUGH_MIN_LINE_LEN,
            maxLineGap = ROAD_HOUGH_MAX_LINE_GAP,
        )

        if lines is not None and len(lines) >= ROAD_MIN_LINES_REQUIRED:
            left_lines, right_lines = [], []

            for line in lines[:, 0]:
                x1, y1, x2, y2 = line
                dx = x2 - x1
                dy = y2 - y1

                if abs(dx) < ROAD_MIN_SEG_DELTA_PX or abs(dy) < ROAD_MIN_SEG_DELTA_PX:
                    continue

                slope = dy / float(dx)

                if ROAD_SLOPE_MIN < abs(slope) < ROAD_SLOPE_MAX:
                    intercept = y1 - slope * x1

                    if slope < 0:
                        left_lines.append((slope, intercept))

                    else:
                        right_lines.append((slope, intercept))

            if left_lines and right_lines:
                ml, bl = np.median(left_lines, axis = 0)
                mr, br = np.median(right_lines, axis = 0)

                if abs(ml - mr) > MIN_DENOMINATOR:
                    vx = (br - bl) / (ml - mr)
                    vy = ml * vx + bl + y_top

                    if 0 <= vx < pw and y_top <= vy < y_bottom:
                        # Blend vanishing point with asphalt centroid for stability
                        w_vp = self.vp_blend_weight
                        cx_s = w_vp * vx + (1.0 - w_vp) * cx_s
                        cy_s = w_vp * vy + (1.0 - w_vp) * cy_s

        cx = cx_s * (width / float(pw))
        cy = cy_s * (height / float(ph))

        if self._smooth_pt is None:
            self._smooth_pt = (cx, cy)

        else:
            sx, sy = self._smooth_pt
            self._smooth_pt = (
                (1.0 - self.ema_alpha) * sx + self.ema_alpha * cx,
                (1.0 - self.ema_alpha) * sy + self.ema_alpha * cy,
            )

        fx = int(np.clip(self._smooth_pt[0], 0, width - 1))
        fy = int(np.clip(self._smooth_pt[1], 0, height - 1))

        return self._gaussian_heatmap(height, width, fx, fy, self.sigma)


class OpticalFlowSaliencyEngine(BaseGazeEngine):

    """
    Dense Farneback optical flow motion saliency.
    Static cockpit/tyres exhibit near-zero relative motion and naturally fade out as a consequence
    """

    def __init__(
        self,
        processing_dim: Tuple[int, int] = FLOW_PROC_DIM,
        cockpit_cutoff_ratio: float = FLOW_COCKPIT_CUTOFF_RATIO,
        
        sky_cutoff_ratio: float = FLOW_SKY_CUTOFF_RATIO,
        border_attenuation: float = FLOW_BORDER_ATTENUATION,
        
        blur_sigma: float = FLOW_BLUR_SIGMA,
        fallback_sigma: float = DEFAULT_GAUSSIAN_SIGMA,
    ):

        self.processing_dim = tuple(processing_dim)
        self.cockpit_cutoff_ratio = float(cockpit_cutoff_ratio)

        self.sky_cutoff_ratio = float(sky_cutoff_ratio)
        self.border_attenuation = float(border_attenuation)
        
        self.blur_sigma = float(blur_sigma)
        self.fallback_sigma = float(fallback_sigma)
        self._prev_gray: Optional[np.ndarray] = None


    def _fallback_heatmap(self, height: int, width: int) -> np.ndarray:
        
        return self._gaussian_heatmap(
            height,
            width,
            int(width * DEFAULT_FALLBACK_RATIO_X),
            int(height * DEFAULT_FALLBACK_RATIO_Y),
            self.fallback_sigma,
        )


    def compute_heatmap(self, img_bgr: np.ndarray) -> np.ndarray:

        height, width = img_bgr.shape[:2]
        pw, ph = self.processing_dim

        gray = cv2.cvtColor(cv2.resize(img_bgr, (pw, ph), interpolation = cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            
            self._prev_gray = gray
            return self._fallback_heatmap(height, width)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            None,
            pyr_scale = FLOW_PYR_SCALE,
            levels = FLOW_PYR_LEVELS,
            winsize = FLOW_WINSIZE,
            iterations = FLOW_ITERATIONS,
            poly_n = FLOW_POLY_N,
            poly_sigma = FLOW_POLY_SIGMA,
            flags = 0,
        )

        self._prev_gray = gray
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1]) #pretty nifty notation, ... just means "keep all preceding dimensions as is" (i.e., === flow[:, :, 0])

        # Lightly suppress extreme sky/lower cockpit borders
        y_top = int(ph * self.sky_cutoff_ratio)
        y_bottom = int(ph * self.cockpit_cutoff_ratio)

        mag[:y_top, :] *= self.border_attenuation
        mag[y_bottom:, :] *= self.border_attenuation

        if self.blur_sigma > 0:
            mag = cv2.GaussianBlur(mag, (0, 0), sigmaX = self.blur_sigma)

        max_val = float(np.max(mag))

        if max_val > MIN_FLOW_MAGNITUDE:
            mag = mag / max_val

        else:
            return self._fallback_heatmap(height, width)

        return cv2.resize(mag.astype(np.float32), (width, height), interpolation = cv2.INTER_LINEAR)


# === ENGINE FACTORY / REGISTRY ===

SALIENCY_REGISTRY = {
    "use": UnbiasedSaliencyEngine,
    "dasrse": DrivingAssistedSpectralResidualSaliencyEngine,

    "fine_grained": FineGrainedSaliencyEngine,
    "static_lookahead": StaticLookAheadEngine,

    "kinematic": KinematicGazeEngine,
    "oracle": TelemetryOracleGazeEngine,

    "hsv_hough": RoadCorridorVanishingPointEngine,
    "optical_flow": OpticalFlowSaliencyEngine,
}


def build_saliency_engine(name: str, params: Optional[Dict[str, Any]] = None):

    """
    Instantiates a saliency engine through config name (e.g., creates the FineGrainedSaliencyEngine on receiving "fine_grained")
    """

    key = name.lower().strip()

    if key not in SALIENCY_REGISTRY:
        
        available = ", ".join(sorted(SALIENCY_REGISTRY.keys()))
        raise ValueError(f"Unknown saliency engine: {name}. Please choose from the available: \n\n{available}.")

    kwargs = dict(params) if params else {}

    # Convert YAML list [width, height] to a tuple if expected by OpenCV/engine
    if "processing_dim" in kwargs and isinstance(kwargs["processing_dim"], list):
        kwargs["processing_dim"] = tuple(kwargs["processing_dim"])

    return SALIENCY_REGISTRY[key](**kwargs)
    