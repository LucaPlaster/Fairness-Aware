"""Synthetic Degradation Module (ImageNet-C Style).

Implements fog and low-light corruptions using validated methods:
- Fog: Atmospheric Scattering Model (Koschmieder's law)
- Low-light: Brightness reduction with realistic camera noise

Reference: Hendrycks & Dietterich, "Benchmarking Neural Network Robustness 
to Common Corruptions and Perturbations" (ICLR 2019)
"""

import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, Union, Optional, List
import cv2
from tqdm import tqdm
import shutil


# Severity level mappings (1-5 scale, ImageNet-C standard)
FOG_SEVERITY = {
    1: {'beta': 0.5, 'noise': 0.02},
    2: {'beta': 1.0, 'noise': 0.03},
    3: {'beta': 1.5, 'noise': 0.04},
    4: {'beta': 2.0, 'noise': 0.05},
    5: {'beta': 2.5, 'noise': 0.06},
}

LOW_LIGHT_SEVERITY = {
    1: {'brightness_factor': 0.5, 'noise_std': 10},
    2: {'brightness_factor': 0.35, 'noise_std': 15},
    3: {'brightness_factor': 0.25, 'noise_std': 20},
    4: {'brightness_factor': 0.15, 'noise_std': 25},
    5: {'brightness_factor': 0.1, 'noise_std': 30},
}


def apply_fog(
    image: np.ndarray,
    severity: int = 3,
    atmospheric_light: float = 0.8
) -> np.ndarray:
    """Apply synthetic fog using Atmospheric Scattering Model.
    
    Implements Koschmieder's law: I(x) = J(x) * t(x) + A * (1 - t(x))
    where:
        - I(x): observed image
        - J(x): scene radiance (original image)
        - t(x): transmission map
        - A: atmospheric light
    
    Args:
        image: Input image as numpy array (H, W, C), normalized to [0, 1]
        severity: Fog severity level (1-5)
        atmospheric_light: Global atmospheric light intensity
        
    Returns:
        Foggy image as numpy array
    """
    severity = np.clip(severity, 1, 5)
    params = FOG_SEVERITY[severity]
    beta = params['beta']
    noise_std = params['noise']
    
    h, w = image.shape[:2]
    
    # Generate depth map (simulated, using distance from center)
    # This creates a realistic fog gradient
    center_x, center_y = w // 2, h // 2
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    
    # Depth increases with distance from center (aerial perspective)
    depth = np.sqrt((x_coords - center_x) ** 2 + (y_coords - center_y) ** 2)
    depth = depth / np.max(depth)  # Normalize to [0, 1]
    
    # Add some randomness to depth map for realism
    depth_noise = np.random.normal(0, 0.1, depth.shape)
    depth = np.clip(depth + depth_noise, 0, 1)
    
    # Compute transmission map: t(x) = exp(-beta * d(x))
    transmission = np.exp(-beta * depth)
    transmission = transmission[:, :, np.newaxis]  # Expand for broadcasting
    
    # Apply atmospheric scattering model
    A = atmospheric_light
    foggy = image * transmission + A * (1 - transmission)
    
    # Add slight noise for realism
    noise = np.random.normal(0, noise_std, image.shape)
    foggy = np.clip(foggy + noise, 0, 1)
    
    return foggy.astype(np.float32)


def apply_low_light(
    image: np.ndarray,
    severity: int = 3
) -> np.ndarray:
    """Apply low-light/brightness reduction with camera noise.
    
    Simulates low-light conditions with:
    - Reduced brightness
    - Increased sensor noise (Gaussian + Poisson)
    - Slight color shift
    
    Args:
        image: Input image as numpy array (H, W, C), normalized to [0, 1]
        severity: Low-light severity level (1-5)
        
    Returns:
        Low-light image as numpy array
    """
    severity = np.clip(severity, 1, 5)
    params = LOW_LIGHT_SEVERITY[severity]
    brightness_factor = params['brightness_factor']
    noise_std = params['noise_std'] / 255.0  # Convert to [0, 1] scale
    
    # Reduce brightness
    darkened = image * brightness_factor
    
    # Apply gamma correction for realistic low-light appearance
    gamma = 1.5 + 0.2 * severity  # Increase gamma with severity
    darkened = np.power(darkened, 1 / gamma)
    
    # Add Gaussian noise (sensor noise)
    gaussian_noise = np.random.normal(0, noise_std, image.shape)
    
    # Add Poisson-like noise (shot noise, more prominent in dark regions)
    # Scaled by local intensity
    poisson_scale = 0.01 * severity
    poisson_noise = np.random.poisson(np.maximum(darkened * 255, 1) * poisson_scale) / (255 * poisson_scale + 1e-10)
    poisson_noise = (poisson_noise - np.mean(poisson_noise)) * noise_std
    
    # Combine
    noisy = darkened + gaussian_noise + poisson_noise
    
    # Slight color shift (blue shift common in low light)
    if image.shape[-1] == 3:
        color_shift = np.array([0.95, 0.97, 1.02]) * (1 + 0.01 * severity)
        noisy = noisy * color_shift
    
    return np.clip(noisy, 0, 1).astype(np.float32)


def apply_degradation(
    image: Union[np.ndarray, str, Path],
    degradation_type: str,
    severity: int = 3,
    return_pil: bool = False
) -> Union[np.ndarray, Image.Image]:
    """Apply specified degradation to an image.
    
    Args:
        image: Input image (array, path, or PIL Image)
        degradation_type: Type of degradation ('fog' or 'low_light')
        severity: Degradation severity (1-5)
        return_pil: Return PIL Image instead of numpy array
        
    Returns:
        Degraded image
    """
    # Load image if path
    if isinstance(image, (str, Path)):
        image = np.array(Image.open(image).convert('RGB'))
    
    # Normalize to [0, 1]
    if image.max() > 1:
        image = image.astype(np.float32) / 255.0
    
    # Apply degradation
    if degradation_type == 'fog':
        degraded = apply_fog(image, severity)
    elif degradation_type == 'low_light':
        degraded = apply_low_light(image, severity)
    else:
        raise ValueError(f"Unknown degradation type: {degradation_type}")
    
    # Convert back to uint8
    degraded_uint8 = (degraded * 255).astype(np.uint8)
    
    if return_pil:
        return Image.fromarray(degraded_uint8)
    return degraded_uint8


def create_degraded_dataset(
    source_dir: str,
    output_dir: str,
    degradation_type: str,
    severity: int = 3,
    subset: Optional[List[str]] = None,
    verbose: bool = True
) -> None:
    """Create a degraded version of image dataset.
    
    Preserves directory structure and copies label files unchanged.
    
    Args:
        source_dir: Source dataset directory (YOLO format)
        output_dir: Output directory for degraded dataset
        degradation_type: Type of degradation ('fog' or 'low_light')
        severity: Degradation severity (1-5)
        subset: Optional list of image filenames to process
        verbose: Show progress bar
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Find all image directories
    image_dirs = list(source_path.glob("**/images/*"))
    
    for img_dir in image_dirs:
        # Determine output paths
        rel_path = img_dir.relative_to(source_path)
        out_img_dir = output_path / rel_path
        out_label_dir = output_path / str(rel_path).replace('images', 'labels')
        
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_label_dir.mkdir(parents=True, exist_ok=True)
        
        # Get image files
        image_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        
        if subset:
            image_files = [f for f in image_files if f.name in subset]
        
        iterator = tqdm(image_files, desc=f"Degrading {rel_path}") if verbose else image_files
        
        for img_path in iterator:
            # Apply degradation
            degraded = apply_degradation(img_path, degradation_type, severity, return_pil=True)
            
            # Save degraded image
            degraded.save(out_img_dir / img_path.name)
            
            # Copy corresponding label file
            label_name = img_path.stem + '.txt'
            src_label_dir = Path(str(img_dir).replace('images', 'labels'))
            src_label = src_label_dir / label_name
            
            if src_label.exists():
                shutil.copy(src_label, out_label_dir / label_name)


class DegradationTransform:
    """Transform class for on-the-fly degradation during training/evaluation.
    
    Can be used with PyTorch DataLoader or standalone.
    """
    
    def __init__(
        self,
        degradation_type: str = 'fog',
        severity: int = 3,
        probability: float = 1.0
    ):
        """Initialize degradation transform.
        
        Args:
            degradation_type: Type of degradation
            severity: Degradation severity (1-5)
            probability: Probability of applying degradation
        """
        self.degradation_type = degradation_type
        self.severity = severity
        self.probability = probability
    
    def __call__(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Apply degradation to image.
        
        Args:
            image: Input image
            
        Returns:
            Degraded image (or original if probability check fails)
        """
        if np.random.random() > self.probability:
            if isinstance(image, Image.Image):
                return np.array(image)
            return image
        
        return apply_degradation(
            image,
            self.degradation_type,
            self.severity,
            return_pil=False
        )
    
    def __repr__(self) -> str:
        return f"DegradationTransform(type={self.degradation_type}, severity={self.severity}, p={self.probability})"


def visualize_degradations(
    image_path: str,
    output_path: str,
    severities: List[int] = [1, 3, 5]
) -> None:
    """Create visualization of all degradation types and severities.
    
    Args:
        image_path: Path to sample image
        output_path: Path to save visualization
        severities: List of severity levels to visualize
    """
    import matplotlib.pyplot as plt
    
    image = np.array(Image.open(image_path).convert('RGB'))
    
    n_severities = len(severities)
    fig, axes = plt.subplots(3, n_severities, figsize=(4 * n_severities, 12))
    
    # Original
    for i, severity in enumerate(severities):
        axes[0, i].imshow(image)
        axes[0, i].set_title(f"Original (sev={severity})" if i == n_severities // 2 else "")
        axes[0, i].axis('off')
    
    # Fog
    for i, severity in enumerate(severities):
        foggy = apply_degradation(image, 'fog', severity)
        axes[1, i].imshow(foggy)
        axes[1, i].set_title(f"Fog (severity={severity})")
        axes[1, i].axis('off')
    
    # Low-light
    for i, severity in enumerate(severities):
        dark = apply_degradation(image, 'low_light', severity)
        axes[2, i].imshow(dark)
        axes[2, i].set_title(f"Low-light (severity={severity})")
        axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to {output_path}")


if __name__ == "__main__":
    # Example usage and testing
    import sys
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
        visualize_degradations(test_image, "degradation_comparison.png")
    else:
        # Create synthetic test image
        test_img = np.random.rand(480, 640, 3).astype(np.float32)
        
        print("Testing fog degradation...")
        foggy = apply_fog(test_img, severity=3)
        print(f"  Output shape: {foggy.shape}, range: [{foggy.min():.3f}, {foggy.max():.3f}]")
        
        print("Testing low-light degradation...")
        dark = apply_low_light(test_img, severity=3)
        print(f"  Output shape: {dark.shape}, range: [{dark.min():.3f}, {dark.max():.3f}]")
        
        print("\nDegradation module test passed!")
