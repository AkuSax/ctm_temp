import argparse
import multiprocessing
from pathlib import Path
import numpy as np
from tqdm import tqdm
import monai
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Spacingd,
    ScaleIntensityRanged,
    Resized,
    ToTensord,
    Orientationd,
)

# --- Configuration ---
# 1. Source data directory
RAW_DATA_ROOT = Path("/mnt/hot/public/COPDGene-1")

# 2. Target directory for processed .npy files
OUTPUT_ROOT = Path("/mnt/hot/public/Akul/dir_monai")

# 3. MONAI pipeline settings
NETWORK_SHAPE = (128, 128, 128)      # Final shape for the model
TARGET_SPACING = (1.5, 1.5, 1.5)     # Target isotropic spacing (mm)
HU_WINDOW_MIN = 0.0                  # ted HU min (Air = 0)Adjus
HU_WINDOW_MAX = 1400.0               # Adjusted HU max (~400 HU)
MASK_SUFFIX = "mask.nii.gz" 

def get_monai_transforms() -> Compose:
    """
    Defines and returns the MONAI transformation pipeline
    for both images and masks.
    """
    # Keys for images (will get trilinear)
    img_keys = ["img_inhale", "img_exhale"]
    # Keys for masks (will get nearest neighbor)
    mask_keys = ["mask_inhale", "mask_exhale"]
    all_keys = img_keys + mask_keys

    return Compose(
        [
            LoadImaged(keys=all_keys),
            EnsureChannelFirstd(keys=all_keys),
            
            # Ensure all data is in the same spatial orientation (e.g., RAI)
            # This is a good robustness step.
            Orientationd(keys=all_keys, axcodes="RAS"),
            
            # 1. Resample to 1.5mm isotropic spacing
            Spacingd(
                keys=all_keys,
                pixdim=TARGET_SPACING,
                # --- THIS IS THE CRITICAL STEP ---
                # "trilinear" for images, "nearest" for masks
                mode=("trilinear", "trilinear", "nearest", "nearest")
            ),
            
            # 2. Apply 0-1400 HU window and normalize to [0, 1]
            #    This transform ONLY runs on the 'img_keys'
            ScaleIntensityRanged(
                keys=img_keys,
                a_min=HU_WINDOW_MIN,
                a_max=HU_WINDOW_MAX,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            
            # 3. Resize the full-volume images to the network's input shape
            Resized(
                keys=all_keys,
                spatial_size=NETWORK_SHAPE,
                # --- ALSO CRITICAL HERE ---
                mode=("trilinear", "trilinear", "nearest", "nearest")
            ),
            
            # 4. Convert to PyTorch Tensor
            ToTensord(keys=all_keys),
        ]
    )

def process_patient_pair(args: tuple) -> str | None:
    """
    Worker function to process a single patient's image/mask pairs.
    """
    (
        patient_id, 
        transforms, 
        inhale_dir, 
        exhale_dir, 
        inhale_mask_dir, 
        exhale_mask_dir
    ) = args
    
    try:
        # Define file paths
        data_dict = {
            "img_inhale": RAW_DATA_ROOT / f"{patient_id}_INSP_image.nii.gz",
            "img_exhale": RAW_DATA_ROOT / f"{patient_id}_EXP_image.nii.gz",
            "mask_inhale": RAW_DATA_ROOT / f"{patient_id}_INSP_{MASK_SUFFIX}",
            "mask_exhale": RAW_DATA_ROOT / f"{patient_id}_EXP_{MASK_SUFFIX}",
        }

        # Check that all 4 files exist before processing
        for k, path in data_dict.items():
            if not path.exists():
                return f"Skipped {patient_id}: Missing file {path.name}"

        # 1. Apply the full transform pipeline
        processed_data = transforms(data_dict)
        
        # 2. Convert tensors to numpy [D, H, W]
        inhale_np = processed_data["img_inhale"].squeeze(0).cpu().numpy().astype(np.float32)
        exhale_np = processed_data["img_exhale"].squeeze(0).cpu().numpy().astype(np.float32)
        
        # Masks should be integers (e.g., 0 or 1)
        inhale_mask_np = processed_data["mask_inhale"].squeeze(0).cpu().numpy().astype(np.uint8)
        exhale_mask_np = processed_data["mask_exhale"].squeeze(0).cpu().numpy().astype(np.uint8)

        # 3. Final data integrity checks
        if np.isnan(inhale_np).any() or np.isnan(exhale_np).any():
            return f"Skipped {patient_id}: NaN value detected in images."
        
        # 4. Save the processed arrays as .npy files
        np.save(inhale_dir / f"{patient_id}.npy", inhale_np)
        np.save(exhale_dir / f"{patient_id}.npy", exhale_np)
        np.save(inhale_mask_dir / f"{patient_id}.npy", inhale_mask_np)
        np.save(exhale_mask_dir / f"{patient_id}.npy", exhale_mask_np)
        
        return None  # Success
    
    except Exception as e:
        return f"Error processing {patient_id}: {e}"

def main():
    parser = argparse.ArgumentParser(description="Preprocess COPDGene CT Scans and Masks with MONAI")
    parser.add_argument(
        '--subset_frac', type=float, default=1.0, help="Fraction of the dataset to process (e.g., 0.1 for 10%)"
    )
    parser.add_argument(
        '--num_workers',
        type=int,
        default=max(1, multiprocessing.cpu_count() // 2),
        help="Number of parallel workers.",
    )
    opt = parser.parse_args()

    # --- Create the required directory structure ---
    print(f"Setting up output directories in {OUTPUT_ROOT}...")
    inhale_dir = OUTPUT_ROOT / "inhale"
    exhale_dir = OUTPUT_ROOT / "exhale"
    inhale_mask_dir = OUTPUT_ROOT / "masks" / "inhale"
    exhale_mask_dir = OUTPUT_ROOT / "masks" / "exhale"
    
    for d in [inhale_dir, exhale_dir, inhale_mask_dir, exhale_mask_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # --- Find all patient IDs ---
    all_files = list(RAW_DATA_ROOT.glob("*_INSP_image.nii.gz"))
    patient_ids = sorted([f.name.split('_')[0] for f in all_files])

    if not patient_ids:
        print(f"Error: No inhale scans found in {RAW_DATA_ROOT}.")
        return

    if opt.subset_frac < 1.0:
        num_patients = int(len(patient_ids) * opt.subset_frac)
        patient_ids = patient_ids[:num_patients]
        print(f"--- Processing a subset of {num_patients} patients ({opt.subset_frac * 100}%) ---")
    
    print(f"Found {len(patient_ids)} patient scan pairs. Starting preprocessing...")
    print(f"Using {opt.num_workers} parallel workers.")

    monai_transforms = get_monai_transforms()
    
    process_args = [
        (pid, monai_transforms, inhale_dir, exhale_dir, inhale_mask_dir, exhale_mask_dir) 
        for pid in patient_ids
    ]

    # --- Run multiprocessing pool ---
    error_count = 0
    with multiprocessing.Pool(processes=opt.num_workers) as pool:
        with tqdm(total=len(patient_ids), desc="Processing Patients") as pbar:
            for result in pool.imap_unordered(process_patient_pair, process_args):
                if result is not None:
                    print(f"\n{result}")
                    error_count += 1
                pbar.update(1)

    print("\n--- MONAI Preprocessing Complete (Images + Masks) ---")
    print(f"Successfully processed: {len(patient_ids) - error_count} sets.")
    print(f"Failed to process: {error_count} sets.")
    print(f"Output saved to: {OUTPUT_ROOT}")

if __name__ == "__main__":
    main()