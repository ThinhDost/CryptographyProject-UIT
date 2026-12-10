"""
MedMNIST PneumoniaMNIST Dataset Loader and Dirichlet Non-IID Hospital Partitioner.
Handles dataset acquisition, persistence, Dirichlet alpha=0.5 partitioning for 3 hospitals,
and optional export of preview PNG images. OOP Architecture.
"""

import sys
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from medmnist import PneumoniaMNIST

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.tv2_config import DATA_DIR, DatasetConfig, TrainingConfig


class HospitalPartition:
    """
    Representation of a single hospital's local partitioned dataset.
    Encapsulates hospital metadata, sample indices, and PyTorch DataLoader.
    """
    def __init__(
        self,
        hospital_id: str,
        hospital_name: str,
        indices: np.ndarray,
        labels: np.ndarray,
        dataset: Dataset,
        batch_size: int = TrainingConfig.BATCH_SIZE,
        shuffle: bool = True
    ):
        self.hospital_id = hospital_id
        self.hospital_name = hospital_name
        self.indices = indices
        self.labels = labels
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        self.subset = Subset(dataset, indices)
        self._calculate_distribution()

    def _calculate_distribution(self) -> None:
        """Calculate class distribution within this hospital's local partition."""
        unique, counts = np.unique(self.labels, return_counts=True)
        self.class_counts = dict(zip(unique.tolist(), counts.tolist()))
        self.num_samples = len(self.indices)

    def get_dataloader(self, batch_size: Optional[int] = None, shuffle: Optional[bool] = None) -> DataLoader:
        """Get PyTorch DataLoader for local hospital training."""
        b_size = batch_size if batch_size is not None else self.batch_size
        shuf = shuffle if shuffle is not None else self.shuffle
        return DataLoader(
            self.subset,
            batch_size=b_size,
            shuffle=shuf,
            num_workers=0,
            pin_memory=False
        )

    def summary(self) -> Dict:
        """Return structured summary of the hospital partition."""
        return {
            "hospital_id": self.hospital_id,
            "hospital_name": self.hospital_name,
            "num_samples": self.num_samples,
            "class_distribution": self.class_counts,
            "percentage_of_total": round(self.num_samples / DatasetConfig.TRAIN_SAMPLES * 100, 2)
        }


class MedMNISTDatasetManager:
    """
    Manager responsible for downloading, caching, and preprocessing PneumoniaMNIST.
    Uses medmnist library to verify all 5,856 images (28x28 grayscale).
    """
    def __init__(self, data_root: Path = DATA_DIR):
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        self.train_dataset: Optional[PneumoniaMNIST] = None
        self.val_dataset: Optional[PneumoniaMNIST] = None
        self.test_dataset: Optional[PneumoniaMNIST] = None

    def download_and_load(self) -> Tuple[Dataset, Dataset, Dataset]:
        """
        Download PneumoniaMNIST if not already cached and load train, val, test splits.
        Total dataset: 4,708 (train) + 524 (val) + 624 (test) = 5,856 samples.
        """
        self.train_dataset = PneumoniaMNIST(
            split='train',
            transform=self.transform,
            download=True,
            root=str(self.data_root)
        )
        self.val_dataset = PneumoniaMNIST(
            split='val',
            transform=self.transform,
            download=True,
            root=str(self.data_root)
        )
        self.test_dataset = PneumoniaMNIST(
            split='test',
            transform=self.transform,
            download=True,
            root=str(self.data_root)
        )
        return self.train_dataset, self.val_dataset, self.test_dataset

    def export_sample_images(self, output_dir: Optional[Path] = None, count_per_class: int = 20, scale: int = 1) -> Path:
        """
        Export sample PNG images for visual inspection on Windows Explorer.
        Args:
            output_dir: Destination folder. Defaults to data/samples.
            count_per_class: Number of sample images per class.
            scale: Integer upscale factor (e.g. 10 creates 280x280 PNGs via nearest neighbor).
        """
        if output_dir is None:
            output_dir = self.data_root / "samples"
        normal_dir = output_dir / "normal"
        pneumonia_dir = output_dir / "pneumonia"
        normal_dir.mkdir(parents=True, exist_ok=True)
        pneumonia_dir.mkdir(parents=True, exist_ok=True)

        if self.train_dataset is None:
            self.download_and_load()

        imgs = self.train_dataset.imgs
        labels = self.train_dataset.labels.squeeze()

        normal_count = 0
        pneumonia_count = 0
        for img_arr, label in zip(imgs, labels):
            img = Image.fromarray(img_arr.astype(np.uint8))
            if scale > 1:
                img = img.resize((28 * scale, 28 * scale), resample=Image.Resampling.NEAREST)
            if label == 0 and normal_count < count_per_class:
                img.save(normal_dir / f"normal_{normal_count:03d}.png")
                normal_count += 1
            elif label == 1 and pneumonia_count < count_per_class:
                img.save(pneumonia_dir / f"pneumonia_{pneumonia_count:03d}.png")
                pneumonia_count += 1
            if normal_count >= count_per_class and pneumonia_count >= count_per_class:
                break

        print(f"[SUCCESS] Exported {normal_count} Normal and {pneumonia_count} Pneumonia PNGs (size {28*scale}x{28*scale}) -> {output_dir}")
        return output_dir


class HospitalCohortManager:
    """
    Orchestrator for partitioning the PneumoniaMNIST *train split* (4,708 images) among 3 hospitals:
      1. Bệnh viện Bạch Mai (Hà Nội): 1,930 samples (41%)
      2. Bệnh viện Chợ Rẫy (TP.HCM): 1,930 samples (41%)
      3. Bệnh viện TW Huế (Thừa Thiên Huế): 848 samples (18%, remainder)

    The val split (524) and test split (624) are never assigned to any hospital:
    val is the held-out validation set, test is the final evaluation set.
    Quota of hospital k: n_k = round(p_k * N_train) for k < K, the last hospital gets the remainder.

    Uses Dirichlet Distribution (alpha = 0.5) to introduce realistic Non-IID label skew.
    """
    HOSPITAL_METADATA = {
        "hospital_bach_mai": {
            "name": "Bệnh viện Bạch Mai (Hà Nội)",
            "target_proportion": 0.41,
        },
        "hospital_cho_ray": {
            "name": "Bệnh viện Chợ Rẫy (TP.HCM)",
            "target_proportion": 0.41,
        },
        "hospital_hue": {
            "name": "Bệnh viện Trung ương Huế (Thừa Thiên Huế)",
            "target_proportion": 0.18,
        }
    }

    def __init__(
        self,
        dataset_manager: MedMNISTDatasetManager,
        alpha: float = DatasetConfig.DIRICHLET_ALPHA,
        seed: int = DatasetConfig.DEFAULT_SEED
    ):
        self.dataset_manager = dataset_manager
        self.alpha = alpha
        self.seed = seed
        self.partitions: Dict[str, HospitalPartition] = {}

    def partition_cohort(self) -> Dict[str, HospitalPartition]:
        """
        Partition the train split across 3 hospitals using Dirichlet alpha = 0.5.
        Guarantees exact target sample allocations while introducing Non-IID label skew.
        Partition indices refer to positions in the official MedMNIST train split, so
        val/test images can never appear in any hospital's local data.
        """
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        if self.dataset_manager.train_dataset is None:
            self.dataset_manager.download_and_load()

        train_ds = self.dataset_manager.train_dataset

        all_imgs = np.asarray(train_ds.imgs)
        all_labels = np.asarray(train_ds.labels).squeeze()

        class UnifiedPneumoniaDataset(Dataset):
            def __init__(self, imgs: np.ndarray, labels: np.ndarray, transform):
                self.imgs = imgs
                self.labels = labels
                self.transform = transform
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                img = self.imgs[idx]
                label = int(self.labels[idx])
                img_tensor = torch.from_numpy(img).float().unsqueeze(0) / 255.0
                img_tensor = (img_tensor - 0.5) / 0.5
                return img_tensor, torch.tensor(label, dtype=torch.long)

        unified_dataset = UnifiedPneumoniaDataset(all_imgs, all_labels, self.dataset_manager.transform)
        n_total = len(all_labels)
        assert n_total == DatasetConfig.TRAIN_SAMPLES, f"Expected {DatasetConfig.TRAIN_SAMPLES} train samples, got {n_total}"

        # Hospital allocations from target proportions over the train split:
        # Bach Mai: 1,930 (41%), Cho Ray: 1,930 (41%), TW Hue: 848 (remainder, 18%)
        h_ids = list(self.HOSPITAL_METADATA.keys())
        quotas = [int(round(self.HOSPITAL_METADATA[h]["target_proportion"] * n_total)) for h in h_ids[:-1]]
        quotas.append(n_total - sum(quotas))
        num_classes = len(np.unique(all_labels))
        global_priors = np.bincount(all_labels) / len(all_labels)

        # Class pools
        c_pools = [np.random.permutation(np.where(all_labels == c)[0]).tolist() for c in range(num_classes)]

        # Sample Dirichlet label distribution for each hospital
        client_priors = np.random.dirichlet(self.alpha * 5 * global_priors, size=len(h_ids))

        # Guarantee minimum floor of samples per class (100) to ensure stable local training
        min_c = 100
        hospital_indices = [[] for _ in range(len(h_ids))]
        for i in range(len(h_ids)):
            for c in range(num_classes):
                hospital_indices[i].extend(c_pools[c][:min_c])
                c_pools[c] = c_pools[c][min_c:]

        # Fill Bach Mai and Cho Ray according to their Dirichlet sampled class distributions
        rem_quotas = [quotas[i] - min_c * num_classes for i in range(len(h_ids))]
        for i in range(len(h_ids) - 1):
            target = rem_quotas[i]
            p = client_priors[i]
            c0_want = int(round(target * p[0]))
            c0_want = max(0, min(c0_want, len(c_pools[0])))
            c1_want = target - c0_want
            if c1_want > len(c_pools[1]):
                c1_want = len(c_pools[1])
                c0_want = target - c1_want

            hospital_indices[i].extend(c_pools[0][:c0_want])
            c_pools[0] = c_pools[0][c0_want:]
            hospital_indices[i].extend(c_pools[1][:c1_want])
            c_pools[1] = c_pools[1][c1_want:]

        # Remaining samples allocated to TW Hue (848 samples)
        hospital_indices[2].extend(c_pools[0])
        hospital_indices[2].extend(c_pools[1])

        # Disjointness and coverage guard: every train index used exactly once.
        flat = np.concatenate([np.asarray(h, dtype=np.int64) for h in hospital_indices])
        assert len(flat) == n_total and len(np.unique(flat)) == n_total, "Hospital partitions overlap or miss samples"

        # Build HospitalPartition objects
        for i, h_id in enumerate(h_ids):
            h_indices = np.array(hospital_indices[i])
            h_labels = all_labels[h_indices]
            meta = self.HOSPITAL_METADATA[h_id]
            self.partitions[h_id] = HospitalPartition(
                hospital_id=h_id,
                hospital_name=meta["name"],
                indices=h_indices,
                labels=h_labels,
                dataset=unified_dataset,
                batch_size=TrainingConfig.BATCH_SIZE
            )

        return self.partitions

    def get_hospital_partition(self, hospital_id: str) -> HospitalPartition:
        """Retrieve partition for a specific hospital."""
        if hospital_id not in self.partitions:
            raise KeyError(f"Hospital ID '{hospital_id}' not found in partitioned cohort.")
        return self.partitions[hospital_id]

    def get_val_dataloader(self, batch_size: int = 64) -> DataLoader:
        """Return held-out validation DataLoader (524 val images, never used for training)."""
        if self.dataset_manager.val_dataset is None:
            self.dataset_manager.download_and_load()
        return DataLoader(
            self.dataset_manager.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

    def get_test_dataloader(self, batch_size: int = 64) -> DataLoader:
        """Return standard held-out evaluation DataLoader (624 test images)."""
        if self.dataset_manager.test_dataset is None:
            self.dataset_manager.download_and_load()
        return DataLoader(
            self.dataset_manager.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

    def print_cohort_report(self) -> None:
        """Display academic summary table of the hospital cohort distribution."""
        print("=" * 80)
        print(f"HOSPITAL FEDERATED COHORT REPORT (DIRICHLET alpha={self.alpha})")
        print("=" * 80)
        total_samples = 0
        for h_id, partition in self.partitions.items():
            summary = partition.summary()
            total_samples += summary["num_samples"]
            h_name = summary['hospital_name'].encode('ascii', errors='backslashreplace').decode('ascii')
            print(f"- {h_name} [{h_id}]:")
            print(f"    Samples: {summary['num_samples']} ({summary['percentage_of_total']}%)")
            print(f"    Class Distribution (0: Normal, 1: Pneumonia): {summary['class_distribution']}")
        print(f"TOTAL DATASET SAMPLES: {total_samples}")
        print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedMNIST PneumoniaMNIST Loader & Dirichlet Partitioner")
    parser.add_argument("--export-samples", action="store_true", help="Export preview PNG images to data/samples")
    parser.add_argument("--scale", type=int, default=1, help="Upscale factor for exported PNGs (e.g. --scale 10 for 280x280)")
    args = parser.parse_args()

    manager = MedMNISTDatasetManager()
    manager.download_and_load()

    cohort = HospitalCohortManager(dataset_manager=manager)
    cohort.partition_cohort()
    cohort.print_cohort_report()

    if args.export_samples:
        manager.export_sample_images(scale=args.scale)
