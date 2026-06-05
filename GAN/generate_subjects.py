import argparse
from pathlib import Path

import numpy as np
import torch

from gan_model import GANConfig, train_class_wgan
from subject_loader import class_view, load_subject_mat, select_class_matrix


def parse_subjects(value):
    subjects = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            subjects.extend(range(int(start), int(end) + 1))
        else:
            subjects.append(int(part))
    return list(dict.fromkeys(subjects))


def build_config(args):
    return GANConfig(
        n_epochs=args.n_epochs,
        lr=args.lr,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )


def generate_subject(subject_id, prefix, args, device):
    subject = load_subject_mat(args.input_dir, subject_id, prefix=prefix, channel_count=args.channels)
    config = build_config(args)
    output_dir = Path(args.output_dir) / f"s class {1 if prefix == 'MDD' else 0}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for class_id in args.classes:
        class_data = class_view(subject, class_id)
        if class_data is None:
            print(f"{prefix}_S{subject_id}: no samples for class {class_id}, skipped")
            continue

        data, csp_data, _ = class_data
        generated = train_class_wgan(
            data,
            csp_data,
            select_class_matrix(subject.cov, class_id),
            select_class_matrix(subject.dis_mean, class_id),
            select_class_matrix(subject.dis_std, class_id),
            select_class_matrix(subject.p_matrix, class_id),
            select_class_matrix(subject.b_matrix, class_id),
            subject.w_projection,
            config,
            device=device,
        )

        save_path = output_dir / f"S{subject_id}_class{class_id}_19.npy"
        np.save(save_path, generated)
        print(f"saved {save_path} shape={generated.shape}")


def main():
    parser = argparse.ArgumentParser(description="Generate subject-wise CSGAN EEG samples")
    parser.add_argument("--input_dir", default="for_gan_mat_19")
    parser.add_argument("--output_dir", default="generated_data")
    parser.add_argument("--prefix", choices={"H", "MDD"}, required=True)
    parser.add_argument("--subjects", required=True, type=parse_subjects, help="Example: 1,2,5 or 1-24")
    parser.add_argument("--classes", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--channels", type=int, default=19)
    parser.add_argument("--gpu", default="0", help="GPU index, or -1 for CPU")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--n_epochs", type=int, default=1650)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--latent_dim", type=int, default=1600)
    parser.add_argument("--samples_per_class", type=int, default=0)
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available() and str(args.gpu) != "-1"
    device = torch.device("cuda" if use_cuda else "cpu")

    for subject_id in args.subjects:
        generate_subject(subject_id, args.prefix, args, device)


if __name__ == "__main__":
    main()
