import argparse
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_dir")
    parser.add_argument("generated_dir")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        from .metrics import calculate_fid_given_paths
    except ImportError:
        from metrics import calculate_fid_given_paths
    fid_value = calculate_fid_given_paths(
        [args.reference_dir, args.generated_dir], img_size=256, batch_size=64
    )
    print("FID:", fid_value)
    return fid_value


if __name__ == "__main__":
    main(sys.argv[1:])
