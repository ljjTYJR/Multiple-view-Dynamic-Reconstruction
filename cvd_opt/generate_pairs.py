#!/usr/bin/env python3
"""
Helper script to generate image pairs file for flow preprocessing.
Supports various pairing strategies: sequential, all-pairs, custom intervals, etc.
"""

import argparse
import json
from pathlib import Path


def generate_sequential_pairs(image_list, interval=1):
    """Generate pairs of sequential images with given interval."""
    pairs = []
    for i in range(len(image_list) - interval):
        pairs.append((image_list[i], image_list[i + interval]))
    return pairs


def generate_multiscale_pairs(image_list, intervals=[1, 2, 4, 8, 15]):
    """Generate pairs at multiple temporal intervals."""
    pairs = []
    for interval in intervals:
        for i in range(len(image_list) - interval):
            pairs.append((image_list[i], image_list[i + interval]))
    return pairs


def generate_all_pairs(image_list):
    """Generate all possible pairs (N choose 2)."""
    pairs = []
    for i in range(len(image_list)):
        for j in range(i + 1, len(image_list)):
            pairs.append((image_list[i], image_list[j]))
    return pairs


def generate_window_pairs(image_list, window_size=5):
    """Generate pairs within a sliding window."""
    pairs = []
    for i in range(len(image_list)):
        for j in range(i + 1, min(i + window_size, len(image_list))):
            pairs.append((image_list[i], image_list[j]))
    return pairs


def generate_custom_pairs(image_list, indices_pairs):
    """
    Generate pairs from custom index pairs.

    Args:
        image_list: List of image paths
        indices_pairs: List of (i, j) index tuples
    """
    pairs = []
    for i, j in indices_pairs:
        if i < len(image_list) and j < len(image_list):
            pairs.append((image_list[i], image_list[j]))
    return pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate image pairs file for flow preprocessing')
    parser.add_argument('--image_dir', type=str, required=True, help='directory containing images')
    parser.add_argument('--pattern', type=str, default='*.png', help='glob pattern for images')
    parser.add_argument('--output', type=str, required=True, help='output pairs file path (.txt or .json)')
    parser.add_argument('--mode', type=str, default='sequential',
                        choices=['sequential', 'multiscale', 'all', 'window', 'custom'],
                        help='pairing strategy')
    parser.add_argument('--interval', type=int, default=1, help='interval for sequential mode')
    parser.add_argument('--intervals', type=int, nargs='+', default=[1, 2, 4, 8, 15],
                        help='intervals for multiscale mode')
    parser.add_argument('--window_size', type=int, default=5, help='window size for window mode')
    parser.add_argument('--custom_indices', type=str, help='JSON file with custom index pairs')
    args = parser.parse_args()

    # Load images
    image_dir = Path(args.image_dir)
    image_list = sorted(image_dir.glob(args.pattern))
    image_list = [str(img) for img in image_list]
    print(f'Found {len(image_list)} images in {image_dir}')

    # Generate pairs based on mode
    if args.mode == 'sequential':
        pairs = generate_sequential_pairs(image_list, args.interval)
        print(f'Generated {len(pairs)} sequential pairs (interval={args.interval})')

    elif args.mode == 'multiscale':
        pairs = generate_multiscale_pairs(image_list, args.intervals)
        print(f'Generated {len(pairs)} multiscale pairs (intervals={args.intervals})')

    elif args.mode == 'all':
        pairs = generate_all_pairs(image_list)
        print(f'Generated {len(pairs)} all-pairs combinations')

    elif args.mode == 'window':
        pairs = generate_window_pairs(image_list, args.window_size)
        print(f'Generated {len(pairs)} window pairs (window_size={args.window_size})')

    elif args.mode == 'custom':
        if not args.custom_indices:
            raise ValueError('--custom_indices required for custom mode')
        with open(args.custom_indices, 'r') as f:
            indices_pairs = json.load(f)
        pairs = generate_custom_pairs(image_list, indices_pairs)
        print(f'Generated {len(pairs)} custom pairs')

    # Save pairs
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == '.json':
        # Save as JSON
        pairs_data = [{'image1': p[0], 'image2': p[1]} for p in pairs]
        with open(output_path, 'w') as f:
            json.dump(pairs_data, f, indent=2)
        print(f'Saved pairs to {output_path} (JSON format)')
    else:
        # Save as text
        with open(output_path, 'w') as f:
            for img1, img2 in pairs:
                f.write(f'{img1} {img2}\n')
        print(f'Saved pairs to {output_path} (text format)')

    # Print sample pairs
    print('\nSample pairs (first 5):')
    for i, (img1, img2) in enumerate(pairs[:5]):
        print(f'  {i}: {Path(img1).name} -> {Path(img2).name}')
