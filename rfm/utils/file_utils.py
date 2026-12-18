"""Parallel file walker: collects paths ending in ``endwith`` (e.g. ``.zarr``); a matching
directory counts as one match and is not descended into."""

import os
from concurrent.futures import ThreadPoolExecutor


def _walk_single_dir(root_dir, endwith=".zarr"):
    results = []
    try:
        with os.scandir(root_dir) as it:
            for entry in it:
                name_lower = entry.name.lower()
                if entry.is_dir(follow_symlinks=False):
                    if name_lower.endswith(endwith):
                        results.append(entry.path)
                    else:
                        results.extend(_walk_single_dir(entry.path, endwith))
                elif name_lower.endswith(endwith):
                    results.append(entry.path)
    except (PermissionError, FileNotFoundError):
        pass
    return results


def walk_files(root_dir, endwith=".zarr", num_workers=8):
    results = []
    subdirs = []
    with os.scandir(root_dir) as it:
        for entry in it:
            name_lower = entry.name.lower()
            if name_lower.endswith(endwith):
                results.append(entry.path)
            elif entry.is_dir(follow_symlinks=False):
                subdirs.append(entry.path)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_walk_single_dir, d, endwith) for d in subdirs]
        for f in futures:
            results.extend(f.result())

    return results
