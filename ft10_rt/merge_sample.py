import os
import glob
# import numpy as np
import xarray as xr
# import matplotlib.pyplot as plt

if __name__=='__main__':

    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/bangkok/training/"

    splittting={
        "train":0.8,
        "test":0.1,
        "val":0.1,
    }

    # Check if all split files already exist
    split_files = [f"sample_nn_training_{split}.nc" for split in splittting.keys()]
    if all(os.path.isfile(dir_out + f) for f in split_files):
        print("All split files already exist in %s" % dir_out)
    else:
        # Sum computing_time from all files before concatenating
        files = sorted(glob.glob(dir_out + "sample_*.nc"))
        total_computing_time = 0.0
        for f in files:
            with xr.open_dataset(f) as tmp:
                total_computing_time += tmp.attrs.get("computing_time", 0.0)

        ds = xr.open_mfdataset(
            dir_out + "sample_*.nc",
            combine="nested",
            concat_dim="isamp"
        )
        ds.attrs["computing_time"] = total_computing_time
        print(ds)

        # Split dataset according to splitting dictionary
        total_samples = len(ds["isamp"])
        print(f"Total samples: {total_samples}")

        split_datasets = {}
        start_idx = 0
        for split_name, ratio in splittting.items():
            count = int(total_samples * ratio)
            if split_name == list(splittting.keys())[-1]:
                # Last split gets remaining samples to avoid rounding errors
                count = total_samples - start_idx
            end_idx = start_idx + count
            split_ds = ds.isel(isamp=slice(start_idx, end_idx))
            split_datasets[split_name] = split_ds
            print(f"  {split_name}: {count} samples (indices {start_idx}-{end_idx - 1})")
            start_idx = end_idx

        # Save each split to a separate file
        for split_name, split_ds in split_datasets.items():
            outpath = dir_out + f"sample_nn_training_{split_name}.nc"
            split_ds.to_netcdf(outpath)
            print(f"Saved: {outpath}")
