import os
import glob
# import numpy as np
import xarray as xr
# import matplotlib.pyplot as plt

if __name__=='__main__':

    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/training/"

    if os.path.isfile(dir_out+"sample_nn_training.nc"):

        print("file %s already exists"%(dir_out+"sample_nn_training.nc"))

    else:                  

        # Sum computing_time from all files before concatenating
        files = sorted(glob.glob(dir_out + "sample_*.nc"))
        total_computing_time = 0.0
        for f in files:
            with xr.open_dataset(f) as tmp:
                total_computing_time += tmp.attrs.get("computing_time", 0.0)

        ds = xr.open_mfdataset(
            dir_out+"sample_*.nc",
            combine="nested",
            concat_dim="isamp"
        )
        ds.attrs["computing_time"] = total_computing_time
        print(ds)
        ds.to_netcdf(dir_out+"sample_nn_training.nc")
