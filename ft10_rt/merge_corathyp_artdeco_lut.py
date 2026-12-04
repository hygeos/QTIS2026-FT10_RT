import xarray as xr



if __name__=='__main__':

    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/like_sos/"
    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/full_surf_refl/"
    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/extended_lut/"
    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4/"
    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_desert/"
    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_cont_avg/"
    
    # ds = xr.open_mfdataset(
    #     dir_out+"lut_get_surfrefl_*.nc",
    #     combine="by_coords"
    # )
    # print(ds)
    # ds.to_netcdf(dir_out+"lut_get_surfrefl.nc")

    ds = xr.open_mfdataset(
        dir_out+"lut_get_h2o_*.nc",
        combine="by_coords"
    )
    print(ds)
    ds.to_netcdf(dir_out+"lut_get_h2o.nc")

    # ds = xr.open_mfdataset(
    #     dir_out+"lut_get_aot_*.nc",
    #     combine="by_coords"
    # )
    # print(ds)
    # ds.to_netcdf(dir_out+"lut_get_aot.nc")

    