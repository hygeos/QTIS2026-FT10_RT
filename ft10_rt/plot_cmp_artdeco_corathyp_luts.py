import xarray as xr

import matplotlib
matplotlib.rcParams.update({'font.size': 15})
import matplotlib.pyplot as plt

import numpy as np

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

if __name__=='__main__':

    # READ ARTDECO LUTs
    ds_get_surfrefl_artdeco  = xr.open_dataset("/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/like_sos/lut_get_surfrefl.nc")
    print(ds_get_surfrefl_artdeco)
    
    # READ SOSABS LUTs
    lut_dir = "CORATHYP_LUT_DATA/LUTS/"
    ds_get_surfrefl_refl_atm  = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_refl_atm.nc")
    ds_get_surfrefl_satm      = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_satm.nc")
    ds_get_surfrefl_refl      = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_refl.nc")
    ds_get_surfrefl_tdif_dwn  = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdif_dwn.nc")
    ds_get_surfrefl_tdif_up   = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdif_up.nc")
    ds_get_surfrefl_tdir_down = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdir_down.nc")
    ds_get_surfrefl_tdir_up   = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdir_up.nc")


    plt.figure()
    plt.plot(ds_get_surfrefl_satm.lambda_eq.values, np.squeeze(ds_get_surfrefl_satm["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.s_alb.sel(WV=2.23, Psurf=1007.0, method="nearest").values), label="ARTDECO")
    plt.title("Spherical albedo")
    plt.legend(loc="best")
    plt.savefig("salb_surfrefl.png")

    plt.figure()
    plt.plot(ds_get_surfrefl_tdif_dwn.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdif_dwn["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0 , method="nearest").values), "--", label="SOSABS down")
    plt.plot(ds_get_surfrefl_tdif_up.lambda_eq.values,  np.squeeze(ds_get_surfrefl_tdif_up["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS up")
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.diffuse_trans_down.sel(WV=2.23, Psurf=1007.0, method="nearest").values), "--", label="ARTDECO down")    
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.diffuse_trans_up.sel(WV=2.23, Psurf=1007.0, vza=10.63, raa=285., method="nearest").values), label="ARTDECO up")    
    plt.title("Diffuse transmission")
    plt.legend(loc="best")
    plt.savefig("tdiff_surfrefl.png")

    plt.figure()
    plt.plot(ds_get_surfrefl_tdir_down.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdir_down["__xarray_dataarray_variable__"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), "--", label="SOSABS down")
    plt.plot(ds_get_surfrefl_tdir_up.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdir_up["__xarray_dataarray_variable__"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS up")
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.direct_trans_down.sel(WV=2.23, Psurf=1007.0, method="nearest").values), "--", label="ARTDECO down")
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.direct_trans_up.sel(WV=2.23, Psurf=1007.0, vza=10.63, method="nearest").values), label="ARTDECO up")
    plt.title("Direct transmission")
    plt.legend(loc="best")
    plt.savefig("tdir_surfrefl.png")

    plt.figure()
    plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, np.squeeze(ds_get_surfrefl_refl_atm["reflectance atmospherique"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.rho_atm.sel(WV=2.23, Psurf=1007.0, vza=10.63, raa=285.0, method="nearest").values), label="ARTDECO")
    plt.title("atmospheric reflectance")
    plt.legend(loc="best")
    plt.savefig("rho_atm_surfrefl.png")

    plt.figure()
    plt.plot(ds_get_surfrefl_refl.lambda_eq.values, np.squeeze(ds_get_surfrefl_refl["__xarray_dataarray_variable__"].interp(rho=1.0, u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")    
    plt.plot(ds_get_surfrefl_artdeco.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco.rho_toa.sel(rho=1,WV=2.23, Psurf=1007.0, vza=10.63, raa=285.0, method="nearest").values), label="ARTDECO, rho=1")
    plt.title("TOA reflectance")
    plt.legend(loc="best")
    plt.savefig("rho_toa_surfrefl.png")

    for xrange in [ [0.4, 0.9], [1.0, 2.3] ] :

        ds_get_surfrefl_artdeco_ = ds_get_surfrefl_artdeco.sel(wavelength=slice(xrange[0], xrange[1])) 

        # print(ds_get_surfrefl_refl_atm)

        x1 = ds_get_surfrefl_satm.lambdac.values[find_nearest(ds_get_surfrefl_satm.lambda_eq.values, xrange[0])]
        x2 = ds_get_surfrefl_satm.lambdac.values[find_nearest(ds_get_surfrefl_satm.lambda_eq.values, xrange[1])]
        ds_get_surfrefl_refl_atm_  = ds_get_surfrefl_refl_atm.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_satm_      = ds_get_surfrefl_satm.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_refl_      = ds_get_surfrefl_refl.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_tdif_dwn_  = ds_get_surfrefl_tdif_dwn.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_tdif_up_   = ds_get_surfrefl_tdif_up.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_tdir_down_ = ds_get_surfrefl_tdir_down.sel(lambdac=slice(x1, x2)) 
        ds_get_surfrefl_tdir_up_   = ds_get_surfrefl_tdir_up.sel(lambdac=slice(x1, x2)) 

        plt.figure()
        plt.plot(ds_get_surfrefl_satm_.lambda_eq.values, np.squeeze(ds_get_surfrefl_satm_["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.s_alb.sel(WV=2.23, Psurf=1007.0, method="nearest").values), label="ARTDECO")
        plt.title("Spherical albedo")
        plt.legend(loc="best")
        plt.savefig("salb_surfrefl_zoom_%4.2f-%4.2f.png"%(xrange[0], xrange[1]))

        plt.figure()
        plt.plot(ds_get_surfrefl_tdif_dwn_.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdif_dwn_["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0 , method="nearest").values), "--", label="SOSABS down")
        plt.plot(ds_get_surfrefl_tdif_up_.lambda_eq.values,  np.squeeze(ds_get_surfrefl_tdif_up_["__xarray_dataarray_variable__"].sel(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS up")
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.diffuse_trans_down.sel(WV=2.23, Psurf=1007.0, method="nearest").values), "--", label="ARTDECO down")    
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.diffuse_trans_up.sel(WV=2.23, Psurf=1007.0, vza=10.63, raa=285., method="nearest").values), label="ARTDECO up")    
        plt.title("Diffuse transmission")
        plt.legend(loc="best")
        plt.savefig("tdiff_surfrefl_zoom_%4.2f-%4.2f.png"%(xrange[0], xrange[1]))

        plt.figure()
        plt.plot(ds_get_surfrefl_tdir_down_.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdir_down_["__xarray_dataarray_variable__"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), "--",label="SOSABS down")
        plt.plot(ds_get_surfrefl_tdir_up_.lambda_eq.values, np.squeeze(ds_get_surfrefl_tdir_up_["__xarray_dataarray_variable__"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS up")
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.direct_trans_down.sel(WV=2.23, Psurf=1007.0, method="nearest").values), "--", label="ARTDECO down")
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.direct_trans_up.sel(WV=2.23, Psurf=1007.0, vza=10.63, method="nearest").values), label="ARTDECO up")
        plt.title("Direct transmission")
        plt.legend(loc="best")
        plt.savefig("tdir_surfrefl_zoom_%4.2f-%4.2f.png"%(xrange[0], xrange[1]))

        plt.figure()
        plt.plot(ds_get_surfrefl_refl_atm_.lambda_eq.values, np.squeeze(ds_get_surfrefl_refl_atm_["reflectance atmospherique"].interp(u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.rho_atm.sel(WV=2.23, Psurf=1007.0, vza=10.63, raa=285.0, method="nearest").values), label="ARTDECO")
        plt.title("atmospheric reflectance")
        plt.legend(loc="best")
        plt.savefig("rho_atm_surfrefl_zoom_%4.2f-%4.2f.png"%(xrange[0], xrange[1]))

        plt.figure()
        plt.plot(ds_get_surfrefl_refl_.lambda_eq.values, np.squeeze(ds_get_surfrefl_refl_["__xarray_dataarray_variable__"].interp(rho=1.0, u_h2o=2.23, vza=10.63, rel_azi=285., psurf=1007.0, method="nearest").values), label="SOSABS")    
        plt.plot(ds_get_surfrefl_artdeco_.wavelength.values, np.squeeze(ds_get_surfrefl_artdeco_.rho_toa.sel(rho=1,WV=2.23, Psurf=1007.0, vza=10.63, raa=285.0, method="nearest").values), label="ARTDECO, rho=1")
        plt.title("TOA reflectance")
        plt.legend(loc="best")
        plt.savefig("rho_toa_surfrefl_zoom_%4.2f-%4.2f.png"%(xrange[0], xrange[1]))

    #####################################################################################################################################################
    #####################################################################################################################################################

    # ds_get_aot_refl_atm        = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_refl_atm.nc")
    # ds_get_aot_satm            = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_satm.nc")
    # ds_get_aot_tdif_down_integ = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_tdif_down_integ.nc")
    # ds_get_aot_tdif_up_integ   = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_tdif_up_integ.nc")
    # ds_get_aot_tdir_down_integ = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_tdir_down_integ.nc")
    # ds_get_aot_tdir_up_integ   = xr.open_dataset(lut_dir+"AEROSOLS_cams_AOT_0.025_tdir_up_integ.nc")

    # print(ds_get_aot_refl_atm)   
    # print(ds_get_aot_refl_atm.u_h2o) 
    # print(ds_get_aot_refl_atm.u_co2)
    # print(ds_get_aot_refl_atm.lambdac)
    # print(ds_get_aot_refl_atm.lambda_eq.values)
    # print(ds_get_aot_refl_atm["reflectance atmospherique"].sel(psurf = 1007, aot = 0.8, vza = 10.63, rel_azi = 285.0, method="nearest").values)

    # print(ds_get_aot_satm)
    # print(ds_get_aot_satm.lambda_eq.values)
    # print(ds_get_aot_satm["__xarray_dataarray_variable__"].sel(psurf = 1007, aot = 0.8, vza = 10.63, rel_azi = 285.0, method="nearest").values)

    # print(ds_get_aot_satm)

    # ds_get_wv = xr.open_dataset(lut_dir+"LUT_H2O_ENMAP01-____L1C-DT0000055123_20231224T111709Z_002_V010502_20250130T104545Z.nc")
    # print(ds_get_wv)
