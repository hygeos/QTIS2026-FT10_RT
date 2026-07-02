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
    
   rho  =1.0
   WV   =2.23
   Psurf=1007.0
   vza  =12.86
   raa  =285.0

   a = np.squeeze(ds_get_surfrefl_artdeco.rho_toa.sel(rho=rho, WV=WV, Psurf=Psurf, vza=vza, raa=raa, method="nearest").values) - np.squeeze(ds_get_surfrefl_artdeco.rho_atm.sel(WV=WV, Psurf=Psurf, vza=vza, raa=raa, method="nearest").values) 
   plt.figure()
   plt.title("a - ARTDECO")
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
                a,
             )
   plt.xlim([0.4, 1.2])
   plt.savefig("figures_test_tdifup/a.png")

   b = (1.0 - ds_get_surfrefl_artdeco.s_alb.sel(WV=WV, Psurf=Psurf, method="nearest").values) / ( ds_get_surfrefl_artdeco.direct_trans_down.sel(WV=WV, Psurf=Psurf, method="nearest").values + ds_get_surfrefl_artdeco.diffuse_trans_down.sel(WV=WV, Psurf=Psurf, method="nearest").values ) 
   plt.figure()
   plt.title("b - ARTDECO")
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
                b,
             )
   plt.xlim([0.4, 1.2])
   plt.savefig("figures_test_tdifup/b.png")


   plt.figure()
   plt.title("ARTDECO")
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
                a*b,
             label="a x b")
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
                ds_get_surfrefl_artdeco.direct_trans_up.sel(WV=WV, Psurf=Psurf, vza=vza, method="nearest").values,
             label="direct trans up")
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
                a*b - ds_get_surfrefl_artdeco.direct_trans_up.sel(WV=WV, Psurf=Psurf, vza=vza, method="nearest").values,
             label="(a x b) - direct trans up")    
   plt.plot(ds_get_surfrefl_artdeco.wavelength.values, 
            ds_get_surfrefl_artdeco.diffuse_trans_up.sel(WV=WV, Psurf=Psurf, vza=vza, raa=raa, method="nearest").values, "--", 
            label="diffuse trans up")         
   plt.xlim([0.4, 1.2])
   plt.legend()
   plt.savefig("figures_test_tdifup/diffusetransup.png")

   # READ SOSABS LUTs
   lut_dir = "CORATHYP_LUT_DATA/LUTS/"
   ds_get_surfrefl_refl_atm  = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_refl_atm.nc")
   ds_get_surfrefl_satm      = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_satm.nc")
   ds_get_surfrefl_refl      = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_refl.nc")
   ds_get_surfrefl_tdif_dwn  = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdif_dwn.nc")
   ds_get_surfrefl_tdif_up   = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdif_up.nc")
   ds_get_surfrefl_tdir_down = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdir_down.nc")
   ds_get_surfrefl_tdir_up   = xr.open_dataset(lut_dir+"AERcams_AOT0.010_PSURF1005.93-1022.14_VAP0.09-6.00_OZ261.84_lut_tdir_up.nc")
   # print(ds_get_surfrefl_satm)
   # print(ds_get_surfrefl_refl)
   # print(ds_get_surfrefl_refl_atm)
   print(ds_get_surfrefl_tdir_up)

   a_sos = np.squeeze(ds_get_surfrefl_refl.__xarray_dataarray_variable__.sel(rho=rho, u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest").values) - np.squeeze(ds_get_surfrefl_refl_atm["reflectance atmospherique"].sel(u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest").values) 
   plt.figure()
   plt.title("a - SOS")
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
                a_sos,
             )
   plt.xlim([0.4, 1.2])
   plt.savefig("figures_test_tdifup/a_sos.png")

   b_sos = (1.0 - np.squeeze(ds_get_surfrefl_satm.__xarray_dataarray_variable__.sel(u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest")).values) / (np.squeeze(ds_get_surfrefl_tdir_down["__xarray_dataarray_variable__"].sel(u_h2o=WV, vza=vza, rel_azi=raa, psurf=Psurf, method="nearest").values) + np.squeeze(ds_get_surfrefl_tdif_dwn["__xarray_dataarray_variable__"].sel(u_h2o=WV, vza=vza, rel_azi=raa, psurf=Psurf , method="nearest").values) )
   plt.figure()
   plt.title("b - SOS")
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
                b_sos,
             )
   plt.xlim([0.4, 1.2])
   plt.savefig("figures_test_tdifup/b_sos.png")

   plt.figure()
   plt.title("SOS")
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
                a_sos*b_sos,
             label="a x b")
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
                np.squeeze(ds_get_surfrefl_tdir_up.__xarray_dataarray_variable__.sel(u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest").values),
             label="direct trans up")
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
                a_sos*b_sos - np.squeeze(ds_get_surfrefl_tdir_up.__xarray_dataarray_variable__.sel(u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest").values),
             label="(a x b) - direct trans up")             
   plt.plot(ds_get_surfrefl_refl_atm.lambda_eq.values, 
               np.squeeze(ds_get_surfrefl_tdif_up.__xarray_dataarray_variable__.sel(u_h2o=WV, psurf=Psurf, vza=vza, rel_azi=raa, method="nearest").values), "--",
             label="diffuse trans. up")             
   plt.xlim([0.4, 1.2])
   plt.legend()
   plt.savefig("figures_test_tdifup/diffusetransup_sos.png")
