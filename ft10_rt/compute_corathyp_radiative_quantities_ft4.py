#!/usr/bin/env python

# This was developped by Mathieu Compiegne at HYGEOS

from __future__ import print_function, division, absolute_import
from builtins import range

# import os
# import sys
import numpy as np
import pylab as plt
# import h5py
import time
# from geoutils.daccess.ncutils import read_nc
import xarray as xr
# from scipy.interpolate import interp1d

from pyartdeco import pyartdeco_utils as pyartdeco
from pyartdeco.pyartdeco import run_artdeco

########################################
     
def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def skipcomment(f):
    pos = f.tell()
    tmp = f.readline()
    while tmp.startswith('#'):
        pos = f.tell()
        tmp = f.readline()
    f.seek(pos)

def tau_rayleigh(wvl, Psurf):
    # Hansen & Travis
    P0 = 1013.0
    return  Psurf / P0 * ( (84.35 / wvl**4.0) - (1.225 / wvl**5.0) + (1.4 / wvl**6.0) ) * 1e-4


def launch_artdeco(nstr, 
                   nmat,
                   kdis_model, 
                   wavel,
                   bandlist,
                   atm_file,
                   gas_ppmv, 
                   wvc,
                   o3,
                   psurf,
                   ptcle_def,
                   surf_alb,
                   geom,
                   data_dir):

    ###########################################
    # artdeco_in technical parameters structure   

    keywords  = ['nowarn', 'od_no_check']    
    mode      = 'kdis ' + kdis_model
    filters  = ['none']
    trunc_method  = "dm"
    nstreams_init = nstr
    rt_model      = "doad"
    corint        = True
    thermal       = False

    artdeco_in = pyartdeco.artdeco_in(keywords, mode, filters, wavel,        \
                                        trunc_method, nstreams_init, rt_model, \
                                        corint, thermal, nmat)
        
    ####################
    # read kdis coeff
    print(" read kdis...")
    if isinstance(bandlist, np.ndarray):
        kdis = pyartdeco.kdis_coeff(artdeco_in, data_dir+"kdis/"+kdis_model+"/", 'h5', extrapolate_PTC=True, channel_list=bandlist)
    elif bandlist == -1:
        kdis = pyartdeco.kdis_coeff(artdeco_in, data_dir+"kdis/"+kdis_model+"/", 'h5', extrapolate_PTC=True)

    ######################
    # load solar TOA flux
    print(" read solar irradiance...")
    if isinstance(bandlist, np.ndarray):
        solrad = pyartdeco.solar_irradiance(artdeco_in, file_path=data_dir+"kdis/"+kdis_model+"/kdis_"+kdis_model+".h5", file_format="h5_kdis", channel_list=bandlist)
    elif bandlist == -1:
        solrad = pyartdeco.solar_irradiance(artdeco_in, file_path=data_dir+"kdis/"+kdis_model+"/kdis_"+kdis_model+".h5", file_format="h5_kdis")
    
    ###############################
    #   set ptcle structure
    opt_interp = True
    wlref      = 0.55
    wlptcle    = [0.1, 100.0]
    print(" read cloud/aer optical properties...")
    ptcle_opt  = pyartdeco.ptcle_optical_properties(ptcle_def, artdeco_in.nstreams, wlptcle,  wlref, read_betal=True, opt_interp=opt_interp)
    print(" set cloud/aer structure...")
    ptcle      = pyartdeco.particle(artdeco_in, ptcle_def, ptcle_opt)    

    ########################
    # set surface structure
    name      = "none"
    family    = "lambert"
    kind      = "lambert"

    print(" set surface structure...")
    surface = pyartdeco.surface(name, family, kind, wl=surf_alb["wvl"], alb=surf_alb["alb"], interp=True)

    ########################
    #      Geometry
    sza = geom["sza"]
    vza = geom["vza"]
    raa = geom["raa"]  

    if len(sza)>1:
        print(" (launch_artdeco) ERROR : one SZA at a time ")
        exit()

    print(" set geometry structure...")
    geom = pyartdeco.geometry(sza, vza, raa)

    ####################
    #  load atmosphere
    wldepol  = np.array([0.1, 200.0]) # microns
    depol    = np.array([0.0279, 0.0279])

    ppmv=[]
    gas=[]
    for gg, vv in gas_ppmv.items():
        gas.append(gg)
        ppmv.append(vv)

    tau_ray = {"wvl":kdis.wvlband[0,:]}
    tau_ray["tau"] = tau_rayleigh(tau_ray["wvl"], psurf)
    
    print(" read/set atmosphere structure...")
    atmos = pyartdeco.atmosphere(artdeco_in, data_dir+"atm/", atm_file, 
                                 gas, ppmv, 'ascii', wldepol, depol, 
                                 tau_ray=tau_ray,
                                 P0 = psurf,
                                 interp=True, kdis=kdis, DU_o3=o3, water=wvc)

    # Calling ARTDECO
    # (nsza, 3, nalt_atm, nlambda)
    #  flux : down/up/directional down
    # rad  = np.zeros((artdeco.mcommon.nsza, artdeco.mcommon.nvza, artdeco.mcommon.nvaa, artdeco.mcommon.nmat, artdeco.mcommon.nlambda))
    # flux = np.zeros((artdeco.mcommon.nsza, 3, artdeco.mcommon.nalt_atm, artdeco.mcommon.nlambda))
    t0 = time.time()
    print("compute RT...")
    lamb, rad, rad_levels, flux, alt = run_artdeco(artdeco_in, atmos, surface, solrad, ptcle, geom, kdis=kdis, verbose=False)
    
    # Get indices in arr2 where elements of arr1 appear
    matching_indices = np.nonzero(np.isin(solrad.kdis_solrad_wvl, lamb))[0]
        
    F0     = solrad.kdis_solrad_F0[matching_indices]
    lambF0 = solrad.kdis_solrad_wvl[matching_indices]
    F0 = F0[np.argsort(lambF0)]
    fwhm = kdis.wvlband[2,:] -  kdis.wvlband[1,:]
    fwhm = fwhm[matching_indices][np.argsort(lambF0)]
    lambF0 = lambF0[np.argsort(lambF0)]

    # print(solrad.kdis_solrad_F0_unit)
    # exit()
    # if solrad.kdis_solrad_F0_unit=="W m-2":
    #     rad[:,:,:,:,:] = rad[:,:,:,:,:] /  fwhm[None,None,None,None,:]
    #     F0[:] = F0[:] /  fwhm[:]
    refl = np.pi * rad[:,:,:,:,:] / F0[None,None,None,None,:] / np.cos(sza*np.pi/180.0)[:,None,None,None,None] 
    # refl = rad[:,:,:,:,:] / np.cos(sza*np.pi/180.0)[:,None,None,None,None] 

    tottrans_down    = flux[0,0,-1,:] / flux[0, 2, 0, :] #  total  downwelling transmission at surface level
    directtrans_down = flux[0,2,-1,:] / flux[0, 2, 0, :] #  direct downwelling transmission at surface level
    diftrans_down    = tottrans_down - directtrans_down

    artdeco_run_time = time.time() - t0

    return artdeco_run_time, lamb, rad, refl, tottrans_down, directtrans_down, diftrans_down, alt



def get_single_spectrum(nstr, nmat, rho_s, bandlist, aot_, aer_frac, hum, wv, Psurf, sza_in, vza_in, raa_in, co2, ch4, o3, data_dir, file_path_opt, lut_path):

    atm_file = "atm_afgl_us62.dat"
    
    gas_ppmv={
            "o3":-1,
            "h2o":-1,
            "o2" :208997,
            "co2":co2,
            "ch4":ch4,
            "n2o":0.295686888,
            "no2":0.000271664, 
            "co" :0.1301,
            "n2" :779107.0603,
            "so2":0.000134973
            }

    if "cams" in file_path_opt:
        ptcle_def = [ 
            {"file_path":file_path_opt,  "name":"cams_49r1_bc"           , "tau":aot_*aer_frac["cams_49r1_bc"          ], "alt_distrib":"sh", "z":2.0, "humidity":0.0},
            {"file_path":file_path_opt,  "name":"cams_49r1_dust1"        , "tau":aot_*aer_frac["cams_49r1_dust1"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_dust2"        , "tau":aot_*aer_frac["cams_49r1_dust2"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_dust3"        , "tau":aot_*aer_frac["cams_49r1_dust3"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_nitrate_c"    , "tau":aot_*aer_frac["cams_49r1_nitrate_c"   ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_nitrate_f"    , "tau":aot_*aer_frac["cams_49r1_nitrate_f"   ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_om"           , "tau":aot_*aer_frac["cams_49r1_om"          ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_seasalt1"     , "tau":aot_*aer_frac["cams_49r1_seasalt1"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_seasalt2"     , "tau":aot_*aer_frac["cams_49r1_seasalt2"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_seasalt3"     , "tau":aot_*aer_frac["cams_49r1_seasalt3"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_soa_anthropo" , "tau":aot_*aer_frac["cams_49r1_soa_anthropo"], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_soa_bio"      , "tau":aot_*aer_frac["cams_49r1_soa_bio"     ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            {"file_path":file_path_opt,  "name":"cams_49r1_sulfate"      , "tau":aot_*aer_frac["cams_49r1_sulfate"     ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            ]
    elif "opac" in file_path_opt:
        ptcle_def = [ 
            {"file_path":file_path_opt,  "name":  list(aer_frac.keys())[0]         , "tau":aot_*aer_frac[list(aer_frac.keys())[0]], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            ]


    geom = {
        "sza":np.array([sza_in]),
        "vza":np.sort(vza_in)[::-1],
        'raa':np.sort(raa_in),
    }

    kdis_model = "hyps"
    wavel      = [-1, -1]
    
    if not isinstance(rho_s, list):
        return False
        
    if (0.0 in rho_s) and (1.0 in rho_s):
        do_salb_trans = True
    else:
        do_salb_trans = False

    artdeco_run_time = 0

    for irho, rho in enumerate(rho_s):

        surf_alb = {
            "wvl":np.array([0.1,100.]),
            "alb":np.array([rho, rho]),
                    }
        # rad = np.zeros((artdeco.mcommon.nsza, artdeco.mcommon.nvza, artdeco.mcommon.nvaa, artdeco.mcommon.nmat, artdeco.mcommon.nlambda))
        # flux     = np.zeros((artdeco.mcommon.nsza, 3, artdeco.mcommon.nalt_atm, artdeco.mcommon.nlambda))
        artdeco_run_time_, lamb_, rad_, refl_, tottrans_down_, dirtrans_down_, diftrans_down_, alt_ = launch_artdeco(nstr, nmat, kdis_model, 
                    wavel,
                    bandlist,
                    atm_file,
                    gas_ppmv, 
                    wv,
                    o3,
                    Psurf,
                    ptcle_def,
                    surf_alb,
                    geom,
                    data_dir )
        
        artdeco_run_time += artdeco_run_time_

        if irho == 0 :
            shap = refl_[0,:,:,0,:].shape
            # print(shap)
            rho_toa = np.full( (len(rho_s), shap[0], shap[1], shap[2] ), np.nan )
            # print(rho_toa.shape)
    
        rho_toa[irho,:,:,:] = np.copy(refl_[0,:,:,0,:])

        if do_salb_trans and rho==0.0:

            rho_atm       = np.copy(refl_[0,:,:,0,:])
            dirtrans_down = np.copy(dirtrans_down_)
            diftrans_down = np.copy(diftrans_down_)

        elif do_salb_trans and rho==1.0:

            diftrans_down_1 = np.copy(diftrans_down_)

    if do_salb_trans:

        s_alb         = (diftrans_down_1 - diftrans_down) / (diftrans_down_1 + dirtrans_down)  
        tau           = -np.cos(             geom["sza"] *np.pi / 180.0) * np.log(dirtrans_down[:])

        dirtrans_up   = np.zeros( ( len(geom["vza"]), len(lamb_) ) ) 
        for ivza, vza in enumerate(geom["vza"]):
            dirtrans_up[ivza,:] = np.exp( -tau * np.cos(vza*np.pi/180.0) )

        ind_rho_1 = find_nearest(rho_s, 1.0)
        diftrans_up   = np.zeros( ( len(geom["vza"]), len(geom["raa"]), len(lamb_) ) ) 
        for ivza, vza in enumerate(geom["vza"]):     
            for iraa, raa in enumerate(geom["raa"]):
                diftrans_up[ivza,iraa,:] =  ( (np.squeeze(rho_toa[ind_rho_1,ivza,iraa,:]) - rho_atm[ivza,iraa,:]) *  (1.0 - s_alb[:]) / (dirtrans_down[:] + diftrans_down[:]) )  - dirtrans_up[ivza,:]

    aer_type_ = []
    aer_frac_ = []
    for kk,vv in aer_frac.items():
        aer_type_.append(kk)
        aer_frac_.append(vv)

    if do_salb_trans:
        ds = xr.Dataset(
        {
            "rho_atm":              (["vza", "raa", "wavelength"],   rho_atm),
            "rho_toa":              (["rho", "vza", "raa", "wavelength"],   rho_toa),
            "s_alb":                ([              "wavelength"],   s_alb),
            "direct_trans_up":      (["vza"       , "wavelength"],   dirtrans_up),
            "direct_trans_down":    ([              "wavelength"],   dirtrans_down),
            "diffuse_trans_up":     (["vza", "raa", "wavelength"],   diftrans_up),
            "diffuse_trans_down":   ([              "wavelength"],   diftrans_down),
            "aer_frac":             (["aer_type"],                   aer_frac_),
        },
        coords={
            "rho"        : (["rho"], rho_s),
            "aer_type"   : (["aer_type"], aer_type_),
            "Psurf"      : (["Psurf"], [Psurf]),
            "CO2"        : (["CO2"], [co2]),
            "CH4"        : (["CH4"], [ch4]),
            "WV"         : (["WV"], [wv]),
            "sza"        : (["sza"], geom["sza"]),
            "vza"        : (["vza"], geom["vza"]),
            "raa"        : (["raa"], geom["raa"]),
            "wavelength" : (["wavelength"], lamb_),
            "bandlist"   : (["wavelength"], bandlist),
            "hum"        : (["hum"], [hum]),
            "aot"        : (["aot"], [aot_]),
        },
        )     
    else:
        ds = xr.Dataset(
        {
            "rho_toa":              (["rho", "vza", "raa", "wavelength"],   rho_toa),
            "aer_frac":             (["aer_type"],                   aer_frac_),
        },
        coords={
            "rho"        : (["rho"], rho_s),
            "aer_type"   : (["aer_type"], aer_type_),
            "Psurf"      : (["Psurf"], [Psurf]),
            "CO2"        : (["CO2"], [co2]),
            "CH4"        : (["CH4"], [ch4]),
            "WV"         : (["WV"], [wv]),
            "sza"        : (["sza"], geom["sza"]),
            "vza"        : (["vza"], geom["vza"]),
            "raa"        : (["raa"], geom["raa"]),
            "wavelength" : (["wavelength"], lamb_),
            "bandlist"   : (["wavelength"], bandlist),
            "hum"        : (["hum"], [hum]),
            "aot"        : (["aot"], [aot_]),
        },
        )     

    ds.attrs["computing_time"] = artdeco_run_time
    ds.attrs["n_stream"]       = nstr
    ds.attrs["atmos_prof"]     = atm_file

    ds.to_netcdf(lut_path)

    return True




    
if __name__=='__main__':

    print("Library file")
