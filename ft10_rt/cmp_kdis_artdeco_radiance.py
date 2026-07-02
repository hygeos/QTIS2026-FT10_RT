#!/usr/bin/env python

# This was developped by Mathieu Compiegne at HYGEOS

from __future__ import print_function, division, absolute_import
from builtins import range

# import os
# import sys
import numpy as np
import pylab as plt
import h5py
import time
from geoutils.daccess.ncutils import read_nc
import xarray as xr
from scipy.interpolate import interp1d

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

def tau_rayleigh(wvl, atm_file):

    filename = atm_file
    f = open(filename,'r')
    skipcomment(f)
    tmp = f.readline()
    nalt = int(tmp.split()[0])
    skipcomment(f)
    tmp = f.readline()
    nspecies = int(tmp.split()[0])
    species=[]
    skipcomment(f)
    if nspecies > 0:
        for i in range(nspecies):
            tmp = f.readline()
            species.append(tmp.split()[0])
    else:
        tmp = f.readline()
    skipcomment(f)
    p_orig     = np.zeros(nalt)
    for ialt in range(nalt):
        tmp = f.readline()
        p_orig[ialt]     = float(tmp.split()[1])
    f.close()           

    # Hansen & Travis
    P0 = 1013.0
    return  np.max(p_orig) / P0 * ( (84.35 / wvl**4.0) - (1.225 / wvl**5.0) + (1.4 / wvl**6.0) ) * 1e-4


def launch_artdeco(kdis_model, 
                   nstr,
                   wavel,
                   atm_file,
                   gas_ppmv, 
                   wvc,
                   o3,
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
    nmat          = 1

    artdeco_in = pyartdeco.artdeco_in(keywords, mode, filters, wavel,        \
                                        trunc_method, nstreams_init, rt_model, \
                                        corint, thermal, nmat)
        
    ####################
    # read kdis coeff
    print(" read kdis...")
    kdis = pyartdeco.kdis_coeff(artdeco_in, data_dir+"kdis/"+kdis_model+"/", 'h5', extrapolate_PTC=True)

    ######################
    # load solar TOA flux
    print(" read solar irradiance...")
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
    sza = np.array([geom["sza"]])
    vza = np.array([geom["vza"]])
    raa = np.array([geom["raa"]])  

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
    tau_ray["tau"] = tau_rayleigh(tau_ray["wvl"], data_dir+"atm/" + atm_file)
    
    print(" read/set atmosphere structure...")
    atmos = pyartdeco.atmosphere(artdeco_in, data_dir+"atm/", atm_file, 
                                 gas, ppmv, 'ascii', wldepol, depol, 
                                 tau_ray=tau_ray,
                                 interp=True, kdis=kdis, DU_o3=o3, water=wvc)

    # Calling ARTDECO
    # (nsza, 3, nalt_atm, nlambda)
    #  flux : down/up/directional down
    # rad = np.zeros((artdeco.mcommon.nsza, artdeco.mcommon.nvza, artdeco.mcommon.nvaa, artdeco.mcommon.nmat, artdeco.mcommon.nlambda))
    # flux     = np.zeros((artdeco.mcommon.nsza, 3, artdeco.mcommon.nalt_atm, artdeco.mcommon.nlambda))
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

    if solrad.kdis_solrad_F0_unit=="W m-2":
        rad[:,:,:,:,:] = rad[:,:,:,:,:] /  fwhm[None,None,None,None,:]
        F0[:] = F0[:] /  fwhm[:]
    refl = np.pi * rad[:,:,:,:,:] / F0[None,None,None,None,:] 
    refl = refl[:,:,:,:,:] / np.cos(sza*np.pi/180.0)[:,None,None,None,None] 

    artdeco_run_time = time.time() - t0


    return artdeco_run_time, lamb, rad, refl, flux, alt






    
if __name__=='__main__':

    gas_ppmv={
            "o3":-1,
            "h2o":-1,
            "o2" :208997,
            "co2":365.,
            "ch4":1.5796,
            "n2o":0.295686888,
            "no2":0.000271664, 
            "co" :0.1301,
            "n2" :779107.0603,
            # "so2":0.000134973
            }

    data_dir = "/home/mathieu/work/proj/hyperspectral/artdeco_boa2toa/data/"

    atm_file = "atm_afgl_us62.dat"

    file_path_opt = data_dir+"opt/opt_cams_49r1.h5"

    aer_frac = {
        "cams_49r1_dust1"        : 0.2,
        "cams_49r1_dust2"        : 0.6,
        "cams_49r1_dust3"        : 0.2,
    }
    aot_ = 0.1
    hum = 80.0

    ptcle_def = [ 
        {"file_path":file_path_opt,  "name":"cams_49r1_dust1"        , "tau":aot_*aer_frac["cams_49r1_dust1"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
        {"file_path":file_path_opt,  "name":"cams_49r1_dust2"        , "tau":aot_*aer_frac["cams_49r1_dust2"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
        {"file_path":file_path_opt,  "name":"cams_49r1_dust3"        , "tau":aot_*aer_frac["cams_49r1_dust3"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
        ]

    geom = {
        "sza":np.array([20.0]),
        "vza":np.array([30.0]),
        'raa':np.array([45.0]),
    }

    wvc = -1
    o3  = -1

    surf_alb = 1.0
    surf_alb = {
        "wvl":np.array([0.1,100.]),
        "alb":np.array([surf_alb, surf_alb]),
                }

    # kdis_model1 = "hyps"
    kdis_model1 = "enmap_high"
    wavel = [-1.0, -1.0]
    # wavel = [0.1, 100.0]

    nstr1 = 8

    kdis_file = data_dir+"kdis/%s/kdis_%s.h5"%(kdis_model1, kdis_model1)

    wvl_c = {}
    wvls  = {}
    srf   = {}
    chans = []
    hh = h5py.File(kdis_file, "r")
    cc = hh["isrf"].attrs["name_list"].decode().split(',')

    for nn in cc:
        ww =  hh["isrf"][nn]["wvl_c"][()]* 1e-3
        if wavel[0] == -1 and wavel[1] == -1:
            chans.append(nn)
            wvl_c[nn] = hh["isrf"][nn]["wvl_c"][()]* 1e-3
            wvls[nn]  = hh["isrf"][nn]["wvl"][:] * 1e-3
            srf[nn]   = hh["isrf"][nn]["trans"][:]
        elif ww >= wavel[0] and ww <= wavel[1]:
            chans.append(nn)
            wvl_c[nn] = hh["isrf"][nn]["wvl_c"][()]* 1e-3
            wvls[nn]  = hh["isrf"][nn]["wvl"][:] * 1e-3
            srf[nn]   = hh["isrf"][nn]["trans"][:]
    hh.close

    # rad = np.zeros((artdeco.mcommon.nsza, artdeco.mcommon.nvza, artdeco.mcommon.nvaa, artdeco.mcommon.nmat, artdeco.mcommon.nlambda))
    # flux     = np.zeros((artdeco.mcommon.nsza, 3, artdeco.mcommon.nalt_atm, artdeco.mcommon.nlambda))
    artdeco_run_time_1, lamb_1, rad_1, refl_1, flux_1, alt_1 = launch_artdeco(kdis_model1, 
                nstr1,
                wavel,
                atm_file,
                gas_ppmv, 
                wvc,
                o3,
                ptcle_def,
                surf_alb,
                geom,
                data_dir )
    
    tottrans_down_1    = flux_1[0,0,-1,:] / flux_1[0,2,0,:] #  total  downwelling transmission at surface level
    directtrans_down_1 = flux_1[0,2,-1,:] / flux_1[0,2,0,:] #  direct downwelling transmission at surface level
    diftrans_down_1    = tottrans_down_1 - directtrans_down_1

    # kdis_model = "cnesos_1cmm1"
    # kdis_model = "cnesos_5cmm1"
    kdis_model = "cnesos_5cmm1_high"
    wavel = [-1, 2.49]
    # wavel = [0.65, 0.8]
    
    nstr2 = 8
    
    # rad = np.zeros((artdeco.mcommon.nsza, artdeco.mcommon.nvza, artdeco.mcommon.nvaa, artdeco.mcommon.nmat, artdeco.mcommon.nlambda))
    # flux     = np.zeros((artdeco.mcommon.nsza, 3, artdeco.mcommon.nalt_atm, artdeco.mcommon.nlambda))
    artdeco_run_time_2, lamb_2, rad_2, refl_2, flux_2, alt_2 = launch_artdeco(kdis_model, 
                nstr2,
                wavel,
                atm_file,
                gas_ppmv, 
                wvc,
                o3,
                ptcle_def,
                surf_alb,
                geom,
                data_dir )

    tottrans_down_2    = flux_2[0,0,-1,:] / flux_2[0,2,0,:] #  total  downwelling transmission at surface level
    directtrans_down_2 = flux_2[0,2,-1,:] / flux_2[0,2,0,:] #  direct downwelling transmission at surface level
    diftrans_down_2    = tottrans_down_2 - directtrans_down_2

    lamb_integrate                = np.array([])
    refls_integrate               = np.array([])
    tottrans_down_integrate       = np.array([])
    directtrans_down_integrate    = np.array([])

    for nn in chans:
        isrf_tmp                = interp1d(wvls[nn], srf[nn], bounds_error=False, fill_value=0.0)(lamb_2)
        lamb_integrate          = np.append(lamb_integrate, wvl_c[nn])
        refls_integrate         = np.append(refls_integrate, np.trapz(refl_2[0,0,0,0,:] * isrf_tmp, x=lamb_2) / np.trapz(isrf_tmp, x=lamb_2))
        tottrans_down_integrate = np.append(tottrans_down_integrate, np.trapz(tottrans_down_2 * isrf_tmp, x=lamb_2) / np.trapz(isrf_tmp, x=lamb_2))
        directtrans_down_integrate = np.append(directtrans_down_integrate, np.trapz(directtrans_down_2 * isrf_tmp, x=lamb_2) / np.trapz(isrf_tmp, x=lamb_2))

    refls_integrate            = refls_integrate[np.argsort(lamb_integrate)]
    tottrans_down_integrate    = tottrans_down_integrate[np.argsort(lamb_integrate)]
    directtrans_down_integrate = directtrans_down_integrate[np.argsort(lamb_integrate)]
    lamb_integrate             = lamb_integrate[np.argsort(lamb_integrate)]
    diftrans_down_integrate    = tottrans_down_integrate - directtrans_down_integrate

    # print(lamb_integrate)
    # print(refls_integrate)

    plt.figure()
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(lamb_1, np.squeeze(refl_1), label="%s K-DIS (t=%5.2f s), nstr=%i"%(kdis_model1, artdeco_run_time_1, nstr1), drawstyle='steps-mid',)
    ax1.plot(lamb_integrate, np.squeeze(refls_integrate), label="%s integrated (t=%5.2f s), nstr=%i"%(kdis_model, artdeco_run_time_2, nstr2), drawstyle='steps-mid',)
    ax1.legend(loc="best")
    ax2.plot(lamb_1, np.squeeze(refl_1) -np.squeeze(refls_integrate) , drawstyle='steps-mid',)
    plt.savefig("refl_cmp.png")

    plt.figure()
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(lamb_1, np.squeeze(tottrans_down_1), label="%s K-DIS (t=%5.2f s), nstr=%i"%(kdis_model1,artdeco_run_time_1, nstr1), drawstyle='steps-mid',)
    ax1.plot(lamb_integrate, np.squeeze(tottrans_down_integrate),  label="%s integrated (t=%5.2f s), nstr=%i"%(kdis_model, artdeco_run_time_2, nstr2), drawstyle='steps-mid',)
    ax1.legend(loc="best")
    ax2.plot(lamb_1, np.squeeze(tottrans_down_1) -np.squeeze(tottrans_down_integrate) , drawstyle='steps-mid',)
    plt.savefig("tottrans_cmp.png")

    plt.figure()
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(lamb_1, np.squeeze(diftrans_down_1), label="%s K-DIS (t=%5.2f s), nstr=%i"%(kdis_model1,artdeco_run_time_1, nstr1), drawstyle='steps-mid',)
    ax1.plot(lamb_integrate, np.squeeze(diftrans_down_integrate),  label="%s integrated (t=%5.2f s), nstr=%i"%(kdis_model, artdeco_run_time_2, nstr2), drawstyle='steps-mid',)
    ax1.legend(loc="best")
    ax2.plot(lamb_1, np.squeeze(diftrans_down_1) -np.squeeze(diftrans_down_integrate) , drawstyle='steps-mid',)
    plt.savefig("diffusetrans_cmp.png")


    plt.figure()
    plt.plot(lamb_1, np.squeeze(tottrans_down_1), label="%s K-DIS (t=%5.2f s), nstr=%i"%(kdis_model1,artdeco_run_time_1, nstr1), drawstyle='steps-mid',)
    plt.plot(lamb_2, np.squeeze(tottrans_down_2), label="%s (t=%5.2f s), nstr=%i"%(kdis_model, artdeco_run_time_2, nstr2), drawstyle='steps-mid',)
    plt.plot(lamb_integrate, np.squeeze(tottrans_down_integrate), label="%s integrated (t=%5.2f s), nstr=%i"%(kdis_model, artdeco_run_time_2, nstr2), drawstyle='steps-mid',)
    plt.legend(loc="best")
    plt.xlim([0.7,0.8])
    plt.savefig("refl_cmp_zoom2_highresin.png")
