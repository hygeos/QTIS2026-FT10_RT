
import uuid
import numpy as np
import time
import copy
import xarray as xr

from pyartdeco import pyartdeco_utils as pyartdeco
from pyartdeco.pyartdeco import run_artdeco

# runlib_method = "none"
runlib_method = "condor"
if runlib_method == 'qsub':
    from runlib.condor import QsubPool as Pool
elif runlib_method == 'condor':
    from runlib.condor import CondorPool as Pool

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

def load_artdeco_class(nstr, 
                   nmat,
                   kdis_model, 
                   bandlist,
                   atm_file,
                   ptcle_def,
                   co2,
                   ch4,
                   o3,
                   file_path_opt,
                   data_dir):
    
    ###########################################
    # artdeco_in technical parameters structure   

    keywords  = ['nowarn', 'od_no_check']    
    mode      = 'kdis ' + kdis_model
    wavel      = [-1, -1]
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

    ####################
    #  load atmosphere
    wldepol  = np.array([0.1, 200.0]) # microns
    depol    = np.array([0.0279, 0.0279])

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

    ppmv=[]
    gas=[]
    for gg, vv in gas_ppmv.items():
        gas.append(gg)
        ppmv.append(vv)
    
    print(" read/set atmosphere structure...")
    atmos = pyartdeco.atmosphere(artdeco_in, data_dir+"atm/", atm_file, 
                                gas, ppmv, 'ascii', wldepol, depol, 
                                P0 = -1,
                                interp=True, kdis=kdis, DU_o3=o3, water=-1)

    return {
        "artdeco_in":artdeco_in,
        "kdis":kdis,
        "solrad":solrad,
        "ptcle_opt":ptcle_opt,
        "atmos":atmos,
        "file_path_opt":file_path_opt,
    }



def call_artdeco(artdeco_in, atmos, surface, solrad, ptcle, geom, kdis, ):

    t0 = time.time()
    
    lamb, rad, rad_levels, flux, alt = run_artdeco(artdeco_in, atmos, surface, solrad, ptcle, geom, kdis)
    
    # Get indices in arr2 where elements of arr1 appear
    matching_indices = np.nonzero(np.isin(solrad.kdis_solrad_wvl, lamb))[0]
        
    F0     = solrad.kdis_solrad_F0[matching_indices]
    lambF0 = solrad.kdis_solrad_wvl[matching_indices]
    F0 = F0[np.argsort(lambF0)]
    fwhm = kdis.wvlband[2,:] -  kdis.wvlband[1,:]
    fwhm = fwhm[matching_indices][np.argsort(lambF0)]
    lambF0 = lambF0[np.argsort(lambF0)]

    refl = np.pi * rad[:,:,:,:,:] / F0[None,None,None,None,:] / np.cos(geom.sza*np.pi/180.0)[:,None,None,None,None] 

    tottrans_down    = flux[0,0,-1,:] / flux[0, 2, 0, :] #  total  downwelling transmission at surface level
    directtrans_down = flux[0,2,-1,:] / flux[0, 2, 0, :] #  direct downwelling transmission at surface level
    diftrans_down    = tottrans_down - directtrans_down

    artdeco_run_time = time.time() - t0

    return artdeco_run_time, lamb, rad, refl, tottrans_down, directtrans_down, diftrans_down, alt




def get_corathyp_rt_values(artdeco_classes, aer_frac, hum, 
                           sza, vza, raa, aot, Psurf, WV):

    rho_s   = [0.0, 0.5, 1.0]
    artdeco_run_time=0

    for irho, rho in enumerate(rho_s):

        # set surface structure
        name      = "none"
        family    = "lambert"
        kind      = "lambert"
        # print(" set surface structure...")
        surface = pyartdeco.surface(name, family, kind, wl=np.array([0.1, 100.]), alb=np.array([rho, rho]), interp=True)

        # Geometry
        geom = pyartdeco.geometry(np.array([sza]), np.array([vza]), np.array([raa]))

        # set atmos param.
        atmos = copy.deepcopy(artdeco_classes["atmos"])
        atmos.set_P0(Psurf)
        atmos.apply_scale_h2o(WV)

        # set ptcles
        ptcle_def = [ 
            { "name":"cams_49r1_bc"           , "tau":aot*aer_frac["cams_49r1_bc"          ], "alt_distrib":"sh", "z":2.0, "humidity":0.0},
            { "name":"cams_49r1_dust1"        , "tau":aot*aer_frac["cams_49r1_dust1"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_dust2"        , "tau":aot*aer_frac["cams_49r1_dust2"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_dust3"        , "tau":aot*aer_frac["cams_49r1_dust3"       ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_nitrate_c"    , "tau":aot*aer_frac["cams_49r1_nitrate_c"   ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_nitrate_f"    , "tau":aot*aer_frac["cams_49r1_nitrate_f"   ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_om"           , "tau":aot*aer_frac["cams_49r1_om"          ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_seasalt1"     , "tau":aot*aer_frac["cams_49r1_seasalt1"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_seasalt2"     , "tau":aot*aer_frac["cams_49r1_seasalt2"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_seasalt3"     , "tau":aot*aer_frac["cams_49r1_seasalt3"    ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_soa_anthropo" , "tau":aot*aer_frac["cams_49r1_soa_anthropo"], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_soa_bio"      , "tau":aot*aer_frac["cams_49r1_soa_bio"     ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            { "name":"cams_49r1_sulfate"      , "tau":aot*aer_frac["cams_49r1_sulfate"     ], "alt_distrib":"sh", "z":2.0, "humidity":hum},
            ]
        ptcle      = pyartdeco.particle(artdeco_classes["artdeco_in"], ptcle_def, artdeco_classes["ptcle_opt"])    

        artdeco_run_time_, lamb_, rad_, refl_, tottrans_down_, dirtrans_down_, diftrans_down_, alt_ = call_artdeco(artdeco_classes["artdeco_in"], atmos, surface, artdeco_classes["solrad"], ptcle, geom, artdeco_classes["kdis"], )
        
        artdeco_run_time += artdeco_run_time_

        if irho == 0 :
            rho_toa = np.full( (len(rho_s), len(lamb_) ), np.nan )
    
        rho_toa[irho,:] = np.copy(refl_[0,0,0,0,:])

        if rho==0.0:

            rho_atm       = np.copy(refl_[0,0,0,0,:])
            dirtrans_down = np.copy(dirtrans_down_)
            diftrans_down = np.copy(diftrans_down_)

        elif rho==1.0:

            diftrans_down_1 = np.copy(diftrans_down_)

    s_alb = (diftrans_down_1 - diftrans_down) / (diftrans_down_1 + dirtrans_down)  
    tau   = -np.cos(             sza *np.pi / 180.0) * np.log(dirtrans_down[:])
  
    dirtrans_up = np.exp( -tau * np.cos(vza*np.pi/180.0) )

    ind_rho_1 = find_nearest(rho_s, 1.0)    
    diftrans_up =  ( (np.squeeze(rho_toa[ind_rho_1,:]) - rho_atm[:]) *  (1.0 - s_alb[:]) / (dirtrans_down[:] + diftrans_down[:]) )  - dirtrans_up[:]

    aer_type_ = []
    aer_frac_ = []
    for kk,vv in aer_frac.items():
        aer_type_.append(kk)
        aer_frac_.append(vv)

    return aer_type_, aer_frac_, rho_s, lamb_, rho_atm, rho_toa, s_alb, dirtrans_up, dirtrans_down, diftrans_up, diftrans_down, artdeco_run_time
    


def compute_sample(nsamples, ranges, nstr, nmat, bandlist, aer_frac, hum, co2, ch4, o3, data_dir, file_path_opt, res_path):

    atm_file   = "atm_afgl_us62.dat"
    kdis_model = "enmap_high"
   
    ptcle_def = [ 
        {"file_path":file_path_opt,  "name":"cams_49r1_bc"           ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_dust1"        ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_dust2"        ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_dust3"        ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_nitrate_c"    ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_nitrate_f"    ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_om"           ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_seasalt1"     ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_seasalt2"     ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_seasalt3"     ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_soa_anthropo" ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_soa_bio"      ,},
        {"file_path":file_path_opt,  "name":"cams_49r1_sulfate"      ,},
        ]
    
    artdeco_classes = load_artdeco_class(nstr, 
                                        nmat,
                                        kdis_model, 
                                        bandlist,
                                        atm_file,
                                        ptcle_def,
                                        co2,
                                        ch4,
                                        o3,
                                        file_path_opt,
                                        data_dir)
        
    szas   = np.random.uniform(low=ranges["sza"][0], high=ranges["sza"][1], size=nsamples)
    vzas   = np.random.uniform(low=ranges["vza"][0], high=ranges["vza"][1], size=nsamples)
    raas   = np.random.uniform(low=ranges["raa"][0], high=ranges["raa"][1], size=nsamples)
    aots   = np.random.uniform(low=ranges["aot"][0], high=ranges["aot"][1], size=nsamples)
    Psurfs = np.random.uniform(low=ranges["Psurf"][0], high=ranges["Psurf"][1], size=nsamples)
    wvs    = np.random.uniform(low=ranges["wv"][0], high=ranges["wv"][1], size=nsamples) 

    rho_atm_list       = [""]*nsamples
    rho_toa_list       = [""]*nsamples
    s_alb_list         = [""]*nsamples
    dirtrans_up_list   = [""]*nsamples
    dirtrans_down_list = [""]*nsamples
    diftrans_up_list   = [""]*nsamples
    diftrans_down_list = [""]*nsamples
    
    artdeco_run_time_tot = 0

    for isamp in range(nsamples):

        sza=szas[isamp]
        vza=vzas[isamp]
        raa=raas[isamp]
        aot=aots[isamp]
        Psurf=Psurfs[isamp]
        wv=wvs[isamp]

        aer_type_, aer_frac_, rho_s_, lamb_, rho_atm, rho_toa, s_alb, dirtrans_up, dirtrans_down, diftrans_up, diftrans_down, artdeco_run_time = get_corathyp_rt_values(artdeco_classes, aer_frac, hum, 
                           sza, vza, raa, aot, Psurf, wv)

        rho_atm_list[isamp] = rho_atm
        rho_toa_list[isamp] = rho_toa
        s_alb_list[isamp] = s_alb
        dirtrans_up_list[isamp] = dirtrans_up
        dirtrans_down_list[isamp] = dirtrans_down
        diftrans_up_list[isamp] = diftrans_up
        diftrans_down_list[isamp] = diftrans_down

        artdeco_run_time_tot+=artdeco_run_time


    ds = xr.Dataset(
            {
                "rho_atm":              (["isamp",         "wavelength"],   np.array(rho_atm_list)),
                "rho_toa":              (["isamp", "rho",  "wavelength"],   np.array(rho_toa_list)),
                "s_alb":                (["isamp",         "wavelength"],   np.array(s_alb_list)),
                "direct_trans_up":      (["isamp",         "wavelength"],   np.array(dirtrans_up_list)),
                "direct_trans_down":    (["isamp",         "wavelength"],   np.array(dirtrans_down_list)),
                "diffuse_trans_up":     (["isamp",         "wavelength"],   np.array(diftrans_up_list)),
                "diffuse_trans_down":   (["isamp",         "wavelength"],   np.array(diftrans_down_list)),
                "aer_frac":             (["aer_type"],                      aer_frac_),
                "Psurf"      :          (["isamp"], Psurfs),
                "WV"         :          (["isamp"], wvs),
                "sza"        :          (["isamp"], szas),
                "vza"        :          (["isamp"], vzas),
                "raa"        :          (["isamp"], raas),
                "bandlist"   :          (["wavelength"], bandlist),
                "aot"        :          (["isamp"], aots),
            },
            coords={
                "isamp"      : np.arange(nsamples), 
                "rho"        : rho_s_,
                "aer_type"   : aer_type_,
                "CO2"        : co2,
                "CH4"        : ch4,
                "wavelength" : lamb_,
                "hum"        : hum,
            },
            )     
    ds.attrs["computing_time"] = artdeco_run_time_tot
    ds.attrs["n_stream"]       = nstr
    ds.attrs["atmos_prof"]     = atm_file

    ds.to_netcdf(res_path)

    return True



if __name__=='__main__':

    data_dir      = "/home/mathieu/work/proj/hyperspectral/artdeco_boa2toa/data/" 
    file_path_opt = data_dir+"opt/opt_cams_49r1.h5"
    
    #########################################
    #               LACRAU
    #########################################

    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/lacrau/training/"

    # nstr = 8
    # nmat = 1

    # aer_frac = {
    #     "cams_49r1_bc"           : 0.24376873456276318,
    #     "cams_49r1_dust1"        : 0.007365748077763869,
    #     "cams_49r1_dust2"        : 0.0060878120715039735,
    #     "cams_49r1_dust3"        : 0.046034208438718555,
    #     "cams_49r1_nitrate_c"    : 0.0814442717014435,
    #     "cams_49r1_nitrate_f"    : 0.0814442717014435,
    #     "cams_49r1_om"           : 0.21324238441177185,
    #     "cams_49r1_seasalt1"     : 0.016501832601480255,
    #     "cams_49r1_seasalt2"     : 0.044281550551846495,
    #     "cams_49r1_seasalt3"     : 0.044281550551846495,
    #     "cams_49r1_soa_anthropo" : 0.03940209574914539,
    #     "cams_49r1_soa_bio"      : 0.03940209574914539,
    #     "cams_49r1_sulfate"      : 0.13674344383112755,
    # }
    # sum_frac = 0.0
    # for kk,vv in aer_frac.items():
    #     sum_frac += vv
    # if np.round(sum_frac, decimals=10) != 1.0:
    #     print(" Sum of aer fractions different of = %12.6f"%sum_frac)
    #     exit()
        
    # hum = 90.0

    # o3    = 261.8  # DU
    # co2   = 410.   # ppmv
    # ch4   = 1.4    # ppmv

    # ################################################
    # #            LUT GET surf refl.

    # bandlist = np.array([  1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,
    #     14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,
    #     27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,
    #     40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,
    #     53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,
    #     66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,
    #     79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
    #     92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104,
    #    105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    #    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    #    131, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151,
    #    152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 171,
    #    172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184,
    #    185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197,
    #    198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
    #    211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
    #    224], dtype=int)
    
    # ranges={
    #     "vza"   : np.array([0.0,   25.0]),
    #     "raa"   : np.array([0.0,   180.0]),
    #     "sza"   : np.array([0.0,   67.0] ),
    #     "Psurf" : np.array([950.0, 1058.0]),
    #     "wv"    : np.array([0.01,  6.  ]),
    #     "aot"   : np.array([0.0,   0.8 ]),
    # }

    #########################################
    #               BANGKOK
    #########################################

    dir_out = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/bangkok/training/"

    nstr = 8
    nmat = 1

    aer_frac = {
        "cams_49r1_bc"           : 0.11630016314520196,
        "cams_49r1_dust1"        : 0.001956018,
        "cams_49r1_dust2"        : 0.001956018,
        "cams_49r1_dust3"        : 0.,
        "cams_49r1_nitrate_c"    : 0.065449127+0.034289395526194984/2.0,
        "cams_49r1_nitrate_f"    : 0.065449127+0.034289395526194984/2.0,
        "cams_49r1_om"           : 0.4287915572723585,
        "cams_49r1_seasalt1"     : 0.00021706,
        "cams_49r1_seasalt2"     : 0.00021706,
        "cams_49r1_seasalt3"     : 0.0018620653744007467,
        "cams_49r1_soa_anthropo" : 0.,
        "cams_49r1_soa_bio"      : 0.,
        "cams_49r1_sulfate"      : 0.28351240864693583,
    }
    sum_frac = 0.0
    for kk,vv in aer_frac.items():
        sum_frac += vv
    if np.round(sum_frac, decimals=10) != 1.0:
        print(" Sum of aer fractions different of = %12.10f"%sum_frac)
        exit()

    hum = 90.0

    o3    = 257.4   # DU
    co2   = 410.0   # ppmv
    ch4   = 1.9     # ppmv

    ################################################
    #            LUT GET surf refl.

    bandlist = np.array([  1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,
        14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,
        27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,
        40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,
        53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,
        66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,
        79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
        92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104,
       105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
       118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
       131, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151,
       152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 171,
       172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184,
       185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197,
       198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
       211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
       224], dtype=int)
    
    ranges={
        "vza"   : np.array([0.0,   35.0]),
        "raa"   : np.array([0.0,   180.0]),
        "sza"   : np.array([0.0,   80.0] ),
        "Psurf" : np.array([950.0, 1058.0]),
        "wv"    : np.array([0.01,  6.  ]),
        "aot"   : np.array([0.0,   1.0 ]),
    }








    nthread            = 12000
    nsample_per_thread = 20
    
    params    = []
    for isamp in range(nthread):        
        res_path = dir_out+f"sample_{uuid.uuid4().hex[:8]}.nc"
        params.append((nsample_per_thread, ranges, nstr, nmat, bandlist, aer_frac, hum, co2, ch4, o3, data_dir, file_path_opt, res_path))

    if len(params) > 0:
        print("      Number of compute_refl() call is", len(params))
        if runlib_method == 'condor':
            pool = Pool(log='/tmp/runlib_log/hyperspectral', progressbar=True, memory = 3000)   
        if runlib_method in ['condor','qsub']:
            it = pool.imap_unordered(compute_sample, *zip(*params))
        else:
            it = map(compute_sample, *zip(*params))

        for result in it:
            a = result
