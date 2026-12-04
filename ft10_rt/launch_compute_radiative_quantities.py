import os
import numpy as np
from compute_corathyp_radiative_quantities import get_single_spectrum
from itertools import product


# runlib_method = "none"
runlib_method = "condor"
if runlib_method == 'qsub':
    from runlib.condor import QsubPool as Pool
elif runlib_method == 'condor':
    from runlib.condor import CondorPool as Pool

if __name__=='__main__':

    data_dir      = "/home/mathieu/work/proj/hyperspectral/artdeco_boa2toa/data/" 
    file_path_opt = data_dir+"opt/opt_cams_49r1.h5"

    ############################################
    #            LACRAU
    ############################################

    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/lacrau/extended_lut/"

    # nstr = 8
    # nmat = 1

    # frac = {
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
    
    # o3    = 261.8  # DU
    # co2   = 410.   # ppmv
    # ch4   = 1.4    # ppmv

    # sum_frac = 0.0
    # for kk,vv in frac.items():
    #     sum_frac += vv
    # if np.round(sum_frac, decimals=10) != 1.0:
    #     print(" Sum of aer fractions different of = %12.6f"%sum_frac)
    #     exit()

    # hum = 90.0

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
  
    # rho_s   = [0.0,0.5,1.0]

    # vza_s   = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20., 22.5, 25.])
    # # raa_s   = np.array([285.0, 290.0])
    # raa_s   = np.linspace(0., 180.0, num=46)

    # sza_s   = np.linspace(0., 67.0, num=20) # np.array( [12.0, 17.0, 22.0] )
    # Psurf_s = np.array([1005.93103027, 1055.93103027])
    # wv_s    = np.array([0.09, 0.28, 0.56, 0.91, 1.3 , 1.75, 2.23, 2.76, 
    #                     3.32, 3.93, 4.57, 5.26, 6.  ])
    # aot_s    = np.array([0.  , 0.05, 0.1 , 0.15, 0.2 , 0.25, 0.3 , 
    #                      0.35, 0.4 , 0.45, 0.5 , 0.55, 0.6 , 0.65, 0.7 , 0.75, 0.8 ])

    # # bandlist = np.array([  1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,
    # #     14,  15,  16,  17,  18,  19,  20,  21,  22,  23,  24,  25,  26,
    # #     27,  28,  29,  30,  31,  32,  33,  34,  35,  36,  37,  38,  39,
    # #     40,  41,  42,  43,  44,  45,  46,  47,  48,  49,  50,  51,  52,
    # #     53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,  65,
    # #     66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,
    # #     79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,
    # #     92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104,
    # #    105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
    # #    118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130,
    # #    ], dtype=int)
  
    # # rho_s   = [0.0,0.5,1.0]

    # # vza_s   = np.array([12.86197537])
    # # raa_s   = np.array([285.0, 290.0])

    # # sza_s   = np.array( [67.06] )
    # # Psurf_s = np.array( [1005.93103027,])
    # # wv_s    = np.array( [ 2.23,   ])
    # # aot_s    = np.array([ 0.05, 0.5 , 0.8 ])




    ############################################
    #            BANGKOK
    ############################################
    
    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut/bangkok/extended_lut/"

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
  
    rho_s   = [0.0,0.5,1.0]

    vza_s   = np.array([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20., 22.5, 25., 27.5, 30.0, 32.5, 35.0])
    # raa_s   = np.array([285.0, 290.0])
    raa_s   = np.linspace(0., 180.0, num=46)

    sza_s   = np.linspace(0., 80.0, num=20) # np.array( [12.0, 17.0, 22.0] )
    Psurf_s = np.array([1005.93103027, 1055.93103027])
    wv_s    = np.array([0.09, 0.28, 0.56, 0.91, 1.3 , 1.75, 2.23, 2.76, 
                        3.32, 3.93, 4.57, 5.26, 6.  ])
    aot_s    = np.array([0.  , 0.05, 0.1 , 0.15, 0.2 , 0.25, 0.3 , 
                         0.35, 0.4 , 0.45, 0.5 , 0.55, 0.6 , 0.65, 0.7 , 0.75, 0.8, 0.85, 0.9, 0.95, 1.0 ])







    params    = []
    for ( sza, Psurf, wv, aot ) in product(sza_s, Psurf_s, wv_s, aot_s):    

        lut_path =   dir_out + "lut_get_surfrefl_SZA%06.3f_Psurf%07.2f_AOD%08.5f_WV%06.3f_nstr%02i_nmat%1i.nc"%(sza,Psurf,aot,wv,nstr,nmat)
        
        if not os.path.isfile(lut_path):
            params.append((nstr, nmat, rho_s, bandlist, aot, frac, hum, wv, Psurf, sza, vza_s, raa_s, co2, ch4, o3, data_dir, file_path_opt, lut_path))

    if len(params) > 0:
        print("      Number of compute_refl() call is", len(params))
        if runlib_method == 'condor':
            pool = Pool(log='/tmp/runlib_log/hyperspectral', progressbar=True)   
        if runlib_method in ['condor','qsub']:
            it = pool.imap_unordered(get_single_spectrum, *zip(*params))
        else:
            it = map(get_single_spectrum, *zip(*params))

        for result in it:
            a = result


