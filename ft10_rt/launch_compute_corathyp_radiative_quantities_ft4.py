import os
import numpy as np
from compute_corathyp_radiative_quantities_ft4 import get_single_spectrum
from itertools import product


# runlib_method = "none"
runlib_method = "condor"
if runlib_method == 'qsub':
    from runlib.condor import QsubPool as Pool
elif runlib_method == 'condor':
    from runlib.condor import CondorPool as Pool

if __name__=='__main__':

    data_dir      = "/home/mathieu/work/proj/hyperspectral/artdeco_boa2toa/data/"     

    nstr = 8
    nmat = 1

    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4/"
    # file_path_opt = data_dir+"opt/opt_cams_49r1.h5"
    # hum = 90.0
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

    # dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_desert/"
    # file_path_opt = data_dir+"opt/opt_opac.h5"
    # # CAUTION
    # # if opac aerosols, only one specie allowed
    # hum = 70.0
    # frac = {
    #     "opac_desert"           : 1.0,
    # }    

    dir_out       = "/mnt/ceph/proj/hyperspectral/artdeco_corathyp_lut_ft4_opac_cont_avg/"
    file_path_opt = data_dir+"opt/opt_opac.h5"
    # CAUTION
    # if opac aerosols, only one specie allowed
    hum = 85.0
    frac = {
        "opac_cont_avg"           : 1.0,
    }  

    if ("opac" in file_path_opt) and (len(frac.keys()) >1) :
        print(" ")
        print(" ERROR ")
        print(" Only one specie alloawed when OPAC aerosol used ")

    os.makedirs(dir_out, exist_ok=True)

    o3    = 261.8  # DU
    co2   = 410.   # ppmv
    ch4   = 1.4    # ppmv

    sum_frac = 0.0
    for kk,vv in frac.items():
        sum_frac += vv
    if np.round(sum_frac, decimals=10) != 1.0:
        print(" Sum of aer fractions different of = %12.6f"%sum_frac)
        exit()


    ################################################
    #           LUT GET H2O

    bandlist = np.arange(46, 91, dtype=int)

    print(bandlist)
    exit()

    rho_s   = [0.0, 0.3, 0.5, 1.0]

    sza_s   = np.array([22., 44., 76.  ])
    vza_s   = np.array([0, 30., ])
    raa_s   = np.linspace(0., 180.0, num=46)

    Psurf_s  = np.array([1013.15])

    wv_s     = np.array([0.01, 0.09, 0.28, 0.56, 0.91, 1.3 , 1.75, 2.23, 2.76, 
                         3.32, 3.93, 4.57, 5.26, 6., 6.75, 7.25, 8.5, 9.0, 10.0, 11., 12.])

    aot_s    = np.array([0.05, 0.15, 0.4 ,])
        
    params    = []
    for ( sza, Psurf, wv, aot ) in product(sza_s, Psurf_s, wv_s, aot_s):    

        lut_path =   dir_out + "lut_get_h2o_SZA%06.3f_Psurf%07.2f_AOD%08.5f_WV%06.3f_nstr%02i.nc"%(sza,Psurf,aot,wv,nstr)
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





